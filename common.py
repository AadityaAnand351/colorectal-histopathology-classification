"""Shared paths, data loading, training and evaluation code.

In Colab, mount Google Drive before running any stage.
"""
import json
import os
import random
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

ROOT = Path("/content/drive/MyDrive/CRC_ML_Project")
DATA_DIR = ROOT / "1_data"
SPLITS_DIR = ROOT / "2_splits"
CHECKPOINT_DIR = ROOT / "3_checkpoints"
HISTORY_DIR = ROOT / "4_histories"
OUTPUTS_DIR = ROOT / "github" / "outputs"
SMALL_DIR = Path("/content/images_1024")

SEED = 42
CLASS_NAMES = ["normal", "nonneoplastic", "neoplastic", "carcinom"]
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
eval_224 = transforms.Compose([
    transforms.Resize((224, 224)), transforms.ToTensor(), normalize,
])


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def restore_images():
    if len(list(SMALL_DIR.rglob("*.png"))) != 1903:
        print("Restoring images...")
        shutil.unpack_archive(DATA_DIR / "images_1024.tar", SMALL_DIR)


def load_split(name):
    data = pd.read_csv(SPLITS_DIR / "folds.csv", dtype={"patient_id": str})
    return data[data["split"] == name].reset_index(drop=True)


class HistologyDataset(Dataset):
    def __init__(self, dataframe, transform):
        self.data = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        image = Image.open(SMALL_DIR / row["image_file"]).convert("RGB")
        return self.transform(image), CLASS_TO_IDX[row["category"]]


def make_loaders(train_tf, eval_tf, batch_size):
    train_loader = DataLoader(
        HistologyDataset(load_split("train"), train_tf), batch_size=batch_size,
        shuffle=True, num_workers=2, pin_memory=True,
        generator=torch.Generator().manual_seed(SEED))
    val_loader = DataLoader(
        HistologyDataset(load_split("val"), eval_tf), batch_size=batch_size,
        shuffle=False, num_workers=2, pin_memory=True)
    return train_loader, val_loader


def make_criterion():
    """Cross-entropy with balanced class weights from the training split."""
    labels = load_split("train")["category"].map(CLASS_TO_IDX).values
    weights = compute_class_weight("balanced", classes=np.arange(4), y=labels)
    return nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32).to(device))


def load_for_finetuning(checkpoint, trainable=("layer3", "layer4", "fc")):
    """Load a saved ResNet50 and unfreeze only the chosen layers."""
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 4)
    model.load_state_dict(torch.load(CHECKPOINT_DIR / checkpoint, map_location="cpu"))
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith(trainable)
    return model.to(device)


def save_checkpoint(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def evaluate(model, loader, criterion):
    model.eval()
    total_loss, preds, actuals = 0, [], []
    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images.to(device))
            total_loss += criterion(outputs, labels.to(device)).item()
            preds.extend(outputs.argmax(1).cpu().tolist())
            actuals.extend(labels.tolist())
    f1 = f1_score(actuals, preds, labels=range(4), average="macro", zero_division=0)
    return total_loss / len(loader), float(f1), actuals, preds


def run_experiment(name, model, optimizer, criterion, train_loader, val_loader,
                   epochs, scheduler=None, patience=None, save_every=3):
    """Train with resuming and early stopping; keep the best validation macro F1."""
    last_path = CHECKPOINT_DIR / f"{name}_last.pth"
    best_path = CHECKPOINT_DIR / f"{name}_best.pth"
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    history, best_f1 = [], -1.0

    if last_path.exists():
        state = torch.load(last_path, map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if scheduler and state.get("scheduler"):
            scheduler.load_state_dict(state["scheduler"])
        if use_amp and state.get("scaler"):
            scaler.load_state_dict(state["scaler"])
        history, best_f1 = state["history"], state["best_f1"]
        print(f"Resuming after epoch {len(history)}")

    for epoch in range(len(history) + 1, epochs + 1):
        if patience and history:
            best_epoch = max(history, key=lambda h: h["val_f1"])["epoch"]
            if history[-1]["epoch"] - best_epoch >= patience:
                print(f"Early stopping: no improvement since epoch {best_epoch}")
                break

        model.train()
        # Keep BatchNorm fixed in frozen layers
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d) and not m.weight.requires_grad:
                m.eval()

        train_loss = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = criterion(model(images), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item()
        train_loss /= len(train_loader)
        if scheduler:
            scheduler.step()

        val_loss, val_f1, _, _ = evaluate(model, val_loader, criterion)
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "val_loss": val_loss, "val_f1": val_f1})
        print(f"Epoch {epoch}/{epochs} | Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | Val Macro F1: {val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1 = val_f1
            save_checkpoint(model.state_dict(), best_path)
        pd.DataFrame(history).to_csv(HISTORY_DIR / f"{name}.csv", index=False)
        if epoch % save_every == 0 or epoch == epochs:
            save_checkpoint({
                "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict() if scheduler else None,
                "scaler": scaler.state_dict(), "history": history, "best_f1": best_f1,
            }, last_path)

    model.load_state_dict(torch.load(best_path, map_location=device))
    _, f1, actuals, preds = evaluate(model, val_loader, criterion)
    report = dict(target_names=CLASS_NAMES, labels=range(4), zero_division=0)
    print(f"\nBest validation macro F1: {f1:.4f}\n")
    print(classification_report(actuals, preds, **report))
    print(confusion_matrix(actuals, preds, labels=range(4)))
    with open(OUTPUTS_DIR / f"{name}_val_report.json", "w") as f:
        json.dump(classification_report(actuals, preds, output_dict=True, **report), f, indent=2)
    return model
