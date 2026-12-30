"""Stage 5b: fine-tune at 448 px without squashing. Result: no clear gain over 224 px."""
import torch
from torchvision import transforms

from common import (load_for_finetuning, make_criterion, make_loaders, normalize,
                    restore_images, run_experiment, set_seed)

if __name__ == "__main__":
    restore_images()
    set_seed()

    train_448 = transforms.Compose([
        transforms.RandomResizedCrop(448, scale=(0.5, 0.75), ratio=(1.0, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomChoice([transforms.RandomRotation((a, a)) for a in (0, 90, 180, 270)]),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02),
        transforms.ToTensor(),
        normalize,
    ])
    eval_448 = transforms.Compose([
        transforms.Resize((448, 597)), transforms.ToTensor(), normalize,
    ])
    train_loader, val_loader = make_loaders(train_448, eval_448, batch_size=32)

    model = load_for_finetuning("baseline_best.pth")
    optimizer = torch.optim.AdamW([
        {"params": model.layer3.parameters(), "lr": 3e-5},
        {"params": model.layer4.parameters(), "lr": 1e-4},
        {"params": model.fc.parameters(), "lr": 3e-4},
    ], weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)

    run_experiment("finetune_448", model, optimizer, make_criterion(), train_loader,
                   val_loader, epochs=20, scheduler=scheduler, patience=6)
