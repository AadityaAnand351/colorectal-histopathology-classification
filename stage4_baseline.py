"""Stage 4: ResNet50 baseline. ImageNet features frozen, only the final layer trained."""
import torch
import torch.nn as nn
from torchvision import models, transforms
from torchvision.models import ResNet50_Weights

from common import (device, eval_224, make_criterion, make_loaders, normalize,
                    restore_images, run_experiment, set_seed)

if __name__ == "__main__":
    restore_images()
    set_seed()

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        normalize,
    ])
    train_loader, val_loader = make_loaders(train_transform, eval_224, batch_size=16)

    model = models.resnet50(weights=ResNet50_Weights.DEFAULT)
    for param in model.parameters():
        param.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, 4)
    model = model.to(device)

    optimizer = torch.optim.AdamW(model.fc.parameters(), lr=1e-3, weight_decay=1e-4)
    run_experiment("baseline", model, optimizer, make_criterion(),
                   train_loader, val_loader, epochs=10)
