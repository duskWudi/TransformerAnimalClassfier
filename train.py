"""
Fine-tune a ResNet model on the Oxford-IIIT Pet dataset (37 cat & dog breeds).
Run: python train.py
The trained model will be saved to models/animal_classifier.pt
"""

import os
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from tqdm import tqdm

# Config
DATA_DIR = "data"
MODEL_DIR = "models"
BATCH_SIZE = 32
EPOCHS = 10
LR = 1e-4
IMAGE_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Oxford Pets image norm (ImageNet)
NORMALIZE = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225],
)

TRAIN_TRANSFORM = transforms.Compose([
    transforms.RandomResizedCrop(IMAGE_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    NORMALIZE,
])

VAL_TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    NORMALIZE,
])


def get_dataloaders():
    """Download Oxford-IIIT Pet and create dataloaders."""
    print("Downloading Oxford-IIIT Pet dataset (first run may take a few minutes)...", flush=True)
    train_ds = datasets.OxfordIIITPet(
        root=DATA_DIR,
        split="trainval",
        target_types="breed",
        download=True,
        transform=TRAIN_TRANSFORM,
    )
    test_ds = datasets.OxfordIIITPet(
        root=DATA_DIR,
        split="test",
        target_types="breed",
        download=True,
        transform=VAL_TRANSFORM,
    )
    # Get class names (breed names)
    classes = train_ds.classes
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    return train_loader, test_loader, classes


def build_model(num_classes: int):
    """ResNet18 pre-trained on ImageNet, replace classifier for fine-tuning."""
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model.to(DEVICE)


def train_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in tqdm(loader, desc="Train", leave=False):
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        out = model(images)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        pred = out.argmax(dim=1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)
    return total_loss / len(loader), correct / total


@torch.no_grad()
def eval_epoch(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in tqdm(loader, desc="Eval", leave=False):
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        out = model(images)
        loss = criterion(out, labels)
        total_loss += loss.item()
        pred = out.argmax(dim=1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)
    return total_loss / len(loader), correct / total


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    train_loader, test_loader, classes = get_dataloaders()
    num_classes = len(classes)

    model = build_model(num_classes)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    print(f"Training on {DEVICE} for {EPOCHS} epochs, {num_classes} classes", flush=True)
    best_acc = 0.0

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc = eval_epoch(model, test_loader, criterion)
        # Newline + flush so this line is visible after tqdm bars
        print(f"\n[Epoch {epoch}/{EPOCHS}] Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}", flush=True)

        if val_acc > best_acc:
            best_acc = val_acc
            save_path = os.path.join(MODEL_DIR, "animal_classifier.pt")
            torch.save({
                "model_state_dict": model.state_dict(),
                "num_classes": num_classes,
                "classes": classes,
                "epoch": epoch,
            }, save_path)
            print(f"  -> Saved best model to {save_path} (acc={val_acc:.4f})", flush=True)

    # Save class names for the API
    classes_path = os.path.join(MODEL_DIR, "classes.json")
    with open(classes_path, "w") as f:
        json.dump(classes, f, indent=2)
    print(f"\nClasses saved to {classes_path}", flush=True)
    print("Done. Run the app with: uvicorn main:app --reload", flush=True)
