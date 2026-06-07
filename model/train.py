# ============================================================
# model/train.py
# Training script for the CropGuard AI model.
#
# HOW TO RUN:
#   1. Download PlantVillage dataset from Kaggle
#   2. Extract it to: data/PlantVillage/
#   3. Run: python model/train.py
#
# Dataset structure expected:
#   data/PlantVillage/
#       Apple___Apple_scab/       ← class folders
#           image1.jpg
#           image2.jpg
#       Apple___Black_rot/
#       ...
# ============================================================

import os
import json
import time
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets
from torchvision.transforms import (
    Compose, Resize, CenterCrop, RandomHorizontalFlip,
    RandomRotation, ColorJitter, ToTensor, Normalize, RandomResizedCrop
)
from loguru import logger
from tqdm import tqdm

# Import project modules
sys.path.append(str(Path(__file__).parent.parent))
from config import MODEL_CONFIG, TRAIN_CONFIG, DATA_DIR
from model.model import CropDiseaseClassifier


# ── Configure Logger ──────────────────────────────────────────
logger.add("logs/training.log", rotation="50 MB", level="INFO")


# ── Data Augmentation ─────────────────────────────────────────
def get_train_transform():
    """Heavy augmentation for training to prevent overfitting."""
    return Compose([
        RandomResizedCrop(224, scale=(0.7, 1.0)),   # Random crop with scale
        RandomHorizontalFlip(p=0.5),                 # Horizontal flip
        RandomRotation(degrees=20),                  # Small rotation
        ColorJitter(                                 # Color augmentation
            brightness=0.3,
            contrast=0.3,
            saturation=0.3,
            hue=0.05
        ),
        ToTensor(),
        Normalize(                                   # ImageNet normalization
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])


def get_val_transform():
    """Minimal transform for validation — no augmentation."""
    return Compose([
        Resize(256),
        CenterCrop(224),
        ToTensor(),
        Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])


# ── Training Loop ─────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, criterion, device, epoch):
    """Run one full training epoch. Returns average loss and accuracy."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    progress = tqdm(loader, desc=f"Epoch {epoch} [Train]", leave=False)

    for images, labels in progress:
        images, labels = images.to(device), labels.to(device)

        # Zero gradients
        optimizer.zero_grad()

        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)

        # Backward pass + optimize
        loss.backward()

        # Gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        # Track metrics
        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += images.size(0)

        # Update progress bar
        progress.set_postfix({
            "loss": f"{loss.item():.4f}",
            "acc": f"{100. * correct / total:.1f}%"
        })

    avg_loss = total_loss / total
    accuracy = 100. * correct / total
    return avg_loss, accuracy


@torch.no_grad()
def validate(model, loader, criterion, device, epoch):
    """Run validation epoch. Returns average loss and accuracy."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    progress = tqdm(loader, desc=f"Epoch {epoch} [Val]  ", leave=False)

    for images, labels in progress:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += images.size(0)

        progress.set_postfix({
            "loss": f"{loss.item():.4f}",
            "acc": f"{100. * correct / total:.1f}%"
        })

    avg_loss = total_loss / total
    accuracy = 100. * correct / total
    return avg_loss, accuracy


# ── Main Training Function ────────────────────────────────────
def train():
    """Full training pipeline with early stopping and checkpoint saving."""

    # ── 1. Device Setup ───────────────────────────────────────
    device = torch.device(
        "cuda" if torch.cuda.is_available() else
        "mps"  if torch.backends.mps.is_available() else
        "cpu"
    )
    logger.info(f"Training on device: {device}")

    # ── 2. Dataset Loading ────────────────────────────────────
    dataset_path = DATA_DIR / "PlantVillage"

    if not dataset_path.exists():
        logger.error(
            f"Dataset not found at {dataset_path}\n"
            "Please download PlantVillage from Kaggle:\n"
            "  kaggle datasets download -d emmarex/plantdisease\n"
            "Then extract to: data/PlantVillage/"
        )
        sys.exit(1)

    logger.info(f"Loading dataset from {dataset_path}...")

    # Full dataset with train transforms
    full_dataset = datasets.ImageFolder(
        root=str(dataset_path),
        transform=get_train_transform(),
    )

    class_names = full_dataset.classes
    num_classes = len(class_names)
    logger.info(f"Found {len(full_dataset)} images across {num_classes} classes")

    # Save class names to JSON for inference
    class_names_path = MODEL_CONFIG["class_names_path"]
    with open(class_names_path, "w") as f:
        json.dump(class_names, f, indent=2)
    logger.info(f"Saved class names to {class_names_path}")

    # Train/Validation split
    val_size = int(len(full_dataset) * TRAIN_CONFIG["val_split"])
    train_size = len(full_dataset) - val_size

    train_dataset, val_dataset = random_split(
        full_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(TRAIN_CONFIG["seed"])
    )

    # Apply validation transforms to val subset
    val_dataset.dataset.transform = get_val_transform()

    # DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=TRAIN_CONFIG["batch_size"],
        shuffle=True,
        num_workers=TRAIN_CONFIG["num_workers"],
        pin_memory=True if device.type == "cuda" else False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=TRAIN_CONFIG["batch_size"],
        shuffle=False,
        num_workers=TRAIN_CONFIG["num_workers"],
        pin_memory=True if device.type == "cuda" else False,
    )

    # ── 3. Model, Loss, Optimizer ─────────────────────────────
    model = CropDiseaseClassifier(num_classes=num_classes).to(device)

    # Freeze backbone initially; only train classifier head for first 5 epochs
    for param in model.backbone.parameters():
        param.requires_grad = False

    # Loss: CrossEntropy with label smoothing to reduce overconfidence
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # Optimizer: AdamW (better regularization than Adam)
    optimizer = optim.AdamW(
        model.classifier.parameters(),    # Only classifier params initially
        lr=TRAIN_CONFIG["learning_rate"],
        weight_decay=TRAIN_CONFIG["weight_decay"],
    )

    # LR Scheduler: Cosine annealing for smooth LR decay
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=TRAIN_CONFIG["epochs"],
        eta_min=1e-6,
    )

    # ── 4. Training Loop ──────────────────────────────────────
    best_val_acc = 0.0
    patience_counter = 0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    logger.info(f"Starting training for {TRAIN_CONFIG['epochs']} epochs...")
    start_time = time.time()

    for epoch in range(1, TRAIN_CONFIG["epochs"] + 1):

        # Unfreeze backbone after epoch 5 for fine-tuning
        if epoch == 6:
            logger.info("Unfreezing backbone for full fine-tuning...")
            for param in model.parameters():
                param.requires_grad = True
            optimizer = optim.AdamW(
                model.parameters(),
                lr=TRAIN_CONFIG["learning_rate"] / 10,   # Lower LR for backbone
                weight_decay=TRAIN_CONFIG["weight_decay"],
            )
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=TRAIN_CONFIG["epochs"] - epoch,
                eta_min=1e-7,
            )

        # Train
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device, epoch
        )

        # Validate
        val_loss, val_acc = validate(
            model, val_loader, criterion, device, epoch
        )

        # Update scheduler
        scheduler.step()

        # Record history
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        current_lr = optimizer.param_groups[0]["lr"]
        logger.info(
            f"Epoch {epoch:2d}/{TRAIN_CONFIG['epochs']} | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.1f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.1f}% | "
            f"LR: {current_lr:.2e}"
        )

        # ── Save Best Model ───────────────────────────────────
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0

            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
                "class_names": class_names,
                "config": MODEL_CONFIG,
            }, MODEL_CONFIG["model_path"])

            logger.info(f"✅ New best model saved! Val Acc: {val_acc:.1f}%")
        else:
            patience_counter += 1
            if patience_counter >= TRAIN_CONFIG["early_stopping_patience"]:
                logger.info(
                    f"Early stopping triggered after {epoch} epochs. "
                    f"Best Val Acc: {best_val_acc:.1f}%"
                )
                break

    # ── Training Complete ─────────────────────────────────────
    total_time = (time.time() - start_time) / 60
    logger.info(
        f"\n{'='*50}\n"
        f"Training Complete!\n"
        f"Best Validation Accuracy: {best_val_acc:.1f}%\n"
        f"Total Training Time: {total_time:.1f} minutes\n"
        f"Model saved to: {MODEL_CONFIG['model_path']}\n"
        f"{'='*50}"
    )

    # Save training history
    history_path = DATA_DIR / "training_history.json"
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    logger.info(f"Training history saved to {history_path}")

    return best_val_acc


if __name__ == "__main__":
    train()
