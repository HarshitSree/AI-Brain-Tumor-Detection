"""Training pipeline for Brain Tumor Multi-Class Classification."""

import argparse
import json
import random
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm

from src.data.dataset import create_dataloaders
from src.models.classifier import BrainTumorClassifier, get_device


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer = None,
    scaler: torch.amp.GradScaler = None,
) -> Tuple[float, float, float]:
    """Run one training or validation epoch and return (loss, accuracy, macro_f1)."""
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    all_preds, all_targets = [], []
    use_amp = device.type == "cuda"

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, targets in tqdm(loader, leave=False, desc="Train" if is_train else "Val"):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, targets)

            if is_train:
                if scaler is not None and use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds = logits.argmax(dim=1).detach().cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(targets.detach().cpu().numpy())

    avg_loss = total_loss / max(len(loader.dataset), 1)
    acc = accuracy_score(all_targets, all_preds)
    macro_f1 = f1_score(all_targets, all_preds, average="macro")
    return avg_loss, acc, macro_f1


def train(config_path: str, backbone_override: str = None) -> None:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg: Dict = yaml.safe_load(f)

    if backbone_override:
        cfg["model"]["backbone"] = backbone_override

    set_seed(int(cfg["seed"]))
    device = get_device()
    print(f"Using device: {device} | Backbone: {cfg['model']['backbone']}")

    train_loader, val_loader, _, class_weights = create_dataloaders(cfg)
    classes = cfg["data"]["classes"]

    model = BrainTumorClassifier(
        backbone=cfg["model"]["backbone"],
        num_classes=len(classes),
        pretrained=bool(cfg["model"]["pretrained"]),
        drop_rate=float(cfg["model"]["drop_rate"]),
    ).to(device)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device),
        label_smoothing=float(cfg["training"]["label_smoothing"]),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["training"]["learning_rate"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
    )
    epochs = int(cfg["training"]["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    ckpt_dir = Path(cfg["training"]["checkpoint_dir"])
    out_dir = Path(cfg["training"]["output_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    best_f1 = -1.0
    patience = int(cfg["training"]["early_stopping_patience"])
    no_improve = 0
    history = []

    for epoch in range(1, epochs + 1):
        train_loss, train_acc, train_f1 = run_epoch(model, train_loader, criterion, device, optimizer, scaler)
        val_loss, val_acc, val_f1 = run_epoch(model, val_loader, criterion, device)
        scheduler.step()

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "train_f1": train_f1,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "val_f1": val_f1,
            }
        )
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} F1: {train_f1:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} F1: {val_f1:.4f}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            no_improve = 0
            ckpt_path = ckpt_dir / f"{cfg['model']['backbone']}_best.pt"
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "backbone": cfg["model"]["backbone"],
                    "classes": classes,
                    "config": cfg,
                    "val_f1": val_f1,
                    "val_acc": val_acc,
                },
                ckpt_path,
            )
            print(f"  -> Saved new best checkpoint to {ckpt_path} (Val F1: {best_f1:.4f})")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping triggered after {epoch} epochs without Val F1 improvement.")
                break

    hist_path = out_dir / f"{cfg['model']['backbone']}_history.json"
    with hist_path.open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"Training complete. Best Val Macro-F1: {best_f1:.4f}. History saved to {hist_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Brain Tumor MRI classifier.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--backbone", type=str, default=None, help="Override backbone in config.yaml")
    args = parser.parse_args()
    train(args.config, args.backbone)
