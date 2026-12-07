"""Test-set evaluation, confusion matrix, and multi-class ROC-AUC plots."""

import argparse
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

from src.data.dataset import create_dataloaders
from src.models.classifier import BrainTumorClassifier, get_device


def plot_confusion_matrix(cm: np.ndarray, classes: List[str], save_path: Path) -> None:
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes)
    plt.title("Test Set Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def plot_roc_curves(y_true: np.ndarray, y_probs: np.ndarray, classes: List[str], save_path: Path) -> None:
    y_bin = label_binarize(y_true, classes=list(range(len(classes))))
    plt.figure(figsize=(8, 6))
    for i, name in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_probs[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {roc_auc:.4f})")

    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Multi-Class ROC Curves")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def evaluate(config_path: str, checkpoint_path: str) -> None:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg: Dict = yaml.safe_load(f)

    device = get_device()
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    backbone = ckpt["backbone"]
    classes = ckpt["classes"]

    _, _, test_loader, _ = create_dataloaders(cfg)

    model = BrainTumorClassifier(
        backbone=backbone,
        num_classes=len(classes),
        pretrained=False,
        drop_rate=float(cfg["model"]["drop_rate"]),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    all_probs, all_preds, all_targets = [], [], []
    with torch.no_grad():
        for images, targets in test_loader:
            images = images.to(device)
            logits = model(images)
            probs = F.softmax(logits, dim=1).cpu().numpy()
            all_probs.append(probs)
            all_preds.extend(probs.argmax(axis=1))
            all_targets.extend(targets.numpy())

    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)
    y_probs = np.concatenate(all_probs, axis=0)

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    print(f"\n=== Test Evaluation ({backbone}) ===")
    print(f"Accuracy: {acc:.4f} | Macro-F1: {macro_f1:.4f}\n")
    print(classification_report(y_true, y_pred, target_names=classes, digits=4))

    out_dir = Path(cfg["training"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrix(confusion_matrix(y_true, y_pred), classes, out_dir / f"{backbone}_confusion_matrix.png")
    plot_roc_curves(y_true, y_probs, classes, out_dir / f"{backbone}_roc_curves.png")
    print(f"Saved confusion matrix & ROC curves to {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate trained Brain Tumor MRI classifier.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to *_best.pt checkpoint.")
    args = parser.parse_args()
    evaluate(args.config, args.checkpoint)
