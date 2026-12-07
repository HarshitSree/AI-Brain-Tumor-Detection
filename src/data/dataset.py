"""PyTorch Dataset and DataLoader utilities for Brain Tumor MRI classification."""

from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.data.preprocessing import get_transforms, preprocess_mri


class BrainTumorDataset(Dataset):
    """PyTorch Dataset reading MRI images from a split manifest DataFrame."""

    def __init__(
        self,
        df: pd.DataFrame,
        image_size: int = 224,
        crop_brain: bool = True,
        use_clahe: bool = True,
        is_train: bool = True,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.image_size = image_size
        self.crop_brain = crop_brain
        self.use_clahe = use_clahe
        self.transforms = get_transforms(image_size=image_size, is_train=is_train)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        bgr = cv2.imread(row["filepath"])
        if bgr is None:
            raise FileNotFoundError(f"Unable to read image: {row['filepath']}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        processed = preprocess_mri(
            rgb,
            image_size=self.image_size,
            crop_brain=self.crop_brain,
            use_clahe=self.use_clahe,
        )
        augmented = self.transforms(image=processed)
        return augmented["image"], int(row["class_idx"])


def compute_class_weights(df: pd.DataFrame, num_classes: int) -> torch.Tensor:
    """Compute inverse-frequency class weights for balanced cross-entropy loss."""
    counts = np.bincount(df["class_idx"].to_numpy(), minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


def create_dataloaders(cfg: Dict) -> Tuple[DataLoader, DataLoader, DataLoader, torch.Tensor]:
    """Create train, val, and test DataLoaders from processed/splits.csv."""
    manifest_path = Path(cfg["data"]["processed_dir"]) / "splits.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Split manifest not found at {manifest_path}. Run `python -m src.data.prepare_splits` first."
        )

    manifest = pd.read_csv(manifest_path)
    image_size = int(cfg["data"]["image_size"])
    crop_brain = bool(cfg["data"]["crop_brain"])
    use_clahe = bool(cfg["data"]["use_clahe"])
    num_workers = int(cfg["data"]["num_workers"])
    batch_size = int(cfg["training"]["batch_size"])
    num_classes = len(cfg["data"]["classes"])

    train_df = manifest[manifest["split"] == "train"]
    val_df = manifest[manifest["split"] == "val"]
    test_df = manifest[manifest["split"] == "test"]

    train_ds = BrainTumorDataset(train_df, image_size, crop_brain, use_clahe, is_train=True)
    val_ds = BrainTumorDataset(val_df, image_size, crop_brain, use_clahe, is_train=False)
    test_ds = BrainTumorDataset(test_df, image_size, crop_brain, use_clahe, is_train=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    class_weights = compute_class_weights(train_df, num_classes)
    return train_loader, val_loader, test_loader, class_weights
