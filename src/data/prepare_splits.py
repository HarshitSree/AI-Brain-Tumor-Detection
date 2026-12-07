"""Leakage-free dataset indexing and stratified train/val/test splitting."""

import argparse
import hashlib
from pathlib import Path
from typing import Dict, List

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

CLASS_ALIASES: Dict[str, str] = {
    "glioma": "glioma",
    "glioma_tumor": "glioma",
    "meningioma": "meningioma",
    "meningioma_tumor": "meningioma",
    "notumor": "notumor",
    "no_tumor": "notumor",
    "normal": "notumor",
    "pituitary": "pituitary",
    "pituitary_tumor": "pituitary",
}


def compute_file_md5(filepath: Path) -> str:
    """Compute MD5 hash of a file for exact-duplicate deduplication."""
    hasher = hashlib.md5()
    with filepath.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def discover_images(raw_dir: Path, classes: List[str]) -> pd.DataFrame:
    """Recursively discover MRI images under raw_dir and map folder names to canonical classes."""
    class_to_idx = {name: idx for idx, name in enumerate(classes)}
    records = []
    seen_hashes = set()
    duplicates_removed = 0

    for path in sorted(raw_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        parent_name = path.parent.name.lower().strip()
        canonical_label = CLASS_ALIASES.get(parent_name)
        if canonical_label is None or canonical_label not in class_to_idx:
            continue

        file_hash = compute_file_md5(path)
        if file_hash in seen_hashes:
            duplicates_removed += 1
            continue
        seen_hashes.add(file_hash)

        records.append(
            {
                "filepath": str(path),
                "label": canonical_label,
                "class_idx": class_to_idx[canonical_label],
            }
        )

    df = pd.DataFrame(records)
    print(f"Discovered {len(df)} unique images across {len(classes)} classes (removed {duplicates_removed} exact duplicates).")
    return df


def create_splits(config_path: str) -> Path:
    """Generate stratified train/val/test manifest CSV in processed_dir."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    raw_dir = Path(cfg["data"]["raw_dir"])
    processed_dir = Path(cfg["data"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    classes = cfg["data"]["classes"]
    val_split = float(cfg["data"]["val_split"])
    test_split = float(cfg["data"]["test_split"])
    seed = int(cfg["seed"])

    df = discover_images(raw_dir, classes)
    if df.empty:
        raise RuntimeError(
            f"No valid MRI images found in '{raw_dir}'. "
            f"Expected subdirectories named {classes} (or Kaggle Training/Testing folders)."
        )

    train_val_df, test_df = train_test_split(
        df,
        test_size=test_split,
        stratify=df["class_idx"],
        random_state=seed,
    )

    relative_val = val_split / (1.0 - test_split)
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=relative_val,
        stratify=train_val_df["class_idx"],
        random_state=seed,
    )

    train_df = train_df.assign(split="train")
    val_df = val_df.assign(split="val")
    test_df = test_df.assign(split="test")

    manifest = pd.concat([train_df, val_df, test_df], ignore_index=True)
    out_path = processed_dir / "splits.csv"
    manifest.to_csv(out_path, index=False)

    print(f"Saved split manifest to {out_path}")
    print(manifest.groupby(["split", "label"]).size().unstack(fill_value=0))
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare deduplicated stratified MRI dataset splits.")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config YAML.")
    args = parser.parse_args()
    create_splits(args.config)
