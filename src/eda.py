"""Exploratory Data Analysis (EDA) script for the prepared MRI split manifest."""

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import yaml


def run_eda(config_path: str) -> None:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    manifest_path = Path(cfg["data"]["processed_dir"]) / "splits.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Split manifest not found at {manifest_path}. Run prepare_splits first.")

    df = pd.read_csv(manifest_path)
    out_dir = Path(cfg["training"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== Dataset Summary ===")
    print(f"Total unique images: {len(df)}")
    print("\nSplit x Class counts:")
    summary = df.groupby(["split", "label"]).size().unstack(fill_value=0)
    print(summary)

    # Plot class distribution per split
    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x="label", hue="split")
    plt.title("Brain Tumor MRI Class Distribution Across Splits")
    plt.xlabel("Tumor Class")
    plt.ylabel("Image Count")
    plt.tight_layout()
    dist_path = out_dir / "eda_class_distribution.png"
    plt.savefig(dist_path, dpi=200)
    plt.close()

    # Sample resolution stats (up to 300 images for speed)
    sample_df = df.sample(n=min(300, len(df)), random_state=int(cfg["seed"]))
    widths, heights = [], []
    for fp in sample_df["filepath"]:
        img = cv2.imread(fp)
        if img is not None:
            h, w = img.shape[:2]
            widths.append(w)
            heights.append(h)

    if widths:
        print(
            f"\nSampled {len(widths)} images | "
            f"Width range: [{min(widths)}, {max(widths)}] | "
            f"Height range: [{min(heights)}, {max(heights)}]"
        )
    print(f"Saved class distribution plot to {dist_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run EDA on Brain Tumor MRI splits.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    args = parser.parse_args()
    run_eda(args.config)
