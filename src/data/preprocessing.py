"""MRI preprocessing and Albumentations transform pipelines."""

from typing import Tuple

import albumentations as A
import cv2
import numpy as np
from albumentations.pytorch import ToTensorV2

IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)


def crop_brain_contour(image: np.ndarray, margin: int = 8) -> np.ndarray:
    """Crop the tight bounding box around the brain region to remove black margins.

    Falls back to the original image if no valid contour is detected.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return image

    largest = max(contours, key=cv2.contourArea)
    h, w = image.shape[:2]
    if cv2.contourArea(largest) < 0.05 * (h * w):
        return image

    x, y, bw, bh = cv2.boundingRect(largest)
    x1 = max(0, x - margin)
    y1 = max(0, y - margin)
    x2 = min(w, x + bw + margin)
    y2 = min(h, y + bh + margin)
    return image[y1:y2, x1:x2]


def apply_clahe(image: np.ndarray, clip_limit: float = 2.0, tile_grid: Tuple[int, int] = (8, 8)) -> np.ndarray:
    """Apply CLAHE contrast enhancement on the luminance channel of an RGB MRI."""
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    l_enhanced = clahe.apply(l_chan)
    merged = cv2.merge((l_enhanced, a_chan, b_chan))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def preprocess_mri(
    image: np.ndarray,
    image_size: int = 224,
    crop_brain: bool = True,
    use_clahe: bool = True,
) -> np.ndarray:
    """Standardize an RGB MRI image for model training or inference."""
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)

    if crop_brain:
        image = crop_brain_contour(image)
    if use_clahe:
        image = apply_clahe(image)

    return cv2.resize(image, (image_size, image_size), interpolation=cv2.INTER_AREA)


def get_transforms(image_size: int = 224, is_train: bool = True) -> A.Compose:
    """Return Albumentations transform pipeline for training or evaluation."""
    if is_train:
        return A.Compose(
            [
                A.Resize(image_size, image_size),
                A.HorizontalFlip(p=0.5),
                A.Affine(
                    scale=(0.92, 1.08),
                    translate_percent=(-0.05, 0.05),
                    rotate=(-15, 15),
                    border_mode=cv2.BORDER_CONSTANT,
                    p=0.6,
                ),
                A.RandomBrightnessContrast(brightness_limit=0.12, contrast_limit=0.12, p=0.4),
                A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                ToTensorV2(),
            ]
        )

    return A.Compose(
        [
            A.Resize(image_size, image_size),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )
