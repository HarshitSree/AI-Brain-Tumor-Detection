"""Weakly-supervised tumor localization from XAI saliency heatmaps."""

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np


@dataclass
class TumorBoundingBox:
    x1: int
    y1: int
    x2: int
    y2: int
    area_ratio: float
    peak_score: float


def extract_tumor_localization(
    rgb_uint8: np.ndarray,
    heatmap: np.ndarray,
    predicted_class: str,
    threshold: float = 0.50,
    min_area_ratio: float = 0.01,
) -> Tuple[np.ndarray, List[TumorBoundingBox]]:
    """Extract tumor bounding boxes and draw localization overlay on the MRI.

    If predicted_class is 'notumor', suppresses bounding boxes to prevent false-positive overlays.
    """
    annotated = rgb_uint8.copy()
    if predicted_class.lower() == "notumor":
        return annotated, []

    h, w = heatmap.shape[:2]
    binary_mask = (heatmap >= threshold).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: List[TumorBoundingBox] = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        area_ratio = area / float(h * w)
        if area_ratio < min_area_ratio:
            continue

        x, y, bw, bh = cv2.boundingRect(cnt)
        x1, y1, x2, y2 = x, y, x + bw, y + bh
        peak_score = float(heatmap[y1:y2, x1:x2].max())
        boxes.append(
            TumorBoundingBox(
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                area_ratio=area_ratio,
                peak_score=peak_score,
            )
        )

        # Draw contour and bounding box
        cv2.drawContours(annotated, [cnt], -1, (0, 255, 180), 1)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 64, 64), 2)
        label = f"{predicted_class} ({peak_score:.2f})"
        cv2.putText(
            annotated,
            label,
            (x1, max(16, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 64, 64),
            1,
            cv2.LINE_AA,
        )

    boxes.sort(key=lambda b: b.peak_score, reverse=True)
    return annotated, boxes
