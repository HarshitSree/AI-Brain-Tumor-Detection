"""Quantitative XAI faithfulness metrics: Deletion and Insertion AUC."""

from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F

from src.models.classifier import BrainTumorClassifier


def compute_deletion_insertion_auc(
    classifier: BrainTumorClassifier,
    input_tensor: torch.Tensor,
    heatmap: np.ndarray,
    target_class_idx: int,
    steps: int = 20,
) -> Dict[str, float]:
    """Compute Deletion AUC (lower is better) and Insertion AUC (higher is better).

    Progressively masks or reveals the highest-saliency pixels and measures
    the area under the target-class probability curve.
    """
    classifier.eval()
    _, _, h, w = input_tensor.shape
    flat_order = np.argsort(heatmap.reshape(-1))[::-1]
    total_pixels = h * w
    step_size = max(1, total_pixels // steps)

    del_img = input_tensor.clone()
    ins_img = torch.zeros_like(input_tensor)

    del_scores = []
    ins_scores = []

    with torch.no_grad():
        for step in range(steps + 1):
            del_prob = F.softmax(classifier(del_img), dim=1)[0, target_class_idx].item()
            ins_prob = F.softmax(classifier(ins_img), dim=1)[0, target_class_idx].item()
            del_scores.append(del_prob)
            ins_scores.append(ins_prob)

            if step < steps:
                start = step * step_size
                end = min(total_pixels, (step + 1) * step_size)
                idx = flat_order[start:end]
                ys = torch.from_numpy(idx // w).long()
                xs = torch.from_numpy(idx % w).long()
                del_img[0, :, ys, xs] = 0.0
                ins_img[0, :, ys, xs] = input_tensor[0, :, ys, xs]

    x_axis = np.linspace(0.0, 1.0, len(del_scores))
    return {
        "deletion_auc": float(np.trapezoid(del_scores, x_axis)),
        "insertion_auc": float(np.trapezoid(ins_scores, x_axis)),
    }
