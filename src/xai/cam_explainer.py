"""Unified Explainable AI (Grad-CAM, Grad-CAM++, Score-CAM) wrapper."""

from typing import Dict, Tuple, Type

import numpy as np
import torch
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus, ScoreCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from src.models.classifier import BrainTumorClassifier, get_target_layers

CAM_METHODS: Dict[str, Type] = {
    "gradcam": GradCAM,
    "gradcam++": GradCAMPlusPlus,
    "scorecam": ScoreCAM,
}


def generate_cam_heatmap(
    classifier: BrainTumorClassifier,
    input_tensor: torch.Tensor,
    rgb_float: np.ndarray,
    target_class_idx: int,
    method: str = "gradcam++",
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a [0, 1] saliency heatmap and its RGB overlay.

    Args:
        classifier: Trained BrainTumorClassifier in eval mode.
        input_tensor: Normalized tensor of shape (1, 3, H, W).
        rgb_float: Preprocessed RGB image scaled to [0, 1] of shape (H, W, 3).
        target_class_idx: Class index to explain.
        method: One of 'gradcam', 'gradcam++', 'scorecam'.

    Returns:
        (grayscale_cam, cam_overlay_uint8)
    """
    key = method.lower().strip()
    if key not in CAM_METHODS:
        raise ValueError(f"Unsupported XAI method '{method}'. Choose from {list(CAM_METHODS.keys())}.")

    target_layers = get_target_layers(classifier)
    cam_cls = CAM_METHODS[key]
    targets = [ClassifierOutputTarget(target_class_idx)]

    with cam_cls(model=classifier, target_layers=target_layers) as cam:
        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0]

    grayscale_cam = np.clip(grayscale_cam, 0.0, 1.0)
    overlay = show_cam_on_image(rgb_float, grayscale_cam, use_rgb=True)
    return grayscale_cam, overlay
