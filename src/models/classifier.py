"""PyTorch timm-based multi-class brain tumor classifier and CAM target-layer resolver."""

from typing import List

import timm
import torch
import torch.nn as nn


class BrainTumorClassifier(nn.Module):
    """Transfer-learning classifier wrapping a timm backbone."""

    def __init__(
        self,
        backbone: str = "convnext_tiny",
        num_classes: int = 4,
        pretrained: bool = True,
        drop_rate: float = 0.3,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone
        self.model = timm.create_model(
            backbone,
            pretrained=pretrained,
            num_classes=num_classes,
            drop_rate=drop_rate,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


def get_device() -> torch.device:
    """Select the best available accelerator (CUDA, Apple MPS, or CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_target_layers(classifier: BrainTumorClassifier) -> List[nn.Module]:
    """Return the final spatial feature layer(s) for Grad-CAM family methods."""
    name = classifier.backbone_name.lower()
    m = classifier.model

    if "convnext" in name:
        return [m.stages[-1].blocks[-1].conv_dw]
    if "efficientnet" in name:
        return [m.conv_head]
    if "resnet" in name:
        return [m.layer4[-1]]

    # Generic fallback: last Conv2d layer in the model
    conv_layers = [mod for mod in m.modules() if isinstance(mod, nn.Conv2d)]
    if not conv_layers:
        raise ValueError(f"Could not resolve a Conv2d target layer for backbone '{classifier.backbone_name}'.")
    return [conv_layers[-1]]
