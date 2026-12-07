"""End-to-end unit and smoke tests using synthetic MRI images."""

import unittest

import numpy as np
import torch

from src.data.preprocessing import get_transforms, preprocess_mri
from src.models.classifier import BrainTumorClassifier
from src.models.segmenter import AttentionUNet, compute_segmentation_metrics
from src.xai.cam_explainer import generate_cam_heatmap
from src.xai.faithfulness import compute_deletion_insertion_auc
from src.xai.localizer import extract_tumor_localization


def make_synthetic_mri(size: int = 256) -> np.ndarray:
    """Create a synthetic brain MRI image with a bright circular lesion."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    center = (size // 2, size // 2)
    yy, xx = np.ogrid[:size, :size]
    brain_mask = (xx - center[0]) ** 2 + (yy - center[1]) ** 2 <= (size * 0.35) ** 2
    img[brain_mask] = [90, 90, 90]

    lesion_mask = (xx - int(size * 0.58)) ** 2 + (yy - int(size * 0.44)) ** 2 <= (size * 0.08) ** 2
    img[lesion_mask] = [225, 225, 225]
    return img


class TestBrainTumorPipeline(unittest.TestCase):
    def test_preprocessing_and_transforms(self) -> None:
        raw = make_synthetic_mri(256)
        processed = preprocess_mri(raw, image_size=224, crop_brain=True, use_clahe=True)
        self.assertEqual(processed.shape, (224, 224, 3))
        self.assertEqual(processed.dtype, np.uint8)

        tfms = get_transforms(image_size=224, is_train=False)
        tensor = tfms(image=processed)["image"]
        self.assertEqual(tensor.shape, (3, 224, 224))

    def test_classifier_xai_localization_and_faithfulness(self) -> None:
        raw = make_synthetic_mri(256)
        processed = preprocess_mri(raw, image_size=224, crop_brain=True, use_clahe=True)
        tensor = get_transforms(image_size=224, is_train=False)(image=processed)["image"].unsqueeze(0)

        model = BrainTumorClassifier(backbone="resnet18", num_classes=4, pretrained=False)
        model.eval()

        logits = model(tensor)
        self.assertEqual(logits.shape, (1, 4))

        rgb_float = processed.astype(np.float32) / 255.0
        for method in ("gradcam", "gradcam++"):
            heatmap, overlay = generate_cam_heatmap(
                classifier=model,
                input_tensor=tensor,
                rgb_float=rgb_float,
                target_class_idx=0,
                method=method,
            )
            self.assertEqual(heatmap.shape, (224, 224))
            self.assertGreaterEqual(float(heatmap.min()), 0.0)
            self.assertLessEqual(float(heatmap.max()), 1.0)
            self.assertEqual(overlay.shape, (224, 224, 3))

        # Test localization for tumor class vs notumor suppression
        annotated, _ = extract_tumor_localization(
            rgb_uint8=processed,
            heatmap=heatmap,
            predicted_class="glioma",
            threshold=0.5,
        )
        self.assertEqual(annotated.shape, (224, 224, 3))

        suppressed, boxes_no_tumor = extract_tumor_localization(
            rgb_uint8=processed,
            heatmap=heatmap,
            predicted_class="notumor",
            threshold=0.5,
        )
        self.assertEqual(boxes_no_tumor, [])
        self.assertEqual(suppressed.shape, (224, 224, 3))

        metrics = compute_deletion_insertion_auc(model, tensor, heatmap, target_class_idx=0, steps=5)
        self.assertIn("deletion_auc", metrics)
        self.assertIn("insertion_auc", metrics)

    def test_attention_unet_forward_and_metrics(self) -> None:
        seg_model = AttentionUNet(in_channels=3, out_channels=1, base_ch=16)
        x = torch.randn(2, 3, 128, 128)
        logits = seg_model(x)
        self.assertEqual(logits.shape, (2, 1, 128, 128))

        targets = torch.randint(0, 2, (2, 1, 128, 128)).float()
        scores = compute_segmentation_metrics(logits, targets)
        self.assertGreaterEqual(scores["dice"], 0.0)
        self.assertLessEqual(scores["dice"], 1.0)
        self.assertGreaterEqual(scores["iou"], 0.0)
        self.assertLessEqual(scores["iou"], 1.0)


if __name__ == "__main__":
    unittest.main()
