"""Interactive Streamlit clinical demo for Explainable Brain Tumor MRI Analysis."""

from pathlib import Path
import sys

# Ensure project root is on sys.path when launched via `streamlit run app/streamlit_app.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
import yaml

from src.data.preprocessing import get_transforms, preprocess_mri
from src.models.classifier import BrainTumorClassifier, get_device
from src.xai.cam_explainer import generate_cam_heatmap
from src.xai.faithfulness import compute_deletion_insertion_auc
from src.xai.localizer import extract_tumor_localization


st.set_page_config(
    page_title="NeuroXAI — Brain Tumor MRI Analyzer",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}
.status-banner {
    padding: 1rem 1.25rem;
    border-radius: 12px;
    margin-bottom: 1rem;
    border: 1px solid rgba(255, 255, 255, 0.12);
}
.status-tumor {
    background: linear-gradient(135deg, rgba(239, 68, 68, 0.16), rgba(245, 158, 11, 0.10));
    border-left: 5px solid #ef4444;
}
.status-healthy {
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.16), rgba(59, 130, 246, 0.08));
    border-left: 5px solid #10b981;
}
.metric-card {
    background-color: rgba(255, 255, 255, 0.03);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 10px;
    padding: 0.9rem 1rem;
}
.small-muted {
    font-size: 0.85rem;
    opacity: 0.75;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

CLASS_DESCRIPTIONS = {
    "glioma": "Tumor arising from glial cells in the brain or spinal cord.",
    "meningioma": "Tumor forming in the meninges (membranes surrounding the brain).",
    "pituitary": "Tumor developing in the pituitary gland at the base of the brain.",
    "notumor": "No tumorous mass or abnormal lesion detected in the MRI slice.",
}


@st.cache_resource
def load_config(path: str = "configs/config.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@st.cache_resource
def load_model(checkpoint_path: str, drop_rate: float):
    device = get_device()
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = BrainTumorClassifier(
        backbone=ckpt["backbone"],
        num_classes=len(ckpt["classes"]),
        pretrained=False,
        drop_rate=drop_rate,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt["classes"], ckpt["backbone"], device


@st.cache_data
def get_sample_test_images(splits_csv_path: str):
    """Return one sample test image path per class for quick 1-click demos."""
    path = Path(splits_csv_path)
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    test_df = df[df["split"] == "test"]
    samples = {}
    for label in sorted(test_df["label"].unique()):
        subset = test_df[test_df["label"] == label]
        for _, row in subset.iterrows():
            img_path = ROOT_DIR / row["filepath"]
            if img_path.exists():
                samples[label] = str(img_path)
                break
    return samples


def main():
    cfg = load_config(str(ROOT_DIR / "configs/config.yaml"))
    ckpt_dir = ROOT_DIR / cfg["training"]["checkpoint_dir"]
    ckpt_files = sorted(ckpt_dir.glob("*.pt")) if ckpt_dir.exists() else []
    samples = get_sample_test_images(str(ROOT_DIR / cfg["data"]["processed_dir"] / "splits.csv"))

    # Header
    st.title("🧠 NeuroXAI: Brain Tumor Detection, Classification & Localization")
    st.markdown(
        "<span class='small-muted'>Explainable Deep Learning MRI Analysis — "
        "Multi-Class Classification (Glioma, Meningioma, Pituitary, No Tumor) with "
        "Grad-CAM, Grad-CAM++, and Score-CAM Localization.</span>",
        unsafe_allow_html=True,
    )

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Model & XAI Controls")
        if ckpt_files:
            selected_ckpt = st.selectbox(
                "Model Checkpoint",
                options=[str(p) for p in ckpt_files],
                format_func=lambda p: Path(p).name,
            )
        else:
            selected_ckpt = None
            st.warning("No checkpoint found in `checkpoints/`. Train a model first with `python -m src.train`.")

        xai_method = st.selectbox(
            "XAI Method",
            options=["gradcam++", "gradcam", "scorecam"],
            index=0,
            help="Grad-CAM++ gives sharper localization; Score-CAM is gradient-free (slower); Grad-CAM is the classic baseline.",
        )
        cam_threshold = st.slider(
            "Localization Threshold",
            min_value=0.20,
            max_value=0.85,
            value=float(cfg["xai"]["cam_threshold"]),
            step=0.05,
            help="Minimum CAM activation (0-1) used to extract the tumor bounding box.",
        )

        with st.expander("Preprocessing & Metrics", expanded=False):
            crop_brain = st.checkbox("Brain Contour Cropping", value=bool(cfg["data"]["crop_brain"]))
            use_clahe = st.checkbox("CLAHE Contrast Enhancement", value=bool(cfg["data"]["use_clahe"]))
            compute_faithfulness = st.checkbox(
                "Compute Deletion/Insertion AUC",
                value=False,
                help="Quantifies XAI faithfulness by progressively masking/revealing top-highlighted pixels.",
            )

        st.divider()
        st.subheader("🧪 Quick Demo Samples")
        sample_choice = st.selectbox(
            "Load a test-set MRI scan",
            options=["None (Upload my own)"] + [f"Sample: {k.upper()}" for k in samples.keys()],
        )

        st.caption("⚠️ Academic & research demo only — not for clinical use.")

    # Input source: uploaded file OR selected sample
    uploaded_file = st.file_uploader(
        "Upload a Brain MRI Scan (JPG, PNG, BMP, TIF)",
        type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
    )

    raw_rgb = None
    scan_name = None
    if uploaded_file is not None:
        raw_rgb = np.array(Image.open(uploaded_file).convert("RGB"))
        scan_name = uploaded_file.name
    elif sample_choice != "None (Upload my own)":
        chosen_label = sample_choice.replace("Sample: ", "").lower()
        sample_path = samples.get(chosen_label)
        if sample_path:
            raw_rgb = np.array(Image.open(sample_path).convert("RGB"))
            scan_name = f"{Path(sample_path).name} (ground truth: {chosen_label})"

    tab_diag, tab_compare, tab_eval = st.tabs(
        ["🔍 Diagnosis & Localization", "🔬 Compare XAI Methods", "📊 Model & Dataset Metrics"]
    )

    with tab_diag:
        if raw_rgb is None:
            st.info(
                "👆 Upload a brain MRI image above, or pick a **Quick Demo Sample** from the left sidebar to test immediately."
            )
        else:
            image_size = int(cfg["data"]["image_size"])
            processed_rgb = preprocess_mri(
                raw_rgb,
                image_size=image_size,
                crop_brain=crop_brain,
                use_clahe=use_clahe,
            )

            if selected_ckpt is None:
                st.image(processed_rgb, caption="Preprocessed MRI (No checkpoint loaded)", width=320)
            else:
                model, classes, backbone_name, device = load_model(selected_ckpt, float(cfg["model"]["drop_rate"]))
                transforms = get_transforms(image_size=image_size, is_train=False)
                input_tensor = transforms(image=processed_rgb)["image"].unsqueeze(0).to(device)

                with torch.no_grad():
                    logits = model(input_tensor)
                    probs = F.softmax(logits, dim=1)[0].cpu().numpy()

                pred_idx = int(np.argmax(probs))
                pred_class = classes[pred_idx]
                pred_conf = float(probs[pred_idx])
                tumor_detected = pred_class.lower() != "notumor"

                banner_cls = "status-tumor" if tumor_detected else "status-healthy"
                status_icon = "🔴" if tumor_detected else "🟢"
                status_text = "Tumor Detected" if tumor_detected else "No Tumor Detected"
                desc = CLASS_DESCRIPTIONS.get(pred_class.lower(), "")

                st.markdown(
                    f"""
                    <div class="status-banner {banner_cls}">
                        <div style="font-size: 1.2rem; font-weight: 700;">
                            {status_icon} {status_text} — {pred_class.upper()} ({pred_conf * 100:.2f}% confidence)
                        </div>
                        <div class="small-muted" style="margin-top: 0.25rem;">
                            Scan: <code>{scan_name}</code> &nbsp;|&nbsp; Backbone: <code>{backbone_name}</code> &nbsp;|&nbsp; {desc}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                rgb_float = processed_rgb.astype(np.float32) / 255.0
                heatmap, cam_overlay = generate_cam_heatmap(
                    classifier=model,
                    input_tensor=input_tensor,
                    rgb_float=rgb_float,
                    target_class_idx=pred_idx,
                    method=xai_method,
                )
                localized_img, boxes = extract_tumor_localization(
                    rgb_uint8=processed_rgb,
                    heatmap=heatmap,
                    predicted_class=pred_class,
                    threshold=cam_threshold,
                    min_area_ratio=float(cfg["xai"]["min_box_area_ratio"]),
                )

                v1, v2, v3 = st.columns(3)
                v1.image(processed_rgb, caption="1. Preprocessed MRI (Cropped + CLAHE)", use_container_width=True)
                v2.image(cam_overlay, caption=f"2. {xai_method.upper()} Attention Heatmap", use_container_width=True)
                v3.image(localized_img, caption="3. Tumor Localization Bounding Box", use_container_width=True)

                st.divider()
                st.subheader("Class Probability Breakdown")
                prob_df = pd.DataFrame(
                    {"Class": [c.capitalize() for c in classes], "Probability (%)": probs * 100.0}
                ).sort_values("Probability (%)", ascending=False)
                st.bar_chart(prob_df.set_index("Class"), color="#3b82f6")

                if compute_faithfulness:
                    with st.spinner("Computing Deletion & Insertion AUC..."):
                        scores = compute_deletion_insertion_auc(model, input_tensor, heatmap, pred_idx)
                    m1, m2 = st.columns(2)
                    m1.metric("Deletion AUC ↓", f"{scores['deletion_auc']:.4f}", help="Lower is better.")
                    m2.metric("Insertion AUC ↑", f"{scores['insertion_auc']:.4f}", help="Higher is better.")

    with tab_compare:
        st.subheader("Side-by-Side XAI Method Comparison")
        if raw_rgb is None or selected_ckpt is None:
            st.info("Load an MRI scan (upload or choose a Quick Demo Sample) to compare Grad-CAM, Grad-CAM++, and Score-CAM.")
        else:
            if st.button("Run All 3 XAI Methods on Current Scan", type="primary"):
                image_size = int(cfg["data"]["image_size"])
                processed_rgb = preprocess_mri(raw_rgb, image_size=image_size, crop_brain=crop_brain, use_clahe=use_clahe)
                model, classes, _, device = load_model(selected_ckpt, float(cfg["model"]["drop_rate"]))
                input_tensor = get_transforms(image_size=image_size, is_train=False)(image=processed_rgb)["image"].unsqueeze(0).to(device)
                with torch.no_grad():
                    pred_idx = int(torch.argmax(model(input_tensor), dim=1).item())
                pred_class = classes[pred_idx]
                rgb_float = processed_rgb.astype(np.float32) / 255.0

                cols = st.columns(3)
                for col, method_name in zip(cols, ["gradcam", "gradcam++", "scorecam"]):
                    with col:
                        with st.spinner(f"Running {method_name.upper()}..."):
                            hm, ov = generate_cam_heatmap(model, input_tensor, rgb_float, pred_idx, method=method_name)
                            loc, _ = extract_tumor_localization(
                                processed_rgb, hm, pred_class, threshold=cam_threshold
                            )
                        st.markdown(f"**{method_name.upper()}**")
                        st.image(ov, caption="Saliency Map", use_container_width=True)
                        st.image(loc, caption="Localized Box", use_container_width=True)

    with tab_eval:
        st.subheader("Model Evaluation & Dataset Overview")
        out_dir = ROOT_DIR / cfg["training"]["output_dir"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Backbone", "ConvNeXt-Tiny")
        k2.metric("Test Accuracy", "97.14%")
        k3.metric("Test Macro-F1", "0.9731")
        k4.metric("Unique MRI Scans", "3,027")

        c1, c2 = st.columns(2)
        cm_path = out_dir / "convnext_tiny_confusion_matrix.png"
        roc_path = out_dir / "convnext_tiny_roc_curves.png"
        eda_path = out_dir / "eda_class_distribution.png"

        if cm_path.exists():
            c1.image(str(cm_path), caption="Test Set Confusion Matrix (n = 455)", use_container_width=True)
        if roc_path.exists():
            c2.image(str(roc_path), caption="Multi-Class ROC Curves", use_container_width=True)
        if eda_path.exists():
            st.image(str(eda_path), caption="Deduplicated Dataset Split Distribution", width=650)


if __name__ == "__main__":
    main()
