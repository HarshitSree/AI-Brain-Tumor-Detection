# NeuroXAI: Explainable AI-Based Brain Tumor Detection, Multi-Class Classification & Localization

An end-to-end **PyTorch** and **Explainable AI (XAI)** system for Brain MRI analysis—covering **tumor detection**, **4-class classification** (*Glioma, Meningioma, Pituitary, No Tumor*), **visual explainability** (*Grad-CAM, Grad-CAM++, Score-CAM*), **weakly-supervised tumor localization**, and an interactive **Streamlit** web application.

> **Disclaimer:** This project is developed for academic and research purposes (Engineering Final Year Project) and is **not** intended for clinical diagnosis.

---

## Key Features

- **Leakage-Free MRI Preprocessing & Splitting:**
  - Brain contour cropping (`crop_brain_contour`) to remove empty black margins.
  - LAB-space CLAHE contrast normalization (`apply_clahe`) for scanner-invariant contrast.
  - MD5 exact-duplicate removal before stratified `train / val / test` splitting (`src/data/prepare_splits.py`).
- **Multi-Backbone PyTorch Classifier (`timm`):**
  - Supports `convnext_tiny` (default), `efficientnet_b2`, and `resnet50` with class-weighted label-smoothed cross-entropy, `AdamW`, cosine annealing, and early stopping on Validation Macro-F1.
- **Multi-Method Explainable AI & Tumor Localization:**
  - Unified `Grad-CAM`, `Grad-CAM++`, and `Score-CAM` support (`src/xai/cam_explainer.py`), targeting ConvNeXt's `conv_dw` spatial layer for crisp, non-collapsed saliency maps.
  - Weakly-supervised bounding-box & contour localization (`src/xai/localizer.py`) with automatic false-positive suppression on `notumor` predictions.
  - Quantitative XAI faithfulness via **Deletion AUC** & **Insertion AUC** (`src/xai/faithfulness.py`).
  - Optional **Attention U-Net** segmentation module with Dice & IoU metrics (`src/models/segmenter.py`).
- **Interactive Streamlit Web App (`app/streamlit_app.py`):**
  - Upload custom MRI scans or test 1-click sample scans.
  - Side-by-side comparison of *Preprocessed MRI*, *XAI Attention Heatmap*, and *Localized Tumor Overlay*.
  - Dedicated **Compare XAI Methods** tab and **Model & Dataset Metrics** tab.

---

## System Architecture

```mermaid
flowchart TD
    A["Input Brain MRI Scan"] --> B["Preprocessing: Brain Contour Crop + CLAHE + Resize 224x224"]
    B --> C["PyTorch / timm Classifier (ConvNeXt-Tiny / EfficientNet-B2 / ResNet50)"]
    C --> D["4-Class Prediction: Glioma / Meningioma / Pituitary / No Tumor"]
    C --> E["XAI Engine: Grad-CAM, Grad-CAM++, Score-CAM"]
    E --> F["Weakly-Supervised Localization: Thresholding + Bounding Box"]
    D --> G["Streamlit Interactive Web UI"]
    F --> G
```

---

## Observed Results (`ConvNeXt-Tiny`)

Evaluated on **455 unseen test images** from the deduplicated 4-class Brain Tumor MRI dataset (**3,027 unique scans** after removing **237 exact duplicates**):

| Metric | Score |
| :--- | :---: |
| **Test Accuracy** | **97.14%** |
| **Test Macro-F1** | **97.31%** |

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `glioma` | 0.9846 | 0.9412 | 0.9624 | 136 |
| `meningioma` | 0.9388 | 0.9928 | 0.9650 | 139 |
| `notumor` | 1.0000 | 0.9623 | 0.9808 | 53 |
| `pituitary` | 0.9843 | 0.9843 | 0.9843 | 127 |

### Evaluation Plots

| Confusion Matrix | Multi-Class ROC Curves |
| :---: | :---: |
| ![Confusion Matrix](docs/images/convnext_tiny_confusion_matrix.png) | ![ROC Curves](docs/images/convnext_tiny_roc_curves.png) |

---

## Project Structure

```text
AI-BTD/
├── .github/workflows/ci.yml     # GitHub Actions CI (syntax + unit tests)
├── .streamlit/config.toml       # Streamlit config
├── app/
│   └── streamlit_app.py         # Interactive Streamlit web application
├── configs/
│   └── config.yaml              # Paths, preprocessing, training & XAI config
├── docs/images/                 # Saved evaluation & EDA plots for README
├── src/
│   ├── data/
│   │   ├── preprocessing.py     # Brain contour cropping, CLAHE, Albumentations
│   │   ├── prepare_splits.py    # MD5 deduplication & stratified splits
│   │   └── dataset.py           # PyTorch Dataset & DataLoader builders
│   ├── models/
│   │   ├── classifier.py        # timm classifier & CAM target-layer resolver
│   │   └── segmenter.py         # Optional Attention U-Net & Dice/IoU metrics
│   ├── xai/
│   │   ├── cam_explainer.py     # Grad-CAM, Grad-CAM++, Score-CAM wrapper
│   │   ├── localizer.py         # Heatmap thresholding & bounding-box overlay
│   │   └── faithfulness.py      # Deletion & Insertion AUC
│   ├── eda.py                   # Dataset summary & class distribution plot
│   ├── train.py                 # Training loop with early stopping
│   └── evaluate.py              # Test-set metrics, confusion matrix & ROC
├── tests/
│   └── test_pipeline.py         # Unit & smoke tests
├── LICENSE
├── PROJECT_PROPOSAL.md          # Detailed proposal & architecture roadmap
└── requirements.txt
```

---

## Quickstart

### 1. Clone & Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Prepare Dataset

Place a 4-class Brain Tumor MRI dataset (such as the [Brain Tumor Classification MRI dataset](https://github.com/SartajBhuvaji/Brain-Tumor-Classification-DataSet) or [Kaggle Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)) under `data/raw/`, then run:

```bash
python -m src.data.prepare_splits --config configs/config.yaml
python -m src.eda --config configs/config.yaml
```

### 3. Train & Evaluate

```bash
python -m src.train --config configs/config.yaml
python -m src.evaluate --config configs/config.yaml --checkpoint checkpoints/convnext_tiny_best.pt
```

To benchmark another backbone (`efficientnet_b2` or `resnet50`):

```bash
python -m src.train --config configs/config.yaml --backbone efficientnet_b2
```

### 4. Launch the Web App

```bash
streamlit run app/streamlit_app.py
```

### 5. Run Tests

```bash
python -m unittest discover -s tests -v
```
