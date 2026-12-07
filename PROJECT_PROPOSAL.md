# Explainable AI-Based Brain Tumor Detection, Multi-Class Classification, and Tumor Localization Using MRI Images

**Project Type:** Engineering Final Year Project  
**Tech Stack:** PyTorch, `timm`, `pytorch-grad-cam`, `segmentation-models-pytorch` (optional Phase 2), OpenCV, Albumentations, Streamlit  

---

## 1. Problem Statement & Motivation

Brain tumors are among the most life-threatening neurological conditions, where early and accurate diagnosis from Magnetic Resonance Imaging (MRI) significantly improves treatment outcomes. While deep learning models achieve high accuracy in classifying MRI scans, standard "black-box" Convolutional Neural Networks (CNNs) and Vision Transformers lack clinical transparency—doctors cannot trust a prediction without knowing **where** the model is looking and **why** it made that decision.

This project addresses three core clinical AI challenges in one unified pipeline:
1. **Detection:** Identifying whether a brain MRI scan contains a tumor or is healthy.
2. **Multi-Class Classification:** Distinguishing between **Glioma**, **Meningioma**, **Pituitary Tumor**, and **No Tumor**.
3. **Explainability & Tumor Localization:** Generating human-interpretable visual explanations (Grad-CAM, Grad-CAM++, Score-CAM) and extracting precise tumor localization overlays (heatmap-derived bounding boxes, plus optional pixel-level U-Net segmentation).

---

## 2. Project Objectives

- **High-Accuracy Multi-Class Classifier:** Benchmark modern PyTorch backbones (`ConvNeXt-Tiny`, `EfficientNet-B2`, `ResNet50`) using transfer learning and class-balanced training.
- **Leakage-Free Data Pipeline:** Implement proper MRI preprocessing (intensity normalization, brain-region cropping, CLAHE enhancement, and duplicate/leakage checks across train/val/test splits).
- **Multi-Method Explainable AI (XAI):** Integrate Grad-CAM, Grad-CAM++, and Score-CAM to visualize class-discriminative regions and quantitatively validate explanation faithfulness.
- **Dual-Level Tumor Localization ("Best-of-Both" Design):**
  - **Weakly-Supervised Localization (No masks required):** Extract bounding boxes and contours directly from thresholded Grad-CAM++ saliency maps.
  - **Supervised Pixel-Level Segmentation (Optional Phase 2):** Train an Attention U-Net / U-Net on mask-annotated MRI datasets (e.g., Figshare / BraTS 2D slices) for exact tumor boundary delineation and Dice/IoU scoring.
- **Interactive Clinical Demo App:** Build a clean **Streamlit** web application for real-time inference, side-by-side XAI & localization visualization, confidence breakdown, and exportable diagnostic summaries.

---

## 3. Recommended Datasets

| Dataset | Purpose | Classes / Annotations | Notes |
| :--- | :--- | :--- | :--- |
| **Kaggle Brain Tumor MRI Dataset** *(Masoud Nickparvar)* | Primary Detection & 4-Class Classification + Weakly-Supervised Localization | ~7,023 images: Glioma, Meningioma, Pituitary, No Tumor | Standard benchmark; check for near-duplicate slices between train/test |
| **Figshare Brain Tumor Dataset** *(Jun Cheng)* | Supervised Segmentation & Localization Validation | 3,064 T1-weighted CE-MRI slices with **tumor masks** & bounding boxes (Glioma, Meningioma, Pituitary) | Ideal for computing exact IoU / Dice / Pointing Game accuracy |
| **BraTS (2D Axial Slices)** *(Optional Extension)* | Advanced Multi-Modal MRI Testing | Flair, T1, T1ce, T2 + segmentation masks | Great for ablation / robustness testing in the final thesis |

---

## 4. System Architecture

```mermaid
flowchart TD
    A["Input Brain MRI Scan"] --> B["Preprocessing: Contour Crop, Resize 224x224, CLAHE, Normalize"]
    B --> C["Backbone Classifier (PyTorch / timm: ConvNeXt-Tiny / EfficientNet-B2 / ResNet50)"]
    C --> D["Multi-Class Prediction: Glioma / Meningioma / Pituitary / No Tumor"]
    C --> E["XAI Engine: Grad-CAM, Grad-CAM++, Score-CAM"]
    E --> F["Weakly-Supervised Localization: Heatmap Thresholding + Bounding Box"]
    B --> G["Optional Segmentation Branch: Attention U-Net / U-Net"]
    G --> H["Pixel-Level Tumor Mask Overlay"]
    D --> I["Streamlit Interactive Clinical UI"]
    F --> I
    H --> I
```

### Why This Architecture Stands Out for a Final Year Project
- **Comparative Rigor:** Instead of training just one CNN, you benchmark 3 architectures (`ResNet50`, `EfficientNet-B2`, `ConvNeXt-Tiny`) on the exact same split and report Accuracy, Macro-F1, and Inference Latency.
- **Quantitative XAI (Not Just Pretty Pictures):** Many student projects stop at showing a Grad-CAM image. By adding **Localization Bounding Boxes** and **Insertion/Deletion Faithfulness** (plus **Pointing Game / IoU** if evaluated on Figshare masks), you prove mathematically that your XAI highlights the actual tumor.
- **Safety / Sanity Check:** If the model predicts **No Tumor**, the UI suppresses misleading tumor bounding boxes and reports a clean healthy-scan confidence profile.

---

## 5. Evaluation Metrics

- **Classification:**
  - Overall Accuracy & Balanced Accuracy
  - Per-class Precision, Recall, F1-Score, and **Macro-F1**
  - Confusion Matrix & Multi-class ROC-AUC
- **Localization & Segmentation:**
  - **Pointing Game Accuracy** (does the peak XAI activation fall inside the ground-truth tumor?)
  - **Intersection over Union (IoU)** & **Dice Similarity Coefficient (DSC)**
- **XAI Faithfulness:**
  - **Deletion AUC** (confidence drops sharply when top-highlighted pixels are masked)
  - **Insertion AUC** (confidence rises rapidly when top-highlighted pixels are revealed)

---

## 6. Proposed Repository Structure

```text
AI-BTD/
├── PROJECT_PROPOSAL.md          # This proposal & roadmap
├── requirements.txt             # Python dependencies
├── configs/
│   └── config.yaml              # Paths, hyperparameters, model & XAI settings
├── data/
│   ├── raw/                     # Downloaded datasets (gitignored)
│   └── processed/               # Cleaned, deduplicated, split manifests
├── src/
│   ├── data/
│   │   ├── preprocessing.py     # Brain contour cropping, CLAHE, transforms
│   │   └── dataset.py           # PyTorch Dataset & DataLoader builders
│   ├── models/
│   │   ├── classifier.py        # timm backbone wrapper (ConvNeXt, EfficientNet, ResNet)
│   │   └── segmenter.py         # Optional U-Net / Attention U-Net module
│   ├── xai/
│   │   ├── cam_explainer.py     # Grad-CAM, Grad-CAM++, Score-CAM unified interface
│   │   ├── localizer.py         # Heatmap thresholding & bounding-box extraction
│   │   └── faithfulness.py      # Insertion/Deletion AUC & Pointing Game metrics
│   ├── train.py                 # Training & validation loop with early stopping & checkpoints
│   └── evaluate.py              # Test metrics, confusion matrix, ROC curves
├── app/
│   └── streamlit_app.py         # Interactive web app for MRI upload, XAI & localization
└── notebooks/
    └── eda_and_experiments.ipynb # Exploratory data analysis & result visualizations
```

---

## 7. Phased Implementation Roadmap

### Phase 1: Environment & Data Pipeline
- Set up Python virtual environment (`torch`, `timm`, `grad-cam`, `albumentations`, `opencv-python`, `streamlit`, `scikit-learn`).
- Download the 4-class MRI dataset, run Exploratory Data Analysis (class distribution, image sizes, duplicate/leakage check), and build the preprocessing pipeline.

### Phase 2: Baseline & Backbone Benchmarking
- Implement `train.py` with mixed-precision (`AMP`), cosine annealing LR, label smoothing / weighted loss, and checkpointing.
- Train and compare `ResNet50`, `EfficientNet-B2`, and `ConvNeXt-Tiny`.
- Generate confusion matrices, ROC curves, and per-class F1 tables for the project report.

### Phase 3: Explainability & Tumor Localization Engine
- Implement Grad-CAM, Grad-CAM++, and Score-CAM on the best-performing backbone.
- Build the weakly-supervised bounding-box localizer from thresholded CAM heatmaps.
- *(Optional Enhancement)* Train an Attention U-Net on Figshare/BraTS slices for pixel-level tumor masks and evaluate IoU/Dice.
- Run XAI faithfulness checks (Deletion/Insertion AUC).

### Phase 4: Streamlit Interactive Web Application
- Build `app/streamlit_app.py` with:
  - MRI image upload + sample test scans
  - Model & XAI method selector (`Grad-CAM`, `Grad-CAM++`, `Score-CAM`)
  - Side-by-side view: Original MRI | XAI Heatmap | Localized Bounding Box (+ Mask)
  - Class probability bar chart & downloadable summary report

### Phase 5: Final Documentation & Viva Preparation
- Compile ablation study results (e.g., with vs. without CLAHE/brain-cropping, backbone comparison).
- Prepare architecture diagrams, sample failure-case analysis, and final thesis/presentation slides.
