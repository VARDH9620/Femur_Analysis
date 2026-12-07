# Project Specification: Radiology AI Diagnostic Workstation & Proximal Femur Analysis

> **Research Prototype Notice:** This software is designed for research and educational radiographic analysis. Measurements are computed directly from digital pixel data and user-selected or DICOM-derived calibration scales; it does not replace formal radiological evaluation by a licensed radiologist or orthopedic specialist.

---

## 1. Executive Summary

The **Radiology AI Diagnostic Workstation** (`D:\bone`) is a Windows-native, GPU-accelerated computer-aided radiographic analysis system for **AP Pelvic & Proximal Femur X-Rays**. It combines:

1. **Dual-Engine Deep Learning Segmentation** (MONAI 2D U-Net `best_bone_v2.pt` binary cortical anchor + `best_pelvis_v2.pt` 19-class anatomical recognizer) with bilateral-symmetry Test-Time Augmentation (TTA), multi-scale inference, anatomical prior regularization, and Sobel edge snapping.
2. **Side-Specific Proximal Femur Analysis & Orthopedic Morphometry** — automated Patient Right/Left hemilateral ROI isolation, color-coded sub-structure overlay, **Neck-Shaft Angle (NSA / CCD)** calculation, femoral head center/diameter/radius localization, **DEXA-standard neck isthmus ROI box**, and dual **physical (`mm`, `cm`, `cm²`) + pixel (`px`)** calibration.
3. **Autonomous AI Quality Assurance (QA) Supervisor** — 5-point clinical audit covering bilateral femoral completeness, symmetry ratio, trochanteric integrity, field-of-view edge clipping, and cortical bone mass proportion.
4. **Enterprise PACS Web Workstation & Native Launcher** — Streamlit light/dark-adaptive CAD GUI (`bone_web_gui.py`), high-resolution 300+ DPI ReportLab PDF diagnostic report generator (`generate_bone_report.py`), and native Windows `.exe` wrapper (`RadiologyAI.exe`).
5. **Embedded Sub-Pipelines** (`proximal_femur_analysis_master/` & `femur_analysis/`) — classical OpenCV/YOLO/SMP pipeline (`app.py`, `run_demo.py`, `classical/`) and 4-class MONAI morphometry pipeline (`train.py`, `infer.py`, `measure.py`) with Taubin/Pratt/RANSAC circle fitting and DICOM calibration.

---

## 2. Specification Index

Detailed subsystem specifications are organized in `D:\bone\specs\`:

| Document | Scope |
|---|---|
| [01_ARCHITECTURE_AND_PIPELINE.md](specs/01_ARCHITECTURE_AND_PIPELINE.md) | System topology, preprocessing, Dual-Engine Ultra-Precision inference, TTA, anatomical prior regularization, Sobel edge snapping, and subsystem interactions |
| [02_MODELS_AND_TRAINING.md](specs/02_MODELS_AND_TRAINING.md) | 19-class & 2-class MONAI U-Net architectures, checkpoints (`v1` & `v2`), `train_industry.py` pipeline, COCO conversion (`convert_pelvis_coco.py`), datasets (`v1i`–`v5i`), and sub-backbone models |
| [03_ORTHOPEDIC_MORPHOMETRY_AND_CALIBRATION.md](specs/03_ORTHOPEDIC_MORPHOMETRY_AND_CALIBRATION.md) | Laterality conventions, ROI isolation, femoral head/neck/shaft geometry, NSA/CCD grading, DEXA ROI box, physical scale calibration (`mm`/`cm`/`px`), and 5-check AI QA Supervisor |
| [04_UI_REPORTING_AND_DEPLOYMENT.md](specs/04_UI_REPORTING_AND_DEPLOYMENT.md) | Streamlit GUI layout, CSS theme tokens, high-res ReportLab PDF structure, Windows `.exe` launcher (`RadiologyAI.cs`), environment dependencies, and verification tests |

---

## 3. Repository File Map

```text
D:\bone\
├── SPEC.md                               # Master Technical Specification (this file)
├── README.md                             # Project overview & quick start
├── bone_web_gui.py                       # Primary Streamlit PACS Diagnostic Workstation
├── medical_engine.py                     # Core CV/DL inference, morphometry, ROIs & QA engine
├── generate_bone_report.py               # High-res ReportLab PDF clinical report generator
├── train_industry.py                     # Scalable 2D U-Net trainer for COCO/PNG datasets
├── convert_pelvis_coco.py                # COCO polygon -> binary (_gtmask) & 19-class (_gtmask19) converter
├── RadiologyAI.cs                        # C# WinForms native launcher source
├── RadiologyAI.exe                       # Compiled Windows desktop launcher (targets port 8501)
├── launch_gui.bat                        # Windows batch launcher
├── launch_gui.ps1                        # PowerShell launcher
├── test_pdf_report.py                    # End-to-end high-res PDF report verification script
├── .streamlit\
│   └── config.toml                       # Streamlit theme & headless server configuration
├── specs\
│   ├── 01_ARCHITECTURE_AND_PIPELINE.md
│   ├── 02_MODELS_AND_TRAINING.md
│   ├── 03_ORTHOPEDIC_MORPHOMETRY_AND_CALIBRATION.md
│   └── 04_UI_REPORTING_AND_DEPLOYMENT.md
├── proximal_femur_analysis_master\       # Unified classical OpenCV + 4-class MONAI DL subproject
│   ├── app.py                            # Secondary Streamlit dashboard (classical pipeline)
│   ├── run_demo.py                       # End-to-end phantom evaluation runner
│   ├── train.py / infer.py / measure.py  # 4-class MONAI DL CLIs
│   ├── configs\config.yaml               # Unified YAML configuration
│   ├── classical\                        # Modules 1–6 (preprocessing, YOLO/CV, ROI, GLCM/LBP, PDF)
│   ├── analysis\                         # DICOM calibration & Taubin/Pratt/RANSAC circle fitting
│   ├── data\raw\                         # Datasets: pelvis_xray.v1i..v5i.coco & phantoms
│   ├── outputs\checkpoints\              # Trained .pt/.pth weights & JSON training histories
│   └── tests\                            # Unit test suite (pytest)
├── femur_analysis\                       # Standalone 4-class MONAI DL prototype
└── venv\                                 # Isolated Python 3.13 + CUDA 12.4 virtual environment
```

---

## 4. Runtime Stack & Verified Environment

Verified in `D:\bone\venv\Scripts\python.exe`:

| Component | Package / Version | Role |
|---|---|---|
| Deep Learning | `torch 2.6.0+cu124`, `torchvision 0.21.0+cu124` | GPU inference & AMP mixed-precision training |
| Medical Imaging DL | `monai 1.6.1` | 2D `UNet`, `DiceCELoss` |
| Web Frontend | `streamlit 1.67.0` | Interactive CAD Workstation on `localhost:8501` |
| Computer Vision | `opencv-python 5.0.0.93`, `scikit-image 0.26.0` | CLAHE, Sobel edges, `fitLine`, `distanceTransform`, contours |
| Scientific / Stats | `numpy 2.5.4`, `scipy 1.18.1`, `scikit-learn 1.9.1`, `pandas 3.1.1` | Vector math, table serialization, evaluation metrics |
| Medical Metadata | `pydicom 3.0.2` | DICOM `PixelSpacing` / `ImagerPixelSpacing` extraction |
| PDF Generation | `reportlab 5.1.0` | Multi-section high-DPI PDF clinical report compilation |
| Native Launcher | `.NET WinForms` (`RadiologyAI.cs` → `RadiologyAI.exe`) | Port check (`127.0.0.1:8501`), background server boot, browser open |

---

## 5. Key Performance & Output Summary

| Metric / Capability | Specification |
|---|---|
| Binary Bone Model (`best_bone_v2.pt`) | MONAI 2D UNet `(32, 64, 128, 256, 512)`, 100 epochs, **Val Dice = `0.9784`** (`0.978369`) |
| 19-Class Pelvis Model (`best_pelvis_v2.pt`) | MONAI 2D UNet `(32, 64, 128, 256, 512)`, 50 epochs (best at epoch 45), **Val Mean Dice = `0.8564`** (`0.856425`) |
| Dataset Scale (`pelvis_xray.v5i.coco`) | 459 radiographs total (`402` train, `38` valid, `19` test) |
| Radiograph Formats Supported | GUI: `PNG`, `JPG`, `JPEG`, `BMP`; Sub-pipeline (`app.py`): adds DICOM (`.dcm`) |
| Unit Systems Reported | **Dual output everywhere**: physical (`mm`, `cm`, `cm²`) + pixel (`px`) |
| Calibration Presets | `0.175 mm/px` (Digital X-Ray), `0.140 mm/px` (Hi-Res), `0.200 mm/px` (CR), `Anatomical Auto-Scale` ($\varnothing 46\text{ mm}$ head), `Custom` (`0.08`–`0.35 mm/px`) |
| PDF Resolution | Source images up to `1600 px` (triptych up to `2400 px`) at 98% JPEG; ROI crops saved lossless PNG |
