# Proximal Femur & Hip Joint Analysis Workspace

This workspace contains the complete suite of tools for side-specific proximal femur localisation, segmentation, ROI extraction, structural/texture morphometry, and deep learning analysis from AP pelvis/hip radiographs.

---

## Workspace Directory Structure

```text
D:\bone\
├── venv\                            # Unified virtual environment (Python 3.13)
│                                    # (PyTorch, MONAI, OpenCV, Streamlit, ReportLab, etc.)
│
├── proximal_femur_analysis_master\  # MASTER UNIFIED PROJECT
│   ├── classical\                   # Classical OpenCV pipeline (Modules 1-6)
│   │   ├── preprocessing.py         # Module 1: CLAHE, denoising, bilateral filtering
│   │   ├── quality_assessment.py    # Module 1b: Laplacian blur, contrast, exposure flags
│   │   ├── localization.py          # Module 2: Left & Right femur localisation
│   │   ├── segmentation.py          # Module 3: Otsu/U-Net binary contour segmentation
│   │   ├── roi_extraction.py        # Module 4: Head, neck, trochanter, shaft, trabecular ROIs
│   │   ├── structural_analysis.py   # Module 5: Cortical thickness, GLCM, LBP, porosity proxy
│   │   ├── report_generation.py     # Module 6: Multi-page clinical PDF report generation
│   │   └── pipeline.py              # End-to-end classical pipeline runner
│   ├── analysis\                    # Geometric calibration (DICOM pixel spacing) & circle fit
│   ├── models\                      # MONAI U-Net segmenter & morphological postprocessing
│   ├── training\                    # Synthetic phantom generator, evaluation, UNet/YOLO training
│   ├── configs\config.yaml          # Unified YAML configuration
│   ├── data\raw\                    # 12 synthetic phantom AP radiographs + GT masks + JSONs
│   ├── outputs\                     # Output directory for detections, ROIs, figures, reports,
│   │   └── checkpoints\best_model.pt # Trained MONAI deep learning weights (19.6 MB)
│   ├── tests\                       # Master test suite (58 unit tests covering all modules)
│   ├── run_demo.py                  # End-to-end evaluation & demonstration runner
│   ├── app.py                       # Streamlit interactive web dashboard
│   ├── check_libraries.py           # Dependency verification script
│   ├── infer.py                     # Deep-learning batch inference CLI
│   ├── measure.py                   # Femoral head circle-fitting morphometry CLI
│   └── train.py                     # Deep-learning MONAI training CLI
│
└── femur_analysis\                  # DEDICATED MONAI DEEP LEARNING PROTOTYPE
    ├── analysis\                    # Calibration and circle fitting geometry
    ├── configs\config.yaml          # Deep learning configuration
    ├── data\raw\                    # AP pelvis radiographs & multiclass masks
    ├── demo_outputs\                # Reference predictions, overlays, and checkpoints
    │   └── checkpoints\best_model.pt # Pretrained MONAI model weights
    ├── models\                      # 4-class MONAI U-Net architecture & loss functions
    ├── tests\                       # DL unit test suite (39 tests)
    ├── infer.py                     # DL batch inference CLI
    ├── measure.py                   # Articular circle fitting CLI
    └── train.py                     # Model training CLI
```

---

## Quick Start Guide

### 1. Activate Environment
In PowerShell:
```powershell
.\venv\Scripts\Activate.ps1
```

### 2. Verify Installed Libraries
```powershell
python proximal_femur_analysis_master\check_libraries.py
```
*Expected: "All core libraries imported successfully!"*

### 3. Run Unit Tests (97 tests passing)
```powershell
# Master project tests (58 tests)
pytest proximal_femur_analysis_master\tests

# DL prototype tests (39 tests)
pytest femur_analysis\tests
```

### 4. Run the End-to-End Master Demonstration
Runs Modules 1–6 (preprocessing, localisation, segmentation, ROI extraction, texture analysis, CLAHE ablation, and evaluation):
```powershell
cd proximal_femur_analysis_master
python run_demo.py --quick     # Quick smoke test (4 phantoms)
python run_demo.py             # Full evaluation (12 phantoms)
```
Outputs are written to `proximal_femur_analysis_master\outputs\`.

### 5. Launch the Interactive Streamlit Dashboard
```powershell
cd proximal_femur_analysis_master
streamlit run app.py
```

### 6. Run Deep Learning Inference with Pretrained Weights
```powershell
cd proximal_femur_analysis_master
python infer.py --checkpoint outputs/checkpoints/best_model.pt --max-images 2
```

### 7. Run Femoral Head Morphometry Measurement
```powershell
cd proximal_femur_analysis_master
python measure.py --input data/raw/phantom_000.png --checkpoint outputs/checkpoints/best_model.pt
```
