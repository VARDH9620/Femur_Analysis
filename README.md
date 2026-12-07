# Radiology AI CAD Workstation: Pelvic & Proximal Femur Radiograph Analysis

An industry-grade, medical computer vision system for automated AP pelvis radiograph analysis, high-precision bone segmentation, 18-class anatomical landmark recognition, side-specific proximal femur ROI extraction, automated AI quality assurance, and clinical PDF report generation.

---

## 🩻 Key Capabilities

1. **Multi-Class Anatomical Segmentation (18 Structures)**:
   - Deep 2D U-Net (MONAI) trained on high-resolution clinical pelvic radiographs.
   - Accurately segments bilateral femurs, femoral heads, greater & lesser trochanters, ilium, ischium, pubis, and sacrum-coccyx with edge-guided boundary snapping.
2. **Anatomical Prior Regularization**:
   - Eliminates bowel gas radiolucency artifacts (rectal and sigmoid air pockets) in the sacrum.
   - Strictly preserves the internal pelvic inlet aperture and bilateral obturator foramina.
3. **Side-Specific Proximal Femur Regions of Interest (ROIs)**:
   - Automated hemilateral bounding-box isolation and largest-connected-component localization for Left and Right proximal femurs.
   - Side-by-side high-resolution zoom crops with overlaid anatomical contours, dimensions, and 1-click PNG export.
4. **Autonomous AI QA Supervisor**:
   - Audits each radiograph against 5 clinical criteria: Bilateral Femoral Completeness, Morphometric Symmetry Index ($0.75 - 1.30$), Trochanteric Complex Integrity, Field-of-View Border Clipping, and Bone Mass Proportion.
   - Generates automated clinical verification badges and anomaly checklists.
5. **Interactive PACS Diagnostic Workstation**:
   - Modern dark-mode Streamlit GUI with:
     - 18-Class Color-Coded Anatomical Landmark Map
     - PACS Diagnostic Triptych (`[Raw Radiograph | Pure Bone Mask | Edge-Snapped Overlay]`)
     - Interactive Split Curtain Reveal Slider
     - Quantitative Structure Inventory & Bilateral Symmetry Index Tables
     - Held-Out Test Set Generalization Benchmarking (Dice DSC & IoU)
6. **1-Click Clinical PDF Diagnostic Report**:
   - Generates an official, publication-ready multi-page medical PDF document with embedded high-resolution visual triptychs, multi-class maps, bilateral symmetry tables, ROI crops, and the AI QA audit checklist.
7. **Production Training Suite for $N$ X-Rays**:
   - Fully scalable PyTorch / MONAI training pipeline (`train_industry.py`) supporting any arbitrary number ($N$) of radiographs in COCO polygon or paired PNG mask formats, with automatic mixed precision (AMP) and test-time augmentation (TTA).

---

## 📁 Repository Structure

```text
bone/
├── bone_web_gui.py                 # Streamlit Research Dashboard (entry point)
├── medical_engine.py               # Core MONAI 2D U-Net inference, edge snapping & AI QA
├── generate_bone_report.py         # High-resolution ReportLab PDF report generator
├── evaluate.py                     # Reproducible held-out test split evaluator
├── run_local.py                    # Cross-platform Python launcher
├── launch_gui.bat                  # Windows 1-click launcher
├── Dockerfile / .dockerignore      # Containerized CPU deployment (port 8501)
├── runtime.txt / requirements.txt  # Python 3.13 + pinned dependencies
├── README.md
│
├── src/                            # Core pipeline package
│   ├── config.py                   # Relative pathlib paths & runtime settings
│   ├── classes.py                  # Single source of truth for 19-class taxonomy & colors
│   ├── preprocessing.py            # Objective 1: Standardization, markers, implant flag, CLAHE
│   ├── localisation.py             # Objective 2: Side-specific L/R localisation & centroid error
│   ├── segmentation.py             # Objective 3: Dual-engine U-Net + softmax confidence
│   ├── roi.py                      # Objective 3: Head/Neck/Trochanter ROIs & basic measurements
│   ├── baseline.py                 # Classical Otsu/adaptive threshold baseline
│   ├── quality.py                  # Image quality gate (sharpness, contrast, exposure)
│   ├── calibration.py              # Spatial calibration & Taubin circle-fit helpers
│   ├── metrics.py                  # Pure Dice, IoU, precision, recall, HD95 & per-class metrics
│   ├── pipeline_runner.py          # End-to-end case orchestrator, CSV & batch runner
│   └── owner_features.py           # Password-gated owner diagnostics (NSA/CCD & DEXA box)
│
├── scripts/                        # Training, COCO mask conversion & PDF test utilities
│   ├── train_industry.py
│   ├── convert_pelvis_coco.py
│   └── test_pdf_report.py
│
├── docs/                           # Architecture specs, deployment & cleanup docs
│   ├── DEPLOY.md
│   ├── SPEC.md
│   ├── cleanup_plan.md
│   ├── cleanup_report.md
│   └── specs/
│
├── .streamlit/                     # Light theme, headless server, 25 MB upload limit
├── models/                         # Web-deployable v2 checkpoints (best_bone_v2.pt, best_pelvis_v2.pt)
├── sample_images/                  # 4 anonymised demo radiographs for web mode
├── outputs/evaluation/             # Held-out test evaluation summary, CSVs & charts
├── tests/                          # pytest unit & integration test suite (31 tests)
├── proximal_femur_analysis_master/ # Local-only protected v5i dataset & trained checkpoints
├── femur_analysis/                 # Local-only protected best_model.pt
└── _archive/                       # Non-destructive archive (git-ignored)
```

---

## 🚀 Quick Start Guide

### 1. Launch the Live Workstation
Run locally on Windows (`launch_gui.bat`) or cross-platform with Python:
```powershell
python run_local.py
```
Or directly with Streamlit:
```powershell
streamlit run bone_web_gui.py --server.port 8501
```
Open **`http://localhost:8501`** in your browser. See [docs/DEPLOY.md](docs/DEPLOY.md) for Streamlit Community Cloud and Docker deployment.

---

### 2. Run Training on $N$ New X-Rays
To train or fine-tune models on custom radiograph datasets:

```powershell
.\venv\Scripts\Activate.ps1

# 1. Train 18-Class Multi-Anatomical Recognizer
python scripts/train_industry.py `
    --data-root "proximal_femur_analysis_master/data/raw/pelvis_xray.v5i.coco" `
    --mask-type multi `
    --epochs 60 `
    --batch-size 4 `
    --lr 0.0003

# 2. Train High-Precision Binary Bone Segmenter
python scripts/train_industry.py `
    --data-root "proximal_femur_analysis_master/data/raw/pelvis_xray.v5i.coco" `
    --mask-type binary `
    --epochs 80 `
    --batch-size 4 `
    --lr 0.0003
```

Checkpoints automatically save to `proximal_femur_analysis_master\outputs\checkpoints\` and are loaded directly by the workstation.

---

### 3. Generate Clinical PDF Reports Programmatically
```python
from generate_bone_report import generate_pdf_report
from medical_engine import extract_proximal_femur_rois, evaluate_ai_qa_supervisor

# Automatically exports patient study, visual triptychs, symmetry indices, and ROI crops
generate_pdf_report(
    output_pdf_path="Radiology_Report_Case01.pdf",
    image_id="Case01",
    orig_bgr=raw_xray,
    color_map_bgr=multiclass_overlay,
    triptych_bgr=triptych_panel,
    class_stats=stats,
    total_bone_pct=15.2,
    qa_results=qa_dict,
    femur_rois=femur_rois_dict
)
```

### 4. Run Quantitative Evaluation (Objectives 1–3)
```powershell
.\venv\Scripts\Activate.ps1
python evaluate.py
```
Outputs `results.csv`, `segmentation_comparison.png`, `preprocessing_comparison.png`, and `evaluation_summary.json` to `outputs/evaluation/`.

### 5. Run Unit Tests
```powershell
pytest tests/ -v
```

---

## 📋 Mini-Project Objective Mapping

| Objective | Requirement | Module / Function |
|---|---|---|
| **Objective 1** | Radiograph standardization, MONOCHROME1 inversion, 0.5–99.5% norm, border crop, marker `cv2.inpaint`, implant flag, CLAHE, quality gate | [src/preprocessing.py](src/preprocessing.py): `preprocess_pipeline`, `convert_to_grayscale`, `normalize_intensity`, `crop_uniform_borders`, `mask_border_markers`, `detect_metal_implant`, `apply_controlled_clahe`, `render_preprocessing_comparison`; [src/quality.py](src/quality.py): `evaluate_quality_gate` |
| **Objective 2** | Left/Right proximal-femur localisation (classes 3/4, 5/6, 11/12 + AP coordinate convention), intensity cross-check, L/R marker verification, unilateral handling, centroid error | [src/localisation.py](src/localisation.py): `localise_proximal_femora`, `localise_independent`, `derive_gt_centroids_from_mask19`, `compute_centroid_error` |
| **Objective 3 (Seg)** | Dual-engine MONAI 2D U-Net + softmax confidence (`mean_prob`, `<0.6` fraction), classical Otsu/adaptive baseline, pure metrics | [src/segmentation.py](src/segmentation.py): `segment_pelvis_with_confidence`, `compute_side_segmentation_confidence`, `repair_proximal_femur_mask`, `extract_femur_side_masks`; [src/baseline.py](src/baseline.py): `baseline_bone_mask`, `baseline_femur_masks`; [src/metrics.py](src/metrics.py): `dice_iou`, `per_class_metrics`, `binary_classification_and_hd95`; [medical_engine.py](medical_engine.py): `predict_ultra_precision_pelvis`, `predict_bone_mask_industry` |
| **Objective 3 (ROI & Metrics)** | Head (distance-transform max + circle), Neck (caliper sweep), Trochanteric & Combined ROIs in original frame, lossless PNGs, edge cases, basic measurements (`px`/`mm`/`cm²`) & perimeter (`cv2.arcLength`), symmetry (`0.85–1.15`) | [src/roi.py](src/roi.py): `extract_side_rois_and_measurements`; [medical_engine.py](medical_engine.py): `compute_femur_orthopedic_morphometry` |
| **Objective 4** | 10-section research Streamlit dashboard, alpha slider, Head/Neck/Troch ROI tabs, confidence bars, quality/implant banners, AI QA + reviewer decision, batch folder mode, CSV & extended PDF export, password-gated owner NSA/CCD & DEXA features | [bone_web_gui.py](bone_web_gui.py), [src/pipeline_runner.py](src/pipeline_runner.py), [src/owner_features.py](src/owner_features.py), [generate_bone_report.py](generate_bone_report.py) |
| **Evaluation** | Held-out test Dice/IoU (U-Net vs baseline), HD95, Wilcoxon test, bootstrap CIs, centroid error (`px` & `mm`), stage timings | [evaluate.py](evaluate.py): `run_evaluation` |

---

## ⚠️ Assumptions & Limitations
- **Research Visualization Only**: This tool does **not** estimate BMD, T-scores, or diagnose osteoporosis. All outputs carry research-only disclaimers.
- **Pixel Calibration**: Physical measurements (`mm`, `cm²`) depend on either DICOM `PixelSpacing`, a selected detector preset (`0.175 mm/px` default), or the anatomical femoral-head auto-scale ($\varnothing 46\text{ mm}$ reference). Without verified DICOM spacing or a physical calibration phantom, `mm` values are approximate.
- **YOLOv8 Cross-Check**: No trained YOLOv8 weights (`best_detection.pt`) are included and `ultralytics` is optional; Objective 2 automatically uses the classical intensity/connected-component fallback unless YOLO weights and `ultralytics` are provided.
- **MONOCHROME1 Detection**: Automatic `MONOCHROME1` inversion relies on DICOM `PhotometricInterpretation` metadata or an explicit `photometric_interpretation="MONOCHROME1"` flag; standard PNG/JPG uploads are assumed to be `MONOCHROME2` (bright bone).
- **2D Projection Geometry**: Femoral head diameter, neck width, area, and perimeter are 2D radiographic projections subject to patient rotation, flexion, and pelvic tilt.

---

## 🔒 Version Control & Rollback
The repository uses Git tags for stable milestones:
- `v2.0-stable`: Release milestone before the add-on features.
- To rollback at any time:
  ```powershell
  git checkout v2.0-stable
  ```
