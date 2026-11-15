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
D:\bone\
├── bone_web_gui.py                 # Primary PACS Streamlit Web CAD Workstation
├── medical_engine.py               # Medical Computer Vision Engine (TTA, Edge-Snapping, ROIs, QA)
├── generate_bone_report.py         # Official Clinical Diagnostic PDF Generator (ReportLab)
├── train_industry.py               # Production Deep Learning Training Pipeline for N X-Rays
├── convert_pelvis_coco.py          # COCO Polygon to 19-Class & Binary Mask Converter
├── launch_gui.bat                  # 1-Click Windows Batch Launcher
├── launch_gui.ps1                  # 1-Click PowerShell Workstation Launcher
├── README.md                       # Master Documentation
├── .gitignore                      # Git Ignore Configuration
│
├── proximal_femur_analysis_master\ # Core Workspace & Trained Weights
│   ├── data\raw\                   # Pelvis X-Ray Datasets (v1 & v5 COCO splits)
│   ├── outputs\checkpoints\        # Model Weights:
│   │   ├── best_bone_v2.pt         # High-precision binary bone segmenter (Val Dice: 0.9784)
│   │   └── best_pelvis_v2.pt       # 19-class anatomical recognizer (Val Mean Dice: 0.8564)
│   └── ...
│
└── venv\                           # Isolated Python 3.13 Virtual Environment
```

---

## 🚀 Quick Start Guide

### 1. Launch the Live Workstation
Run the 1-click launcher in PowerShell:
```powershell
.\launch_gui.ps1
```
Or launch directly with Python:
```powershell
.\venv\Scripts\Activate.ps1
streamlit run bone_web_gui.py --server.port 8501
```
Open **`http://localhost:8501`** in your browser.

---

### 2. Run Training on $N$ New X-Rays
To train or fine-tune models on custom radiograph datasets:

```powershell
.\venv\Scripts\Activate.ps1

# 1. Train 18-Class Multi-Anatomical Recognizer
python train_industry.py `
    --data-root "D:\path\to\your\coco_or_png_dataset" `
    --mask-type multi `
    --epochs 60 `
    --batch-size 4 `
    --lr 0.0003

# 2. Train High-Precision Binary Bone Segmenter
python train_industry.py `
    --data-root "D:\path\to\your\coco_or_png_dataset" `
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

---

## 🔒 Version Control & Rollback
The repository uses Git tags for stable milestones:
- `v2.0-stable`: Release milestone before the add-on features.
- To rollback at any time:
  ```powershell
  git checkout v2.0-stable
  ```
