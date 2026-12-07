# Repository Cleanup Plan (`e:\bone`)

## 1. Objective
Clean up `e:\bone` into a lean, modular, web-deployable repository for **Automated Side-Specific Proximal-Femur Localisation, Segmentation, and ROI Extraction from AP Hip Radiographs**, while preserving all MONAI v2 checkpoints, all local trained weights, and `pelvis_xray.v5i.coco` safely.

## 2. Phase 1 Inventory Highlights (Pre-Cleanup)
- **Root (`e:\bone\`)**: 21 files (`7.97 MB`, dominated by `test_highres_diagnostic_report.pdf` at `8.12 MB`).
- **`femur_analysis/`**: 87 files (`31.12 MB`, duplicated classical/4-class prototype + `best_model.pt`).
- **`proximal_femur_analysis_master/`**: 3,241 files (`402.50 MB`):
  - `data/raw/pelvis_xray.v5i.coco/`: 1,382 files (`157.88 MB`) — active dataset (**KEEP locally**).
  - `data/raw/pelvis_xray.v1i..v4i.coco/`: 1,356 files (`49.49 MB`) — superseded splits (**ARCHIVE**).
  - `outputs/checkpoints/`: 5 files (`93.29 MB`) — **KEEP all trained weights untouched**.
  - `outputs/` non-checkpoint runs: 446 files (`101.55 MB`) — **ARCHIVE** (except `*_history.json`).
  - Legacy code (`app.py`, `run_demo.py`, `classical/`, `analysis/`, `training/`, `models/`, etc.): **ARCHIVE** after extracting `baseline.py`, `quality.py`, `calibration.py`.
- **`venv/`**: 26,207 files (`5,386.93 MB`, git-ignored local environment).

## 3. Phase 2 Classification Decisions
- **KEEP (Deployable Core + Mini-Project Modules)**:
  - `bone_web_gui.py`, `medical_engine.py`, `generate_bone_report.py`, `pipeline_runner.py`
  - `preprocessing.py`, `localisation.py`, `segmentation.py`, `roi.py`, `evaluate.py`
  - `config.py`, `classes.py`, `owner_features.py`, `baseline.py`, `quality.py`, `calibration.py`
  - `train_industry.py`, `convert_pelvis_coco.py`, `test_pdf_report.py`, `run_local.py`, `launch_gui.bat`
  - `.streamlit/config.toml`, `models/best_bone_v2.pt`, `models/best_pelvis_v2.pt`, `sample_images/`, `tests/`, `requirements.txt`, `runtime.txt`, `Dockerfile`, `.dockerignore`, `README.md`, `DEPLOY.md`, `SPEC.md`, `specs/`
- **KEEP (Local Trained Data & Dataset — Git-Ignored for Web Deploy)**:
  - `proximal_femur_analysis_master/outputs/checkpoints/*` (`best_bone_v2.pt`, `best_pelvis_v2.pt`, `best_bone_model.pt`, `best_pelvis_model.pt`, `best_model.pt`) and `*_history.json`
  - `femur_analysis/demo_outputs/checkpoints/best_model.pt`
  - `proximal_femur_analysis_master/data/raw/pelvis_xray.v5i.coco/`
- **ARCHIVE (`_archive/<original relative path>`)**:
  - `RadiologyAI.cs`, `RadiologyAI.exe`, `launch_gui.ps1`, `test_highres_diagnostic_report.pdf`
  - `pelvis_xray.v1i..v4i.coco/`
  - `femur_analysis/` (excluding `demo_outputs/checkpoints/best_model.pt`)
  - `proximal_femur_analysis_master/` non-weight/non-v5i code, YOLO trainer/localiser, GLCM/LBP texture modules, and old output artefacts.
