# Repository Cleanup Report (`e:\bone`)

## 1. Summary of Changes
1. **Safety Snapshot & Branch**: Created Git branch `cleanup` and committed a full pre-cleanup snapshot (`85088a3`) before moving or refactoring any file.
2. **Non-Destructive Archival (`_archive/`)**: Moved `1,972` legacy/generated files (`171.76 MB`) to `e:\bone\_archive\<original relative path>` (recorded in `_archive/archive_manifest.json`).
3. **Preserved Protected Assets**:
   - `best_bone_v2.pt`, `best_pelvis_v2.pt`, `bone_v2_history.json`, `pelvis_v2_history.json`, and `pelvis_xray.v5i.coco/` remain untouched in place.
   - All legacy trained weights (`best_bone_model.pt`, `best_pelvis_model.pt`, `best_model.pt`, `femur_analysis/demo_outputs/checkpoints/best_model.pt`) remain untouched as local trained data.
   - Copied `best_bone_v2.pt` (`26.01 MB`) and `best_pelvis_v2.pt` (`26.07 MB`) into `models/` for web deployment.
4. **Code Refactoring (Phase 3)**:
   - Created `config.py` (`BASE_DIR = Path(__file__).resolve().parent`) and removed all hard-coded `D:\bone` / `E:\bone` paths from Python modules and `launch_gui.bat`.
   - Created `classes.py` as the single source of truth for `CLASS_NAMES`, `COLOR_PALETTE`, `BILATERAL_SWAP_MAP`, and femur class groups; imported by `medical_engine.py`, `generate_bone_report.py`, `train_industry.py`, `convert_pelvis_coco.py`, `localisation.py`, `segmentation.py`, `roi.py`, `pipeline_runner.py`, and `evaluate.py`.
   - Extracted `baseline.py`, `quality.py`, and `calibration.py` from archived `proximal_femur_analysis_master/classical/` and `analysis/` modules with source header comments.
   - Removed unused YOLO detection code from `localisation.py` and cleaned unused imports across all kept files.
   - Trimmed `requirements.txt` to `12` pinned packages using `opencv-python-headless`.
5. **Owner-Only Features (`owner_features.py`)**:
   - NSA/CCD angle, DEXA neck box, and neck isthmus morphometry overlay are hidden by default and gated behind the neutral `"Session"` sidebar expander.
   - Password verified via `hmac.compare_digest` against `st.secrets["OWNER_PASSWORD"]` or `os.environ["OWNER_PASSWORD"]`, with a **30-second lockout after 5 failed attempts**.
   - **Leak Prevention**: When locked, NSA/CCD and DEXA fields are omitted from the UI, the ReportLab PDF (`include_advanced_nsa=False`), and the CSV export (`include_owner_features=False`).
   - **Security Note**: UI/export password gating is access control for the running web UI only; anyone with read access to the source code can inspect `owner_features.py`. For public GitHub repositories, uncomment `owner_features.py` in `.gitignore` so the module stays private (`bone_web_gui.py` imports it inside `try/except ImportError` and runs normally without it).
6. **Web Deployability (Phase 4)**:
   - Added CPU-friendly defaults on CPU hosts (single-scale inference + optional flip TTA toggle, max `2048 px` upload downscaling, spinner + stage timings).
   - Enforced in-memory-only processing (`BytesIO` / `tempfile.TemporaryDirectory`), EXIF/metadata stripping via `cv2.imdecode`, `25 MB` upload limit in `.streamlit/config.toml`, research-only disclaimer, and `sample_images/` (`4` anonymised demo radiographs).
   - Added `Dockerfile`, `.dockerignore`, `runtime.txt`, `run_local.py`, and `DEPLOY.md`.

---

## 2. Before vs. After Metrics

| Metric | Before Cleanup | After Cleanup |
|---|---:|---:|
| Web-deployable bundle (`bone_web_gui` + modules + `models/` + `sample_images/` + config) | N/A (coupled to `402.5 MB` master folder) | **37 files, 50.27 MB** |
| Archived legacy/generated files (`_archive/`) | 0 | **1,972 files, 171.76 MB** |
| Root Python modules | 12 files | **19 files (5,627 LOC)** |
| Unit test suite (`tests/`) | 4 files (18 tests) | **5 files (591 LOC, 21 tests)** |
| `requirements.txt` pinned runtime/test packages | 16 unpinned | **12 pinned** (`opencv-python-headless`) |
| `v5i` test image parity (`Hip_104_raw_jpg...`) | Dice `0.8569`, IoU `0.7497` | **Dice `0.8569`, IoU `0.7497`** (unchanged) |
| CPU inference time (`sample_pelvis_01.jpg`, light default / full TTA) | - | **666.7 ms** (seg `541.2 ms`) / **1613.0 ms** |

---

## 3. Verification Results
- `requirements.txt` pinned runtime/test packages: `12` (`torch==2.6.0`, `monai==1.5.0`, `opencv-python-headless==5.0.0.93`, etc.)
- Fresh CPU-only virtualenv (`.venv_cpu`): `pip install` succeeded with zero conflicts, `pytest tests/ -v` **21/21 PASSED** (`7.35s`), and `streamlit run bone_web_gui.py` returned **`200 ok`** on `/_stcore/health`.
- `import medical_engine, generate_bone_report, config, classes, baseline, quality, calibration, owner_features`: **PASS**
- `test_pdf_report.py`: **PASS** (generated valid PDF in temp dir)
- `pytest tests/ -v`: **21/21 PASSED** (`8.40s`)
- Locked vs. unlocked leak checks (`test_locked_vs_unlocked_csv_and_pdf_no_leak`, `test_owner_password_hmac_and_rate_limiting`): **PASS**
- `v5i` test parity check: **PASS** (identical Dice/IoU)
- Docker: CLI not installed on this Windows host (`Dockerfile` and `.dockerignore` created for container builds).

---

## 4. Restore Instructions
If you ever need to restore any archived file:
1. **From `_archive/`**: Move any item back from `e:\bone\_archive\<relative_path>` to `e:\bone\<relative_path>` (see `_archive/archive_manifest.json` for the complete list of moved paths).
2. **From Git**: Switch back to `main` (`git checkout main`) or reset `cleanup` to the pre-cleanup snapshot commit (`git checkout 85088a3`).
