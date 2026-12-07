# 04 — Web UI, High-Res PDF Reporting, Deployment & Verification Spec

**Primary Modules:**
- `D:\bone\bone_web_gui.py`
- `D:\bone\generate_bone_report.py`
- `D:\bone\.streamlit\config.toml`
- `D:\bone\RadiologyAI.cs` / `RadiologyAI.exe`
- `D:\bone\launch_gui.bat` / `launch_gui.ps1`
- `D:\bone\test_pdf_report.py`

---

## 1. Streamlit Web Workstation Specification (`bone_web_gui.py`)

### 1.1 Server & Theme Configuration (`.streamlit\config.toml`)
```toml
[theme]
base = "light"
primaryColor = "#0284C7"
backgroundColor = "#FFFFFF"
secondaryBackgroundColor = "#F8FAFC"
font = "sans serif"
```
- Uses theme-adaptive CSS variables (`var(--secondary-background-color)`, `inherit`) without hardcoding text color so both Light and Dark themes preserve high contrast.
- Responsive sidebar enforced with `min-width: 330px !important`.
- Interactive option cards (`div[data-testid="stRadio"]`): `2px solid #CBD5E1` borders, `2.5px solid #64748B` unselected circles, hover lift transition, and `#0284C7` active selection highlight.

### 1.2 Sidebar Controls
1. **Visualization Mode (`vis_mode`)**:
   - `18-Class Anatomical Bone Map (Individual Colored Bones)` *(default)*
   - `PACS Diagnostic Triptych (3-Panel)`
   - `Interactive Curtain Slider (Reveal)`
2. **Edge Precision & Tuning**:
   - `Cortical Sensitivity` slider: `0.20–0.80` (default `0.45`, step `0.05`)
   - `Overlay Transparency` slider: `0.20–0.80` (default `0.45`, step `0.05`)
   - `Dual-Engine Ultra Precision` checkbox (default `True`)
   - `Test-Time Augmentation (TTA)` checkbox (default `True`)
3. **Physical Scale & Calibration**:
   - `Detector Calibration Preset` selectbox (`0.175`, `0.140`, `0.200`, `Anatomical Auto-Scale`, `Custom`)
   - `Measurement Unit Format` radio (`Millimeters (mm)`, `Centimeters (cm)`, `Dual Format (mm & cm)` — default Dual)
4. **Held-Out Test Benchmark Expander**:
   - Evaluates `bin_model` across `DATA_PELVIS/test/*_gtmask.png` (`Dice DSC` and `IoU`).

### 1.3 Main Workspace Sections
1. **Input Selector**: Upload (`PNG`, `JPG`, `JPEG`, `BMP`) or select clinical benchmark from `valid/`.
2. **Top KPI Scorecards**: `Radiograph Format (W × H px)`, `Cortical Bone Coverage (%)`, `Femoral Symmetry Ratio`, `Landmarks Recognized (N / 18 Structures)`.
3. **Diagnostic Radiograph Findings**: Renders selected visualization mode (2-column 18-class map, 3-panel triptych, or split curtain slider).
4. **Standardized Proximal Femur Analysis Suite**:
   - **Sub-Section 1 — Color-Coded Anatomical Sub-Structures**: Side-by-side Patient Right (left) and Patient Left (right) crops with legend (`Femoral Shaft & Head`, `Greater Trochanter`, `Lesser Trochanter`, `Acetabular Margin`) and caption showing physical field (`mm`/`cm`), anatomical area (`cm²`), and scale (`mm/px`).
   - **Sub-Section 2 — Orthopedic Morphometry & CCD Angle Calculation**: Side-by-side morphometry crops, metric cards (`NSA`, `Minimal Neck Width` in `mm/cm/px`, `Femoral Head Ø` & `Radius` in `mm/cm/px`, `CWR`), `DEXA Neck ROI Box` banner, and 1-click PNG crop downloads.
5. **AI Quality Assurance (QA) Supervisor**: Verdict banner + expandable 5-check audit DataFrame.
6. **Quantitative Measurements Tables**:
   - `Quantitative Structure Inventory (Dual: cm² & px)` for all 18 classes.
   - `Bilateral Symmetry Assessment (Dual: cm² & px)` for 6 bilateral pairs.
7. **Clinical Documentation & Exports**: 1-click `Download PDF Medical Report` and `Download Triptych (JPG)`.

---

## 2. High-Resolution PDF Report Generator (`generate_bone_report.py`)

### 2.1 Document Layout & Resolution Policy
- **Page Setup**: ReportLab `letter`, `36pt` margins on all sides (`540pt` content width).
- **Anti-Blurriness High-DPI Image Pipeline**:
  - Original X-Ray & 18-class overlay: preserved up to `1600 px` max dimension using `cv2.INTER_AREA` and `cv2.IMWRITE_JPEG_QUALITY = 98` (aspect ratio preserved within `260 × 260 pt`).
  - 3-Panel Triptych: preserved up to `2400 px` width at `98%` JPEG quality (rendered at `540 pt` proportional height).
  - Proximal Femur ROI crops (Anatomical & Morphometry): saved **lossless `.png`** (`roi_anat_<side>.png`, `roi_morph_<side>.png`) scaled proportionally up to `2.4 × 2.6 in`.

### 2.2 Report Sections
1. **Header & Study Metadata Box**: Title, Study ID, Timestamp, AI Engine name, Overall Bone Mass Ratio (%).
2. **Section 1 — Visual Findings & Segmentation Maps**: Side-by-side Original + 18-Class Map, plus full-width 3-Panel Solid Bone Triptych.
3. **Section 2 — Quantitative Anatomical Structure Inventory**: Displays active scale (`mm/px`), `Area (cm² / px)`, `Bone Mass %`, and `Bounding Box (mm / px) [W × H]` for all 18 anatomical structures.
4. **Section 3 — Bilateral Symmetry Analysis**: 6 paired structures with `Left Area (cm² / px)`, `Right Area (cm² / px)`, `L/R Area Ratio`, and symmetry status (`0.85 <= ratio <= 1.15`).
5. **Section 4 — AI QA Supervisor Audit**: Pass/Review verdict banner and 5-row clinical verification table.
6. **Section 5 — Standardized Bilateral Proximal Femur Analysis & Orthopedic Morphometry**:
   - Dual-row comparison table: Row 1 = Color-coded anatomical sub-structures (`mm`, `cm`, `px` field dimensions); Row 2 = Orthopedic morphometry overlays with `NSA (CCD Angle)`, classification, `Minimal Neck Width (mm / cm / px)`, `CWR`, `Femoral Head Ø & Radius (mm / cm / px)`, and `DEXA ROI Box (mm / cm / px)`.
7. **Research Prototype Disclaimer**: Footer disclaimer clarifying research/educational use.

---

## 3. Windows Deployment & Launchers

| Artifact | Purpose & Mechanism |
|---|---|
| `RadiologyAI.exe` (`RadiologyAI.cs`) | C# WinForms executable. Checks if `127.0.0.1:8501` is open; if not, launches `venv\Scripts\python.exe -m streamlit run bone_web_gui.py --server.port 8501 --server.headless true` with hidden console (`CreateNoWindow = true`), polls port up to 20s (`40 × 500ms`), and opens default browser to `http://localhost:8501`. |
| `launch_gui.bat` | Launches `D:\bone\venv\Scripts\streamlit.exe run "D:\bone\bone_web_gui.py" --server.port 8501 --server.headless false`. |
| `launch_gui.ps1` | PowerShell equivalent of `launch_gui.bat`. |

---

## 4. Verification & Testing

1. **High-Resolution PDF & Dual-Unit Smoke Test (`D:\bone\test_pdf_report.py`)**:
   - Loads a radiograph from `pelvis_xray.v5i.coco/test`, executes `extract_proximal_femur_rois` and `compute_femur_orthopedic_morphometry`, and compiles `D:\bone\test_highres_diagnostic_report.pdf` via `generate_pdf_report`.
2. **Sub-Project Unit Tests (`proximal_femur_analysis_master/tests/`)**:
   - `test_calibration.py`, `test_geometry.py`, `test_measurements.py`, `test_preprocessing.py`, `test_roi.py`, `test_transforms.py` (runnable via `pytest`).
