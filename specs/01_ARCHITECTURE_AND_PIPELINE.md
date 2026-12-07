# 01 — Architecture & Inference Pipeline Specification

**Primary Modules:**
- `D:\bone\medical_engine.py`
- `D:\bone\bone_web_gui.py`
- `D:\bone\proximal_femur_analysis_master\classical\pipeline.py`

---

## 1. High-Level System Architecture

The workspace implements a **two-tier architecture**:
1. **Primary Workstation Tier (`D:\bone\`)**: Production 19-class pelvic & proximal femur workstation powered by MONAI U-Net models, Dual-Engine Ultra-Precision inference, orthopedic morphometry, 5-point AI QA, and high-resolution ReportLab PDF export.
2. **Modular Research Sub-Pipelines (`D:\bone\proximal_femur_analysis_master\` & `D:\bone\femur_analysis\`)**: Unified 4-class MONAI U-Net pipeline (`train.py`, `infer.py`, `measure.py`) and 6-module classical OpenCV/YOLO pipeline (`classical/`, `app.py`, `run_demo.py`).

```text
Input AP Pelvic / Hip Radiograph (PNG / JPG / BMP)
  │
  ▼
[Stage 1] Preprocessing (preprocess_radiograph)
  │  uint8 normalization -> Bilateral Filter (d=5, sigmaColor=25, sigmaSpace=25)
  │  -> CLAHE (clipLimit=2.0, tileGridSize=8x8)
  │
  ▼
[Stage 2] Dual-Engine Ultra-Precision Inference (predict_ultra_precision_pelvis)
  ├──► Branch A: Binary Cortical Bone Anchor (best_bone_v2.pt, 512x512, Flip TTA)
  │      -> Edge-guided refinement -> Cortical Bone Envelope Mask
  │
  └──► Branch B: 19-Class Pelvis Recognizer (best_pelvis_v2.pt, scales=[512, 640])
         -> Horizontal Flip TTA with BILATERAL_SWAP_MAP class transposition
         -> Bilinear probability interpolation back to native (H, W)
  │
  ▼
[Stage 3] Dual-Engine Cortical Gating
  │  Suppress classes 1..18 (except class 13 PelvicBrim) where binary anchor == 0
  │  -> argmax -> raw 19-class prediction
  │
  ▼
[Stage 4] Anatomical Prior Regularization (regularize_anatomical_mask)
  │  - Class 16 (Sacrum-Coccyx): keep >=12% max components, fill internal bowel-gas holes,
  │    resolution-scaled morphological closing, Gaussian contour smoothing, protect ilium/femur
  │  - Other classes (except 13, 16): remove disconnected specks < 0.01% of image area
  │
  ▼
[Stage 5] Continuous Sobel Edge Snapping (refine_mask_with_edges)
  │  GaussianBlur(7x7, 1.5) -> threshold(confidence_th) -> resolution-scaled closing
  │  -> connected-component filtering (min_area = 0.04% of H*W)
  │
  ▼
[Stage 6] Downstream Clinical Modules
  ├──► 18-Class Overlay, Green Overlay, Binary Mask, Split Curtain View, 3-Panel Triptych
  ├──► Side-Specific Proximal Femur ROIs + Orthopedic Morphometry (NSA/CCD, DEXA Box, mm/cm/px)
  ├──► 5-Criteria Autonomous AI QA Supervisor
  └──► High-Resolution Clinical PDF Report (generate_bone_report.py)
```

---

## 2. Stage-by-Stage Functional Specification

### 2.1 Preprocessing (`preprocess_radiograph`)
- **Input**: 2D grayscale NumPy array `img_gray`.
- **Normalization**: If `dtype != uint8`, applies `cv2.normalize(img_gray, None, 0, 255, cv2.NORM_MINMAX)` and casts to `uint8`.
- **Denoising**: Edge-preserving bilateral filter `cv2.bilateralFilter(img_gray, d=5, sigmaColor=25, sigmaSpace=25)`.
- **Contrast Enhancement**: `cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))`.

### 2.2 Binary Bone Inference (`predict_bone_mask_industry`)
- **Model**: 2-class MONAI `UNet` (`best_bone_v2.pt`, fallback `best_bone_model.pt`).
- **Input Size**: `512 × 512`, scaled to `[0.0, 1.0]`.
- **AMP**: `torch.amp.autocast("cuda", enabled=(device.type == "cuda"))`.
- **Test-Time Augmentation (`use_tta=True`)**: Horizontal flip (`torch.flip(..., dims=[3])`), softmax probability averaging `0.5 * (prob_orig + prob_flip)`.
- **Output**: `(refined_mask, prob_full)` at original `(H, W)` resolution.

### 2.3 Dual-Engine Ultra-Precision Inference (`predict_ultra_precision_pelvis`)
When `enable_ultra=True` in the workstation:
1. **Cortical Envelope Anchor**: Calls `predict_bone_mask_industry` to produce `bone_mask_clean`.
2. **Multi-Scale Feature Pyramid**: Evaluates `pelvis_model` at `scales = [512, 640]` (or `[512]` if `multi_scale=False`).
3. **Bilateral Symmetry TTA**: When `use_bilateral_tta=True`, evaluates horizontally flipped input and transposes symmetric L/R anatomical channel probabilities using `BILATERAL_SWAP_MAP`:
   - `1 ↔ 2` (`AcetabulumL ↔ AcetabulumR`)
   - `3 ↔ 4` (`FemurL ↔ FemurR`)
   - `5 ↔ 6` (`GreaterTrochanterL ↔ GreaterTrochanterR`)
   - `7 ↔ 8` (`IliumL ↔ IliumR`)
   - `9 ↔ 10` (`IschiumL ↔ IschiumR`)
   - `11 ↔ 12` (`LesserTrochanterL ↔ LesserTrochanterR`)
   - `14 ↔ 15` (`PubisL ↔ PubisR`)
   - `17 ↔ 18` (`TearDropL ↔ TearDropR`)
4. **Dual-Engine Gating**: Sets foreground class probabilities `1..18` (excluding `13: PelvicBrim`) to `0.0` outside `bone_mask_clean > 0` and assigns background probability `1.0`.
5. **Fallback Mode (`enable_ultra=False`)**: Single-pass `512 × 512` `pelvis_model` inference followed by `regularize_anatomical_mask` and `refine_mask_with_edges`.

### 2.4 Anatomical Prior Regularization (`regularize_anatomical_mask`)
- **Sacrum-Coccyx (Class 16)**:
  - Retains connected components with area `>= 0.12 * max_area`.
  - Fills internal contours (`cv2.RETR_CCOMP`, external contours drawn filled) to eliminate rectal/sigmoid bowel-gas radiolucency pockets.
  - Applies elliptical morphological closing with odd kernel size `max(13, int(min(h, w) * 0.016))`.
  - Smooths boundaries with `GaussianBlur((9, 9), 2.5) >= 0.5`.
  - Protects adjacent bone classes `[1, 2, 3, 4, 7, 8]` from being overwritten.
- **Other Structures (Classes `1..18` excluding `13, 16`)**:
  - Removes stray disconnected components smaller than `min_speck = int(h * w * 0.00010)` when multiple components exist (always preserving the largest component).

### 2.5 Edge-Guided Boundary Snapping (`refine_mask_with_edges`)
- Resizes probability map to `(W, H)` via bilinear interpolation and clips to `[0.0, 1.0]`.
- Computes Sobel gradients (`ksize=3`) for cortical gradient telemetry.
- Applies `GaussianBlur((7, 7), 1.5)` and thresholds at `confidence_th` (default `0.45`, slider `0.20–0.80`).
- Morphological closing with odd elliptical kernel `max(7, int(min(h, w) * 0.008))`, followed by 8-connected component filtering keeping `area >= int(h * w * 0.0004)` and a final `3 × 3` elliptical smoothing close.

---

## 3. Secondary Sub-Pipelines (`proximal_femur_analysis_master`)

Both sub-pipelines share `proximal_femur_analysis_master/configs/config.yaml`:
- **Deep Learning Path (`train.py`, `infer.py`, `measure.py`)**: 4-class MONAI UNet (`background`, `femoral_head`, `femoral_neck_shaft`, `acetabulum`), MONAI percentile normalization (`0.5–99.5%`), post-processing (`AsDiscrete` → `KeepLargestConnectedComponent` → closing → `binary_fill_holes`), and Taubin/Pratt/RANSAC femoral head circle fitting (`analysis/geometry.py`) with DICOM calibration (`analysis/calibration.py`).
- **Classical Path (`classical/pipeline.py`, `app.py`, `run_demo.py`)**: Grayscale + `1024×1024` CLAHE + quality gate (`sharpness >= 35.0`, `contrast >= 25.0`), YOLOv8 / OpenCV femur localization, U-Net (`smp`) / Otsu-edge segmentation, anatomical ROI decomposition (head, neck, trochanter, proximal shaft, trabecular interior), 17-metric GLCM/LBP/entropy/porosity analysis, and ReportLab PDF + CSV export.
