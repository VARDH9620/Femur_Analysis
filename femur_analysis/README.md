# Proximal Femur Analysis

A production-grade Python pipeline for **hip and pelvis AP X-ray analysis**,
built on **MONAI** and **PyTorch**. It segments the proximal femur and hip
joint (femoral head, femoral neck/shaft, acetabulum) and performs precise
quantitative morphometry of the femoral head — radius, diameter, area,
perimeter, sphericity — in calibrated millimetres.

---

## Features

- **Multi-format input**: DICOM `.dcm` (with automatic `PixelSpacing` /
  `ImagerPixelSpacing` extraction) and standard `.png`/`.jpg`/`.tif` with
  user-supplied `mm/px`.
- **MONAI preprocessing & augmentation**: `LoadImaged`, `EnsureChannelFirstd`,
  `ScaleIntensityRangePercentilesd` (0.5–99.5 % windowing), `Resized` to
  512×512; train-time `RandAffined`, `RandGaussianNoised`,
  `RandGaussianSmoothd`, `RandAdjustContrastd`.
- **MONAI UNet** (also `AttentionUnet` / `DynUNet`) with **4-class output**
  (background / femoral head / femoral neck & shaft / acetabulum), trained
  with `DiceCELoss`, `AdamW` and `CosineAnnealingLR`; evaluated with `Dice`
  and HD95.
- **Post-processing**: `AsDiscrete(argmax=True)` →
  `KeepLargestConnectedComponent` per class → morphological closing + hole
  filling (`scipy.ndimage.binary_fill_holes`).
- **Biomechanical morphometry**: OpenCV contour extraction + robust circle
  fitting (Taubin / Pratt / RANSAC), with neck-arc exclusion so the fit
  captures the articular sphere. Outputs pixel-space and calibrated
  mm / mm² metrics plus a sphericity/circularity index for Cam/FAI screening.
- **Visualisation & reporting**: annotated overlays (segmentation mask,
  best-fit circle, centroid, scale bar, metric panel) saved as PNG, plus
  structured `results.json` and `results.csv`.
- **CLI**: single-image and directory-batch processing; unit-tested core.

---

## Project structure

```text
femur_analysis/
├── configs/
│   └── config.yaml              # Hyperparameters, paths, training settings
├── data/
│   ├── dataloader.py            # MONAI Dataset & DataLoader setup
│   └── transforms.py            # Preprocessing & augmentation pipelines
├── models/
│   ├── segmenter.py             # MONAI network definition & loss functions
│   └── postprocess.py          # AsDiscrete + KeepLargest + morph + holes
├── analysis/
│   ├── geometry.py              # Circle fitting, contour extraction, size
│   └── calibration.py           # DICOM metadata reader & mm conversion
├── utils/
│   ├── visualization.py         # Diagnostic plots, overlays, annotations
│   └── config.py                # Config loading, seeding, device helpers
├── tests/
│   ├── test_geometry.py         # Circle fitting + metric conversion
│   ├── test_calibration.py      # DICOM pixel-spacing reader
│   └── test_transforms.py       # MONAI transforms + post-processing
├── train.py                     # Training & validation loop
├── infer.py                     # Batch inference & evaluation
├── measure.py                   # Morphometric measurement entrypoint
├── requirements.txt
└── README.md
```

---

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# For CPU-only torch:
pip install torch --index-url https://download.pytorch.org/whl/cpu
# For CUDA 12.1:
# pip install torch --index-url https://download.pytorch.org/whl/cu121
```

Then point `configs/config.yaml` -> `paths.data_root` at your image directory.
The expected naming convention (used by the supplied phantom dataset) is:

```text
data/raw/
├── phantom_000.png            # the radiograph
├── phantom_000_gtmask.png     # binary or multiclass mask (label)
└── phantom_000_gt.json        # optional ground-truth morphometry
```

Mask values: `0`=background, `1`=femoral head, `2`=femoral neck/shaft,
`3`=acetabulum. Binary masks (`0`/`255`) are auto-promoted to class 1.

---

## Usage

### Train

```bash
python train.py --epochs 100 --batch-size 4
# Override config path / device:
python train.py --config configs/config.yaml --device cuda --epochs 50
# Resume:
python train.py --resume outputs/checkpoints/last_model.pt
```

Checkpoints are written to `outputs/checkpoints/best_model.pt` and
`outputs/checkpoints/last_model.pt`; training history to
`outputs/training_history.json`.

### Inference (batch)

```bash
python infer.py --checkpoint outputs/checkpoints/best_model.pt \
                --input data/raw --output outputs/inference
# Force a calibration override (e.g. for non-DICOM images):
python infer.py --checkpoint best_model.pt --mm-per-pixel 0.143
```

Produces `outputs/inference/results.json`, `results.csv`, per-image
`masks/<id>_mask.png` and `figures/<id>_<side>_overlay.png`. When ground-truth
masks exist it also reports per-image Dice / HD95.

### Morphometry only (from a pre-segmented mask)

```bash
# Single image + binary mask:
python measure.py --input image.png --mask image_gtmask.png --mm-per-pixel 0.143
# Single image + trained model:
python measure.py --input image.png --checkpoint outputs/checkpoints/best_model.pt
# Directory batch with model:
python measure.py --input dir/ --checkpoint best_model.pt --fitter taubin
# Directory batch against sibling GT masks (auto-discovered):
#   finds <stem>_gtmask4.png, then <stem>_gtmask.png, then <stem>_mask.png
python measure.py --input dir/ --mm-per-pixel 0.143
```

Outputs `outputs/measurements/results.json`, `results.csv`, and
`<id>_<side>_overlay.png` per detected femoral head.

---

## Circle fitters

`analysis/geometry.py` implements four fitters, selectable via
`--fitter` / `configs/config.yaml`:

| Method    | Type      | Notes |
|-----------|-----------|-------|
| `taubin`  | algebraic | Closed-form, gradient-normalised; default. |
| `pratt`   | algebraic | 1/a (4ac-b²=1) constraint; very stable. |
| `ransac`  | geometric | Robust to osteophytes / outliers. |
| `centroid`| heuristic | Mean radius to centroid; safe fallback. |

A configurable fraction (`morphometry.exclude_neck_fraction`, default 0.25)
of the contour arc on the femoral-neck side is excluded before fitting so
the circle captures the articular sphere rather than the flattened neck
junction.

---

## Outputs

For each detected femoral head, the pipeline records:

| Field | Description |
|-------|-------------|
| `center_x_px`, `center_y_px` | Best-fit circle centroid (pixels). |
| `radius_px`, `diameter_px` | Pixel-space radius / diameter. |
| `area_px2`, `perimeter_px` | Mask area & contour perimeter (px). |
| `circularity` | `4π·A / P²` (1.0 = perfect circle). |
| `radius_mm`, `diameter_mm` | Calibrated physical radius / diameter. |
| `area_mm2`, `perimeter_mm` | Calibrated physical area / perimeter. |
| `rms_residual_px` | RMS radial residual of the fit. |
| `mm_per_pixel`, `calibration_source` | Calibration provenance. |
| `circularity_warning` | True if `circularity < 0.85` (possible Cam/FAI). |

---

## Testing

```bash
pytest tests/ -v
```

Covers: Taubin / Pratt / RANSAC / centroid fits on perfect, noisy and
outlier-contaminated circles; contour extraction; hole filling; morphological
closing; neck-arc exclusion; calibration conversion; DICOM pixel-spacing
reading (with synthetic DICOM files); non-square pixel handling; MONAI
transform shapes; full post-processing.

---

## Configuration

All hyperparameters live in `configs/config.yaml`. Key sections:

- `paths`: data root, output dir, split file, checkpoint dir.
- `calibration`: default mm/px, non-square pixel policy, fallback behaviour.
- `preprocess`: spatial size, intensity percentiles.
- `augmentation`: RandAffine / noise / smoothing / contrast params.
- `model`: UNet channels/strides, dropout, norm; switch to `attention_unet`
  or `dynunet`.
- `loss` / `optimizer` / `scheduler`: DiceCELoss + AdamW + CosineAnnealingLR.
- `postprocess`: KeepLargest, fill-holes, closing radius.
- `morphometry`: fitter, neck-arc fraction, RANSAC params, warning threshold.

---

## Notes & limitations

- The model is trained from scratch on the supplied phantom dataset; on real
  clinical AP pelvis radiographs you should fine-tune with annotated data.
- The morphometry assumes the femoral head is approximately spherical in the
  AP projection; oblique/tilted acquisitions will bias the diameter.
- For non-DICOM inputs always supply `--mm-per-pixel` (or set
  `calibration.default_mm_per_pixel`); otherwise the default 0.143 mm/px is
  used and physical dimensions may be off.
