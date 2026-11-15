# Proximal Femur Analysis (master)

Automated side-specific **proximal-femur** localisation, segmentation, ROI
extraction, structural / texture analysis and femoral-head morphometry from
AP hip / pelvis radiographs.

This repository is the **merge of two complementary prototypes** into one
cohesive project that shares a single dataset, a single configuration file
and a single set of tests:

| Source project | Role in the master tree |
|---|---|
| **femur_analysis** (MONAI DL backbone) | Deep-learning path: MONAI U-Net training/inference, 4-class segmentation, DICOM pixel-spacing calibration, robust circle-fitting morphometry (Taubin/Pratt/RANSAC/centroid), CLIs `train.py` / `infer.py` / `measure.py`. |
| **Proximal_Femur_Analysis** (classical OpenCV pipeline) | Classical path: OpenCV preprocessing + YOLO/OpenCV localisation, U-Net/OpenCV segmentation, anatomical ROI decomposition (head/neck/trochanter/shaft/trabecular), 17-metric structural & texture table (GLCM/LBP/entropy/porosity), image-quality assessment, PDF + CSV report export, synthetic phantom generator, Streamlit dashboard, executed demo + evaluation. |

Both backbones read the **same** `configs/config.yaml` and operate on the
**same** synthetic phantom dataset under `data/raw/`.

> **RESEARCH-USE ONLY.** This software is NOT a clinical diagnostic system.
> It does not estimate BMD or T-scores and does not diagnose osteoporosis.
> A plain AP radiograph cannot measure true 3D bone porosity; the porosity
> output is a radiographic proxy. Measurements are in pixels or dimensionless
> ratios unless valid DICOM pixel spacing or a calibration marker exists.

---

## Architecture

```
AP hip / pelvis radiograph (PNG / JPG / DICOM)
        |
        v
[1] Preprocess + quality   - grayscale, resize, CLAHE, denoise, quality flags
        |
        v
[2] Localisation           - YOLO (trained weights) or OpenCV baseline
                             Left_Femur / Right_Femur boxes (patient side)
        |
        v
[3] Segmentation           - MONAI U-Net (4-class)  OR  classical U-Net/OpenCV
        |
        v
[4] ROI extraction         - head, neck, trochanter, proximal shaft,
                             trabecular (eroded neck interior)
        |
        v
[5] Structural + texture   - geometric, cortical, GLCM, LBP, entropy,
     morphometry            porosity proxy; circle-fit morphometry (mm)
        |
        v
[6] Visualisation / export - overlays, scale bars, CSV + PDF reports,
                             Streamlit dashboard
```

Two execution paths live side by side:

* **Deep-learning path** — `train.py` trains a 4-class MONAI U-Net;
  `infer.py` runs batch inference + Dice/HD95 evaluation; `measure.py`
  computes calibrated femoral-head morphometry from a model checkpoint or a
  pre-existing mask. These use the `analysis/` (calibration + geometry),
  `data/` (MONAI transforms/dataloader), `models/` (segmenter + postprocess)
  and `utils/` (config + visualization) packages.
* **Classical path** — `run_demo.py` runs the complete OpenCV pipeline
  (Modules 1-6) over the phantom dataset, evaluates against ground truth and
  renders all figures + CSV/JSON/PDF. `app.py` is the Streamlit dashboard.
  The classical modules live under `classical/` and `training/`.

### Laterality convention

All images follow the standard radiological display of an AP pelvis
radiograph: the **patient's anatomical RIGHT** proximal femur appears on the
**LEFT** side of the image and the patient's **LEFT** femur on the **right**.
YOLO class labels refer to the PATIENT's anatomical sides (`Left_Femur`,
`Right_Femur`), never to image position alone; when a side marker or dataset
metadata is available it takes precedence. Image x-position alone is never
used as proof of laterality.

### Multi-class label map (deep-learning path)

| Index | Label | Colour (RGB) |
|------:|-------|--------------|
| 0 | background | black |
| 1 | femoral head | red |
| 2 | femoral neck / shaft | blue |
| 3 | acetabulum | yellow |

---

## Project layout

```
proximal_femur_analysis/
├── configs/
│   └── config.yaml              # unified configuration (both backbones)
├── data/
│   └── raw/                     # synthetic phantom dataset
│       ├── phantom_000.png            # radiograph-like image
│       ├── phantom_000_gtmask.png      # binary femur GT mask
│       ├── phantom_000_gtmask4.png     # 4-class GT mask (built by script)
│       └── phantom_000_gt.json         # laterality + head/neck GT params
├── analysis/                    # DL morphometry primitives
│   ├── calibration.py           # DICOM pixel-spacing -> mm conversion
│   └── geometry.py              # circle fitting (Taubin/Pratt/RANSAC/centroid)
│                                # + Morphometry dataclass
├── data/                        # DL data layer
│   ├── transforms.py            # MONAI load/val/train/infer transforms
│   └── dataloader.py            # dataset discovery, split, DataLoaders
├── models/                      # DL model layer
│   ├── segmenter.py             # build_model/loss/optim/scheduler/Metrics
│   └── postprocess.py           # logits -> clean multiclass mask
├── utils/
│   ├── config.py                # YAML load, seeding, device, output dirs
│   └── visualization.py         # overlay, scale bar, annotated report figure
├── classical/                   # classical OpenCV pipeline (Project A)
│   ├── settings.py              # flat-attr shim over the unified YAML
│   ├── preprocessing.py         # Module 1
│   ├── quality_assessment.py     # Module 1b
│   ├── localization.py          # Module 2 (YOLO + OpenCV baseline)
│   ├── segmentation.py          # Module 3 (U-Net + OpenCV baseline)
│   ├── roi_extraction.py        # Module 4 (head/neck/trochanter/shaft/trab)
│   ├── structural_analysis.py   # Module 5 (17-metric table)
│   ├── texture_analysis.py      # GLCM / LBP / entropy / porosity proxy
│   ├── visualization.py        # research figure helpers
│   ├── report_generation.py     # CSV + PDF export (Module 6b)
│   ├── pipeline.py              # end-to-end analyse_image()
│   └── unet_model.py            # binary U-Net builder (smp)
├── training/                    # classical training + synthetic data
│   ├── synthetic_phantom.py     # phantom generator with ground truth
│   ├── augmentation.py          # train-time augmentation (flip swaps side)
│   ├── evaluate.py              # localisation/segmentation/measurement metrics
│   ├── train_unet.py            # classical U-Net training
│   └── train_yolo.py            # YOLO localisation training
├── scripts/
│   └── build_multiclass_masks.py # binary GT + GT json -> 4-class GT mask
├── tests/
│   ├── test_calibration.py      # DICOM calibration unit tests
│   ├── test_geometry.py         # circle fitting + morphometry unit tests
│   ├── test_transforms.py       # MONAI transforms + postprocess smoke tests
│   ├── test_preprocessing.py    # classical Module 1 tests
│   ├── test_roi.py              # classical Module 4 tests
│   └── test_measurements.py     # classical Module 5 tests
├── train.py                     # DL: train + validate + checkpoint
├── infer.py                     # DL: batch inference + Dice/HD95
├── measure.py                   # DL: morphometry from checkpoint or mask
├── run_demo.py                  # classical: full pipeline + evaluation
├── app.py                       # classical: Streamlit dashboard
├── check_libraries.py           # optional dependency probe
├── requirements.txt
└── README.md
```

---

## Installation

```bash
pip install -r requirements.txt
# Deep-learning backbone (optional):
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install monai pydicom
# Optional classical trained backends / dashboard:
pip install segmentation-models-pytorch ultralytics streamlit
```

The classical pipeline runs with **only** the OpenCV / scikit-image /
scipy / reportlab stack installed; the DL path additionally needs
`torch` + `monai` + `pydicom`.

---

## Quick start

### Build the 4-class ground-truth masks (once)

```bash
python scripts/build_multiclass_masks.py --data-root data/raw
```

This turns every `phantom_XXX_gtmask.png` (binary) + `phantom_XXX_gt.json`
into a `phantom_XXX_gtmask4.png` (4-class) needed by the DL training path.

### Deep-learning path

```bash
# 1. train the 4-class U-Net
python train.py --epochs 50

# 2. batch inference + Dice/HD95 against GT
python infer.py --checkpoint outputs/checkpoints/best_model.pt

# 3. morphometry from the trained model (or from a pre-existing mask)
python measure.py --input data/raw/phantom_000.png \
                  --checkpoint outputs/checkpoints/best_model.pt
python measure.py --input data/raw/phantom_000.png \
                  --mask data/raw/phantom_000_gtmask4.png --mm-per-pixel 0.143
```

### Classical path

```bash
# full demo: generate phantoms (if absent), run Modules 1-6, evaluate, export
python run_demo.py            # 12 phantoms, full evaluation
python run_demo.py --quick    # 4 phantoms, smoke test

# interactive dashboard
streamlit run app.py
```

---

## Calibration

Physical units come from DICOM `PixelSpacing` (0028,0030) then
`ImagerPixelSpacing` (0018,1164) automatically; for non-DICOM inputs the
CLI flag `--mm-per-pixel` or the config default
(`calibration.default_mm_per_pixel`, 0.143 mm/px) is used. Non-square pixel
spacing is reduced to an isotropic value per `calibration.non_square_policy`
(`mean` | `row` | `col` | `raise`). The provenance is recorded per
measurement (`calibration_source`).

## Circle fitting & morphometry

The deep-learning morphometry path fits a circle to the femoral-head
contour and reports radius / diameter / area / perimeter / circularity in
both pixels and millimetres. Available fitters (config
`morphometry.fitter`): `taubin` (default, closed-form eigen), `pratt`
(4ac-b²=1 constraint), `ransac` (outlier-robust) and `centroid` (fallback).
The inferior femoral-neck junction arc is excluded
(`morphometry.exclude_neck_fraction`) so the fit captures the articular
sphere; a `circularity_warning` is raised when sphericity drops below
`morphometry.circularity_warning_threshold`.

## Synthetic phantom dataset

The 12-image dataset under `data/raw/` is generated by
`training/synthetic_phantom.py`. Each phantom renders two proximal femora
(patient Right on image-left, patient Left on image-right) with a bright
cortical rim, a textured trabecular interior, soft-tissue background,
low-frequency illumination drift, Gaussian noise and L/R side markers. The
ground truth per side (head equivalent radius, neck width, neck-shaft
angle, femur bounding box, exact binary mask) is written to
`phantom_XXX_gt.json` and `phantom_XXX_gtmask.png`. **The phantoms are NOT
real radiographs**; all quantitative results obtained on them are
software-verification results, not clinical evidence. Regenerate with:

```bash
python -c "from training.synthetic_phantom import generate_dataset; \
            generate_dataset('data/raw', n_images=12, seed=42)"
```

## Testing

```bash
pytest -q
```

The geometry, calibration, classical preprocessing/ROI/measurement tests
run with the OpenCV/scipy/skimage stack only. The MONAI transforms test
requires `torch` + `monai`.

## Disclaimer

Research-use image-analysis prototype. Not intended for clinical
diagnosis. Measurements are in pixels or dimensionless ratios unless valid
DICOM pixel spacing or a calibration marker is available. The porosity
output is a radiographic proxy, not true 3D bone porosity.
