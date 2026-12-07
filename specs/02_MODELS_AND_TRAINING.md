# 02 — Models, Checkpoints, Datasets & Training Specification

**Primary Modules:**
- `D:\bone\train_industry.py`
- `D:\bone\convert_pelvis_coco.py`
- `D:\bone\proximal_femur_analysis_master\outputs\checkpoints\`
- `D:\bone\proximal_femur_analysis_master\data\raw\`

---

## 1. Production Deep Learning Models (Workstation)

### 1.1 Model Architectures (`monai.networks.nets.UNet`)

Both production models use 2D residual MONAI U-Nets with single-channel grayscale input normalized to `[0.0, 1.0]`:

| Parameter | Binary Bone Segmenter (`v2`) | 19-Class Pelvis Recognizer (`v2`) | Legacy `v1` Models |
|---|---|---|---|
| Checkpoint File | `best_bone_v2.pt` (26.0 MB) | `best_pelvis_v2.pt` (26.1 MB) | `best_bone_model.pt` / `best_pelvis_model.pt` |
| `spatial_dims` | `2` | `2` | `2` |
| `in_channels` | `1` | `1` | `1` |
| `out_channels` | `2` (`Background`, `Bone`) | `19` (`Background` + 18 structures) | `2` / `19` |
| `channels` | `(32, 64, 128, 256, 512)` | `(32, 64, 128, 256, 512)` | `(16, 32, 64, 128, 256)` |
| `strides` | `((2,2), (2,2), (2,2), (2,2))` | `((2,2), (2,2), (2,2), (2,2))` | `((2,2), (2,2), (2,2), (2,2))` |
| `num_res_units` | `2` | `2` | `2` |
| `dropout` | `0.15` | `0.15` | `0.10` |
| Input Spatial Size | `512 × 512` | `512 × 512` (eval at `[512, 640]`) | `512 × 512` |

### 1.2 Verified Checkpoint Metrics

Read directly from `best_bone_v2.pt`, `best_pelvis_v2.pt`, `bone_v2_history.json`, and `pelvis_v2_history.json`:

| Checkpoint | Epoch Trained / Best | Best Validation Dice | Validation Loss |
|---|---|---|---|
| `best_bone_v2.pt` | 100 / 100 | **0.9784** (`0.978369`) | `0.0871` |
| `best_pelvis_v2.pt` | 50 / 45 | **0.8564** (`0.856425`) | `0.3703` (epoch 45) |

---

## 2. 19-Class Anatomical Taxonomy & Color Palette

Defined identically across `medical_engine.py`, `generate_bone_report.py`, `train_industry.py`, and `convert_pelvis_coco.py`:

| ID | Class Name | BGR Color Tuple | Visual Description |
|---:|---|---|---|
| `0` | `Background` | `(0, 0, 0)` | Black |
| `1` | `AcetabulumL` | `(255, 69, 0)` | Red-Orange |
| `2` | `AcetabulumR` | `(255, 140, 0)` | Dark Orange |
| `3` | `FemurL` | `(30, 144, 255)` | Dodger Blue |
| `4` | `FemurR` | `(0, 191, 255)` | Deep Sky Blue |
| `5` | `GreaterTrochanterL` | `(0, 255, 127)` | Spring Green |
| `6` | `GreaterTrochanterR` | `(50, 205, 50)` | Lime Green |
| `7` | `IliumL` | `(255, 215, 0)` | Gold |
| `8` | `IliumR` | `(218, 165, 32)` | Goldenrod |
| `9` | `IschiumL` | `(138, 43, 226)` | Blue Violet |
| `10` | `IschiumR` | `(148, 0, 211)` | Dark Violet |
| `11` | `LesserTrochanterL` | `(255, 105, 180)` | Hot Pink |
| `12` | `LesserTrochanterR` | `(255, 20, 147)` | Deep Pink |
| `13` | `PelvicBrim` | `(0, 255, 255)` | Cyan *(excluded from solid bone mask)* |
| `14` | `PubisL` | `(60, 179, 113)` | Medium Sea Green |
| `15` | `PubisR` | `(32, 178, 170)` | Light Sea Green |
| `16` | `Sacrum-Coccyx` | `(255, 0, 255)` | Magenta |
| `17` | `TearDropL` | `(238, 130, 238)` | Violet |
| `18` | `TearDropR` | `(216, 191, 216)` | Thistle |

> Note: Class `13` (`PelvicBrim`) represents the pelvic inlet aperture and is explicitly excluded when generating `bone_mask` and the overlay maps (`bone_web_gui.py` lines 411–455; `medical_engine.py` lines 260–277).

---

## 3. Datasets & Mask Conversion

### 3.1 Available COCO Datasets (`proximal_femur_analysis_master\data\raw\`)

| Dataset Directory | Total Images | Train | Valid | Test |
|---|---:|---:|---:|---:|
| `pelvis_xray.v5i.coco` *(primary)* | **459** | 402 | 38 | 19 |
| `pelvis_xray.v1i.coco` *(fallback)* | 191 | 134 | 38 | 19 |
| `pelvis_xray.v2i.coco` | 191 | 0 | 191 | 0 |
| `pelvis_xray.v3i.coco` | 191 | 134 | 38 | 19 |
| `pelvis_xray.v4i.coco` | 191 | 134 | 38 | 19 |

### 3.2 COCO Polygon Conversion (`convert_pelvis_coco.py` & `build_masks_from_coco`)
For each `_annotations.coco.json` in `train/`, `valid/`, and `test/`:
- `<stem>_gtmask.png`: Binary mask (`0` = background, `255` = bone foreground).
- `<stem>_gtmask19.png`: Multi-class semantic mask (`0` = background, `1..18` = anatomical class ID).
- `<stem>_gtcolor.png` *(in `convert_pelvis_coco.py`)*: Color visualization overlay.
- `categories.json`: Class ID to name/BGR/RGB metadata.

---

## 4. Training Pipeline Specification (`train_industry.py`)

### 4.1 CLI Interface
- `--data-root`: Dataset root (default `D:\bone\proximal_femur_analysis_master\data\raw\pelvis_xray.v5i.coco`)
- `--output-dir`: Output directory (default `D:\bone\proximal_femur_analysis_master\outputs`)
- `--epochs`: Default `100`
- `--batch-size`: Default `4`
- `--lr`: Default `3e-4`
- `--img-size`: Default `512`
- `--device`: Default `"cuda"`
- `--mask-type`: `"multi"` (19 classes → `best_pelvis_v2.pt`) or `"binary"` (2 classes → `best_bone_v2.pt`)

### 4.2 Dataset Caching & Preprocessing (`PelvisDataset`)
- Loads all images into RAM at initialization.
- Applies `cv2.bilateralFilter(d=5, sigmaColor=25, sigmaSpace=25)` + `CLAHE(clipLimit=2.0, tileGridSize=(8, 8))`.
- Resizes image with `INTER_LINEAR`, masks with `INTER_NEAREST` (binarized `> 127` if `mask_type == "binary"`).

### 4.3 Train-Time Data Augmentation
1. **Horizontal Flip (`p = 0.5`)**: Flips image and mask left-right and **swaps bilateral class IDs** `(1↔2, 3↔4, 5↔6, 7↔8, 9↔10, 11↔12, 14↔15, 17↔18)` when `mask.max() > 1`.
2. **Brightness / Contrast Jitter (`p = 0.5`)**: `alpha ∈ [0.85, 1.15]`, `beta ∈ [-15, 15]`.
3. **Random Affine Rotation (`p = 0.3`)**: `angle ∈ [-8°, +8°]` (`BORDER_REFLECT_101` for image, `BORDER_CONSTANT` `0` for mask).

### 4.4 Optimization & Loss
- **Loss**: `monai.losses.DiceCELoss(to_onehot_y=True, softmax=True, lambda_dice=1.0, lambda_ce=1.0)`
- **Optimizer**: `torch.optim.AdamW(lr=3e-4, weight_decay=1e-4)`
- **LR Scheduler**: `CosineAnnealingWarmRestarts(T_0=20, T_mult=2, eta_min=1e-6)`
- **Precision**: CUDA `torch.amp.GradScaler` & `autocast("cuda")`
- **Checkpoint Criterion**: Highest mean foreground `dice_per_class` across classes `1..nc-1` on validation split.

---

## 5. Sub-Pipeline Models (`proximal_femur_analysis_master/configs/config.yaml`)

- **4-Class MONAI DL Backbone (`train.py`)**: `UNet`, `AttentionUnet`, or `DynUNet`, `channels=[16, 32, 64, 128, 256]`, `out_channels=4` (`background`, `femoral_head`, `femoral_neck_shaft`, `acetabulum`), `DiceCELoss(class_weights=[0.1, 1.0, 0.4, 1.0])`, `AdamW(lr=2e-4)`, `CosineAnnealingLR(T_max=100)`.
- **Classical Localization & Segmentation (`classical/`)**: Optional `yolov8n.pt` (`640×640`, `AdamW`, `conf=0.25`) + `segmentation-models-pytorch` binary U-Net (`256×256`), with pure OpenCV baselines when weights are absent.
