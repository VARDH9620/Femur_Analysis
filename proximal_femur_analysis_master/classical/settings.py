"""Classical-pipeline settings shim.

This module exposes the same flat-attribute configuration surface that the
original Proximal_Femur_Analysis ``config/settings.py`` provided, but it
reads its values from the *unified* YAML config (``configs/config.yaml``)
so the classical OpenCV pipeline and the MONAI deep-learning backbone
share a single source of truth.

The classical modules import ``from classical import settings`` and read
attributes such as ``settings.TARGET_SIZE`` or ``settings.YOLO_WEIGHTS``.
If the YAML config cannot be loaded (e.g. when running tests without the
project on sys.path), the Project A defaults embedded here are used, so
the classical modules remain fully functional in isolation.
"""
from __future__ import annotations

import os
from typing import Any, Dict

# Project root = directory containing train.py / configs/.
try:
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
except Exception:  # pragma: no cover
    PROJECT_ROOT = os.getcwd()

# --- dataset / model paths (default layout, may be overridden by YAML) -----
DATASET_DIR = os.path.join(PROJECT_ROOT, "dataset")
RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
PROCESSED_DIR = os.path.join(DATASET_DIR, "processed")
IMAGES_DIR = os.path.join(DATASET_DIR, "images")
LABELS_DIR = os.path.join(DATASET_DIR, "labels")
MASKS_DIR = os.path.join(DATASET_DIR, "masks")

MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
YOLO_PRETRAINED = os.path.join(MODELS_DIR, "yolov8n.pt")
YOLO_WEIGHTS = os.path.join(PROJECT_ROOT, "outputs", "checkpoints",
                            "best_detection.pt")
UNET_WEIGHTS = os.path.join(PROJECT_ROOT, "outputs", "checkpoints",
                             "best_segmentation.pth")

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
PREPROCESSED_DIR = os.path.join(OUTPUT_DIR, "preprocessed")
DETECTIONS_DIR = os.path.join(OUTPUT_DIR, "detections")
MASKS_OUT_DIR = os.path.join(OUTPUT_DIR, "masks")
ROIS_DIR = os.path.join(OUTPUT_DIR, "rois")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")
REPORTS_DIR = os.path.join(OUTPUT_DIR, "reports")
MEASUREMENTS_DIR = os.path.join(OUTPUT_DIR, "measurements")

# --- Laterality convention (documented) -------------------------------------
LATERALITY_CONVENTION = "patient_anatomical"
IMAGE_LEFT_IS_PATIENT = "Right"
IMAGE_RIGHT_IS_PATIENT = "Left"
YOLO_CLASS_NAMES = {0: "Left_Femur", 1: "Right_Femur"}

# --- Preprocessing (Module 1) ----------------------------------------------
TARGET_SIZE = (1024, 1024)          # (width, height)
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID_SIZE = (8, 8)
GAUSSIAN_KERNEL = (3, 3)

# --- Quality assessment ----------------------------------------------------
SHARPNESS_MIN_LAPLACIAN_VAR = 35.0
CONTRAST_MIN_STD = 25.0
OVEREXPOSURE_FRACTION_MAX = 0.05
UNDEREXPOSURE_FRACTION_MAX = 0.30

# --- Localisation (Module 2) -----------------------------------------------
YOLO_MODEL = "yolov8n.pt"
YOLO_EPOCHS = 100
YOLO_IMG_SIZE = 640
YOLO_BATCH = 8
YOLO_OPTIMIZER = "AdamW"
YOLO_LR0 = 0.001
YOLO_SEED = 42
YOLO_PATIENCE = 15
YOLO_CONF_THRESHOLD = 0.25
DETECTION_MIN_CONFIDENCE = 0.10
CLASSICAL_MIN_BONE_AREA_FRACTION = 0.004
CLASSICAL_MAX_COMPONENTS = 6

# --- Segmentation (Module 3) -----------------------------------------------
UNET_INPUT_SIZE = 256
UNET_NUM_CLASSES = 2
UNET_LR = 0.0001
UNET_BATCH = 8
UNET_EPOCHS = 100
UNET_SEED = 42
UNET_LOSS = "BCE + Dice"
SEG_PROB_THRESHOLD = 0.5
SEG_MIN_COMPONENT_AREA = 150

# --- ROI extraction (Module 4) ---------------------------------------------
HEAD_SEARCH_FRACTION = 0.55
NECK_BAND_THICKNESS_FRACTION = 0.10
TRABECULAR_EROSION_KERNEL = (5, 5)
CORTICAL_THRESHOLD_DELTA = 18

# --- Texture / structural analysis (Module 5) ------------------------------
GLCM_LEVELS = 32
GLCM_DISTANCES = [1]
GLCM_ANGLES = [0.0, 0.7853981633974483, 1.5707963267948966, 2.356194490192345]
LBP_P = 8
LBP_R = 1
LBP_METHOD = "uniform"
ENTROPY_LEVELS = 64
POROSITY_THRESHOLD_RULE = "otsu_within_trabecular_roi"
POROSITY_FIXED_THRESHOLD = 50
CANNY_LOW = 60
CANNY_HIGH = 150

SOFTWARE_VERSION = "1.0.0"
DISCLAIMER = ("Research-use image-analysis prototype. Not intended for "
              "clinical diagnosis. Measurements are in pixels or dimensionless "
              "ratios unless valid DICOM pixel spacing or a calibration marker "
              "is available. The porosity output is a radiographic proxy, not "
              "true 3D bone porosity.")


def _resolve_path(root: str, value: str) -> str:
    if os.path.isabs(value):
        return value
    return os.path.join(root, value)


def _apply_yaml_config() -> None:
    """Overlay values from the unified YAML config onto this module.

    Reads ``configs/config.yaml`` relative to the project root and mirrors
    the relevant sections onto the module-level constants defined above. Any
    failure (missing file, missing PyYAML, missing key) is silently ignored
    so the embedded defaults keep the classical pipeline runnable.
    """
    try:
        import yaml  # local import: YAML is a hard dep elsewhere
    except Exception:  # pragma: no cover
        return
    cfg_path = os.path.join(PROJECT_ROOT, "configs", "config.yaml")
    if not os.path.isfile(cfg_path):
        return
    try:
        with open(cfg_path, "r", encoding="utf-8") as fh:
            cfg: Dict[str, Any] = yaml.safe_load(fh) or {}
    except Exception:  # pragma: no cover
        return

    g = globals()
    paths = cfg.get("paths", {}) or {}
    if paths.get("data_root"):
        g["RAW_DIR"] = _resolve_path(PROJECT_ROOT, paths["data_root"])
    if paths.get("yolo_weights"):
        g["YOLO_WEIGHTS"] = _resolve_path(PROJECT_ROOT, paths["yolo_weights"])
    if paths.get("yolo_pretrained"):
        g["YOLO_PRETRAINED"] = _resolve_path(PROJECT_ROOT,
                                             paths["yolo_pretrained"])
    if paths.get("unet_classical_weights"):
        g["UNET_WEIGHTS"] = _resolve_path(PROJECT_ROOT,
                                           paths["unet_classical_weights"])
    if paths.get("classical_preprocessed_dir"):
        g["PREPROCESSED_DIR"] = _resolve_path(
            PROJECT_ROOT, paths["classical_preprocessed_dir"])
    if paths.get("classical_detections_dir"):
        g["DETECTIONS_DIR"] = _resolve_path(
            PROJECT_ROOT, paths["classical_detections_dir"])
    if paths.get("classical_masks_dir"):
        g["MASKS_OUT_DIR"] = _resolve_path(
            PROJECT_ROOT, paths["classical_masks_dir"])
    if paths.get("classical_rois_dir"):
        g["ROIS_DIR"] = _resolve_path(PROJECT_ROOT,
                                      paths["classical_rois_dir"])
    if paths.get("classical_figures_dir"):
        g["FIGURES_DIR"] = _resolve_path(PROJECT_ROOT,
                                         paths["classical_figures_dir"])
    if paths.get("classical_reports_dir"):
        g["REPORTS_DIR"] = _resolve_path(PROJECT_ROOT,
                                         paths["classical_reports_dir"])
    if paths.get("classical_measurements_dir"):
        g["MEASUREMENTS_DIR"] = _resolve_path(
            PROJECT_ROOT, paths["classical_measurements_dir"])

    pre = cfg.get("preprocess", {}) or {}
    if pre.get("target_size"):
        g["TARGET_SIZE"] = tuple(pre["target_size"])
    if pre.get("clahe_clip_limit") is not None:
        g["CLAHE_CLIP_LIMIT"] = float(pre["clahe_clip_limit"])
    if pre.get("clahe_tile_grid_size"):
        g["CLAHE_TILE_GRID_SIZE"] = tuple(pre["clahe_tile_grid_size"])
    if pre.get("gaussian_kernel"):
        g["GAUSSIAN_KERNEL"] = tuple(pre["gaussian_kernel"])

    qual = cfg.get("quality", {}) or {}
    if qual.get("sharpness_min_laplacian_var") is not None:
        g["SHARPNESS_MIN_LAPLACIAN_VAR"] = float(
            qual["sharpness_min_laplacian_var"])
    if qual.get("contrast_min_std") is not None:
        g["CONTRAST_MIN_STD"] = float(qual["contrast_min_std"])
    if qual.get("overexposure_fraction_max") is not None:
        g["OVEREXPOSURE_FRACTION_MAX"] = float(qual["overexposure_fraction_max"])
    if qual.get("underexposure_fraction_max") is not None:
        g["UNDEREXPOSURE_FRACTION_MAX"] = float(qual["underexposure_fraction_max"])

    lat = cfg.get("laterality", {}) or {}
    if lat.get("convention"):
        g["LATERALITY_CONVENTION"] = str(lat["convention"])
    if lat.get("image_left_is_patient"):
        g["IMAGE_LEFT_IS_PATIENT"] = str(lat["image_left_is_patient"])
    if lat.get("image_right_is_patient"):
        g["IMAGE_RIGHT_IS_PATIENT"] = str(lat["image_right_is_patient"])
    if lat.get("yolo_class_names"):
        g["YOLO_CLASS_NAMES"] = {int(k): str(v) for k, v in
                                 lat["yolo_class_names"].items()}

    loc = cfg.get("localization", {}) or {}
    if loc.get("yolo_conf_threshold") is not None:
        g["YOLO_CONF_THRESHOLD"] = float(loc["yolo_conf_threshold"])
    if loc.get("detection_min_confidence") is not None:
        g["DETECTION_MIN_CONFIDENCE"] = float(loc["detection_min_confidence"])
    if loc.get("classical_min_bone_area_fraction") is not None:
        g["CLASSICAL_MIN_BONE_AREA_FRACTION"] = float(
            loc["classical_min_bone_area_fraction"])
    if loc.get("classical_max_components") is not None:
        g["CLASSICAL_MAX_COMPONENTS"] = int(loc["classical_max_components"])

    seg = cfg.get("segmentation_classical", {}) or {}
    if seg.get("unet_input_size") is not None:
        g["UNET_INPUT_SIZE"] = int(seg["unet_input_size"])
    if seg.get("seg_prob_threshold") is not None:
        g["SEG_PROB_THRESHOLD"] = float(seg["seg_prob_threshold"])
    if seg.get("seg_min_component_area") is not None:
        g["SEG_MIN_COMPONENT_AREA"] = int(seg["seg_min_component_area"])

    roi = cfg.get("roi", {}) or {}
    if roi.get("head_search_fraction") is not None:
        g["HEAD_SEARCH_FRACTION"] = float(roi["head_search_fraction"])
    if roi.get("trabecular_erosion_kernel"):
        g["TRABECULAR_EROSION_KERNEL"] = tuple(roi["trabecular_erosion_kernel"])
    if roi.get("cortical_threshold_delta") is not None:
        g["CORTICAL_THRESHOLD_DELTA"] = int(roi["cortical_threshold_delta"])

    tex = cfg.get("texture", {}) or {}
    if tex.get("glcm_levels") is not None:
        g["GLCM_LEVELS"] = int(tex["glcm_levels"])
    if tex.get("lbp_p") is not None:
        g["LBP_P"] = int(tex["lbp_p"])
    if tex.get("lbp_r") is not None:
        g["LBP_R"] = int(tex["lbp_r"])
    if tex.get("lbp_method"):
        g["LBP_METHOD"] = str(tex["lbp_method"])
    if tex.get("entropy_levels") is not None:
        g["ENTROPY_LEVELS"] = int(tex["entropy_levels"])
    if tex.get("porosity_threshold_rule"):
        g["POROSITY_THRESHOLD_RULE"] = str(tex["porosity_threshold_rule"])
    if tex.get("porosity_fixed_threshold") is not None:
        g["POROSITY_FIXED_THRESHOLD"] = int(tex["porosity_fixed_threshold"])
    if tex.get("canny_low") is not None:
        g["CANNY_LOW"] = int(tex["canny_low"])
    if tex.get("canny_high") is not None:
        g["CANNY_HIGH"] = int(tex["canny_high"])

    soft = cfg.get("software", {}) or {}
    if soft.get("version"):
        g["SOFTWARE_VERSION"] = str(soft["version"])


def ensure_output_dirs():
    """Create all classical-pipeline output directories if missing."""
    for d in (PREPROCESSED_DIR, DETECTIONS_DIR, MASKS_OUT_DIR, ROIS_DIR,
              FIGURES_DIR, REPORTS_DIR, MEASUREMENTS_DIR):
        os.makedirs(d, exist_ok=True)


# Overlay the unified YAML config (best-effort) at import time.
_apply_yaml_config()
