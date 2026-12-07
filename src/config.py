#!/usr/bin/env python3
"""
Centralized Path and Runtime Configuration.

All paths are resolved relative to ``BASE_DIR`` (project root) with zero
hard-coded drive letters or OS-specific assumptions.
"""

from pathlib import Path
from typing import Optional


BASE_DIR: Path = Path(__file__).resolve().parent.parent
MODELS_DIR: Path = BASE_DIR / "models"
LEGACY_CHECKPOINTS_DIR: Path = (
    BASE_DIR / "proximal_femur_analysis_master" / "outputs" / "checkpoints"
)
DATA_PELVIS_V5: Path = (
    BASE_DIR / "proximal_femur_analysis_master" / "data" / "raw" / "pelvis_xray.v5i.coco"
)
DATA_XRAY_DIR: Path = BASE_DIR / "dataset" / "X-ray"
DATA_XRAY_IMAGES_DIR: Path = DATA_XRAY_DIR / "Xray_Images"
DATA_XRAY_EXCEL: Path = DATA_XRAY_DIR / "Xray.xlsx"
SAMPLE_IMAGES_DIR: Path = BASE_DIR / "sample_images"
OUTPUTS_DIR: Path = BASE_DIR / "outputs"
EVAL_DIR: Path = OUTPUTS_DIR / "evaluation"
STREAMLIT_CONFIG_PATH: Path = BASE_DIR / ".streamlit" / "config.toml"

MAX_INFER_IMAGE_SIDE: int = 2048
MAX_UPLOAD_MB: int = 25
DEFAULT_PIXEL_SPACING_MM: float = 0.175
RESEARCH_DISCLAIMER: str = (
    "RESEARCH VISUALIZATION TOOL ONLY: This prototype is intended strictly for "
    "research and educational radiographic analysis. It does NOT perform osteoporosis "
    "diagnosis, BMD estimation, or clinical triage. Radiographs are processed in "
    "memory only and are not stored or logged. Do not upload identifiable patient data."
)


def resolve_checkpoint(filename: str, legacy_fallback: Optional[str] = None) -> Path:
    """
    Resolve a model checkpoint from ``BASE_DIR / 'models'`` first, falling back to
    the local ``proximal_femur_analysis_master/outputs/checkpoints`` directory.
    """
    primary = MODELS_DIR / filename
    if primary.exists():
        return primary
    legacy = LEGACY_CHECKPOINTS_DIR / filename
    if legacy.exists():
        return legacy
    if legacy_fallback:
        alt = LEGACY_CHECKPOINTS_DIR / legacy_fallback
        if alt.exists():
            return alt
    return primary


BINARY_CKPT: Path = resolve_checkpoint("best_bone_v2.pt", "best_bone_model.pt")
PELVIS_CKPT: Path = resolve_checkpoint("best_pelvis_v2.pt", "best_pelvis_model.pt")
