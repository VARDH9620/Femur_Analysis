#!/usr/bin/env python3
"""
Radiograph Image Quality Gate (Sharpness, Contrast, Exposure Thresholds).

Extracted from:
``proximal_femur_analysis_master/classical/quality_assessment.py`` and
``proximal_femur_analysis_master/classical/settings.py``
archived under ``_archive/proximal_femur_analysis_master/classical/``.
"""

from typing import Any, Dict, List, Optional

import cv2
import numpy as np


QUALITY_CONFIG: Dict[str, float] = {
    "sharpness_min_laplacian_var": 35.0,
    "contrast_min_std": 25.0,
    "overexposure_max_pct": 5.0,
    "underexposure_max_pct": 35.0,
    "implant_min_bone_area_ratio": 0.010,
    "implant_min_img_area_ratio": 0.002,
}


def evaluate_quality_gate(
    img_u8: np.ndarray,
    config: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """
    Compute sharpness (Laplacian variance), contrast (std dev), and exposure metrics
    with PASS/WARN flags driven by ``QUALITY_CONFIG``.
    """
    cfg = {**QUALITY_CONFIG, **(config or {})}
    gray = img_u8 if img_u8.ndim == 2 else cv2.cvtColor(img_u8, cv2.COLOR_BGR2GRAY)

    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    contrast = float(np.std(gray))
    over_pct = float(np.count_nonzero(gray >= 250) / max(1, gray.size) * 100.0)
    under_pct = float(np.count_nonzero(gray <= 5) / max(1, gray.size) * 100.0)

    checks = {
        "sharpness": "PASS" if sharpness >= cfg["sharpness_min_laplacian_var"] else "WARN",
        "contrast": "PASS" if contrast >= cfg["contrast_min_std"] else "WARN",
        "overexposure": "PASS" if over_pct <= cfg["overexposure_max_pct"] else "WARN",
        "underexposure": "PASS" if under_pct <= cfg["underexposure_max_pct"] else "WARN",
    }
    warnings: List[str] = []
    if checks["sharpness"] == "WARN":
        warnings.append(
            f"Low image sharpness (Laplacian var={sharpness:.1f} < {cfg['sharpness_min_laplacian_var']:.1f})."
        )
    if checks["contrast"] == "WARN":
        warnings.append(
            f"Low radiographic contrast (std={contrast:.1f} < {cfg['contrast_min_std']:.1f})."
        )
    if checks["overexposure"] == "WARN":
        warnings.append(
            f"Overexposure detected ({over_pct:.1f}% saturated pixels > {cfg['overexposure_max_pct']:.1f}%)."
        )
    if checks["underexposure"] == "WARN":
        warnings.append(
            f"Underexposure / excessive dark border ({under_pct:.1f}% dark pixels > {cfg['underexposure_max_pct']:.1f}%)."
        )

    return {
        "sharpness_laplacian_var": round(sharpness, 2),
        "contrast_std": round(contrast, 2),
        "overexposure_pct": round(over_pct, 2),
        "underexposure_pct": round(under_pct, 2),
        "checks": checks,
        "overall_status": "PASS" if not warnings else "WARN",
        "warnings": warnings,
        "thresholds": dict(cfg),
    }
