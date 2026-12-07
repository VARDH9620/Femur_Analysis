#!/usr/bin/env python3
"""
Classical Otsu / Adaptive Threshold + Contour Baseline Segmentation.

Extracted from:
``proximal_femur_analysis_master/classical/segmentation.py`` (ClassicalBaseline & refine_mask)
archived at ``_archive/proximal_femur_analysis_master/classical/segmentation.py``.
"""

import cv2
import numpy as np


def segment_baseline_threshold(
    img_gray: np.ndarray,
    method: str = "otsu",
    min_component_ratio: float = 0.002,
) -> np.ndarray:
    """
    Classical OpenCV threshold + morphology + connected-component segmentation baseline.

    Parameters
    ----------
    img_gray : np.ndarray
        2D grayscale radiograph (uint8 or convertible).
    method : str
        ``"otsu"`` (default) or ``"adaptive"``.
    min_component_ratio : float
        Minimum connected-component area fraction relative to total image area.

    Returns
    -------
    np.ndarray
        Binary bone segmentation mask ``uint8`` (0 or 255).
    """
    gray = img_gray if img_gray.ndim == 2 else cv2.cvtColor(img_gray, cv2.COLOR_BGR2GRAY)
    if gray.dtype != np.uint8:
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    h, w = gray.shape[:2]
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    if method == "adaptive":
        block_sz = max(15, int(min(h, w) * 0.08) | 1)
        binary = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block_sz, -5
        )
    elif method == "otsu":
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        raise ValueError(f"Unknown baseline method: {method}")

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k)

    n_comp, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    clean = np.zeros((h, w), dtype=np.uint8)
    if n_comp <= 1:
        return clean

    min_area = max(32, int(h * w * min_component_ratio))
    largest_idx = int(np.argmax(stats[1:, cv2.CC_STAT_AREA]) + 1)
    clean[labels == largest_idx] = 255
    for i in range(1, n_comp):
        if int(stats[i, cv2.CC_STAT_AREA]) >= min_area:
            clean[labels == i] = 255
    return clean
