#!/usr/bin/env python3
"""
Classical Threshold / Contour Baseline Segmentation (OpenCV / NumPy Only).

Extracted & extended from:
``proximal_femur_analysis_master/classical/segmentation.py`` (ClassicalBaseline & refine_mask)
archived at ``_archive/proximal_femur_analysis_master/classical/segmentation.py``.
"""

from typing import Dict

import cv2
import numpy as np

from medical_engine import preprocess_radiograph


def _ensure_uint8_gray(img_gray: np.ndarray) -> np.ndarray:
    """Convert an input array to 2D uint8 grayscale."""
    gray = img_gray if img_gray.ndim == 2 else cv2.cvtColor(img_gray, cv2.COLOR_BGR2GRAY)
    if gray.dtype != np.uint8:
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return gray


def _fill_internal_holes(binary_u8: np.ndarray) -> np.ndarray:
    """Fill enclosed holes inside a binary mask using external contour hierarchy."""
    cnts, hier = cv2.findContours(binary_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(binary_u8)
    if hier is not None:
        for cnt, h_info in zip(cnts, hier[0]):
            if h_info[3] == -1:
                cv2.drawContours(filled, [cnt], -1, 255, -1)
    return filled


def baseline_bone_mask(
    img_gray: np.ndarray,
    min_component_ratio: float = 0.004,
    otsu_min_coverage: float = 0.05,
    otsu_max_coverage: float = 0.80,
) -> np.ndarray:
    """
    Classical non-learned bone segmentation baseline:
    1. Pipeline CLAHE preprocessing (``preprocess_radiograph``).
    2. Otsu thresholding with automatic adaptive-threshold fallback when Otsu
       yields < 5% or > 80% foreground coverage.
    3. Morphological open/close.
    4. Internal hole filling.
    5. Largest-component area filtering.
    6. Gaussian contour smoothing.

    Returns a binary ``uint8`` mask with values in ``{0, 255}``.
    """
    gray = _ensure_uint8_gray(img_gray)
    h, w = gray.shape[:2]
    img_area = float(h * w)

    enhanced = preprocess_radiograph(gray)
    blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)

    _, otsu_bin = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    coverage = float(np.count_nonzero(otsu_bin)) / max(1.0, img_area)

    if coverage < otsu_min_coverage or coverage > otsu_max_coverage:
        block_sz = max(15, int(min(h, w) * 0.08) | 1)
        binary = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block_sz, -4
        )
    else:
        binary = otsu_bin

    k_sz = max(5, int(min(h, w) * 0.008) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    binary = _fill_internal_holes(binary)

    n_comp, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    kept = np.zeros((h, w), dtype=np.uint8)
    if n_comp <= 1:
        return kept

    areas = stats[1:, cv2.CC_STAT_AREA]
    largest_idx = int(np.argmax(areas) + 1)
    largest_area = float(stats[largest_idx, cv2.CC_STAT_AREA])
    min_area = max(32.0, img_area * min_component_ratio, largest_area * 0.04)

    kept[labels == largest_idx] = 255
    for i in range(1, n_comp):
        if float(stats[i, cv2.CC_STAT_AREA]) >= min_area:
            kept[labels == i] = 255

    # Gaussian contour smoothing
    k_blur = max(5, int(min(h, w) * 0.008) | 1)
    smoothed = cv2.GaussianBlur(kept.astype(np.float32) / 255.0, (k_blur, k_blur), 1.0)
    out = (smoothed >= 0.5).astype(np.uint8) * 255
    return out


def baseline_femur_masks(img_gray: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Classical Otsu + AP hemilateral coordinate-rule left/right femur baseline:
    - Patient ``Right`` on image left (``x < 0.55 * W``).
    - Patient ``Left`` on image right (``x > 0.45 * W``).

    Returns ``{"Right": uint8_mask, "Left": uint8_mask}`` with values ``{0, 255}``.
    """
    gray = _ensure_uint8_gray(img_gray)
    h, w = gray.shape[:2]
    bone_mask = baseline_bone_mask(gray)

    # Separate hemilateral regions using AP convention
    specs = [
        ("Right", 0, int(round(w * 0.55)), int(round(w * 0.50))),
        ("Left", int(round(w * 0.45)), w, int(round(w * 0.50))),
    ]
    out: Dict[str, np.ndarray] = {}

    for side, min_x, max_x, mid_x in specs:
        hemi = bone_mask.copy()
        hemi[:, :min_x] = 0
        hemi[:, max_x:] = 0

        # Suppress superior pelvic-wing zone when selecting the femur seed if lower femur exists
        n_comp, labels, stats, centroids = cv2.connectedComponentsWithStats(hemi, connectivity=8)
        side_mask = np.zeros((h, w), dtype=np.uint8)
        if n_comp > 1:
            # Prefer large component whose centroid lies in the lateral inferior/mid proximal femur zone
            best_idx = None
            best_score = -1.0
            for i in range(1, n_comp):
                area = float(stats[i, cv2.CC_STAT_AREA])
                if area < h * w * 0.002:
                    continue
                cx, cy = float(centroids[i][0]), float(centroids[i][1])
                if side == "Right" and cx > mid_x * 1.08:
                    continue
                if side == "Left" and cx < mid_x * 0.92:
                    continue
                # Weight lower-half components higher (proximal femur sits below iliac crest)
                vert_weight = 1.4 if cy >= 0.35 * h else 0.7
                score = area * vert_weight
                if score > best_score:
                    best_score = score
                    best_idx = i
            if best_idx is not None:
                side_mask[labels == best_idx] = 255
        out[side] = side_mask

    return out


def segment_baseline_threshold(
    img_gray: np.ndarray,
    method: str = "otsu",
    min_component_ratio: float = 0.002,
) -> np.ndarray:
    """
    Backwards-compatible wrapper around ``baseline_bone_mask`` (supports ``"otsu"``
    and ``"adaptive"``).
    """
    if method == "otsu":
        return baseline_bone_mask(img_gray, min_component_ratio=min_component_ratio)
    if method == "adaptive":
        gray = _ensure_uint8_gray(img_gray)
        h, w = gray.shape[:2]
        blurred = cv2.GaussianBlur(preprocess_radiograph(gray), (5, 5), 0)
        block_sz = max(15, int(min(h, w) * 0.08) | 1)
        binary = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block_sz, -4
        )
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k)
        return _fill_internal_holes(binary)
    raise ValueError(f"Unknown baseline method: {method}")
