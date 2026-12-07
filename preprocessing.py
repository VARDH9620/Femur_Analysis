#!/usr/bin/env python3
"""
Objective 1: Standardize and Enhance AP Hip Radiographs.

Provides ``preprocess_pipeline(img, ...)`` and modular helpers for:
1. Grayscale conversion (RGB, RGBA/BGRA, 16-bit, DICOM-derived arrays, MONOCHROME1).
2. Percentile intensity normalization (0.5 - 99.5 percentile clip -> uint8).
3. Near-uniform black/white border cropping.
4. Border text / L-R marker detection & ``cv2.inpaint`` masking (preserving unflagged pixels).
5. Aspect-ratio-preserving pad-resize with invertible coordinate mapping.
6. Metal implant suspicion detection inside the bone region.
7. Controlled CLAHE enhancement (clipLimit 1.0-4.0, tile 8x8) + optional bilateral denoise.
8. Quantitative quality gate (sharpness, contrast, exposure) with configurable thresholds.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np


QUALITY_CONFIG: Dict[str, float] = {
    "sharpness_min_laplacian_var": 35.0,
    "contrast_min_std": 25.0,
    "overexposure_max_pct": 5.0,
    "underexposure_max_pct": 35.0,
    "implant_min_bone_area_ratio": 0.015,
    "implant_min_img_area_ratio": 0.002,
}


def load_radiograph_input(
    source: Union[np.ndarray, str, Path],
    photometric_interpretation: Optional[str] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Load an image from disk (PNG/JPG/BMP/TIFF/DICOM) or accept an in-memory array.

    Parameters
    ----------
    source : np.ndarray | str | Path
        In-memory image array or filesystem path.
    photometric_interpretation : str | None
        Optional DICOM PhotometricInterpretation override (e.g. ``"MONOCHROME1"``).

    Returns
    -------
    tuple[np.ndarray, dict]
        Raw array and metadata dict (``source_format``, ``photometric_interpretation``,
        ``pixel_spacing_mm``).
    """
    meta: Dict[str, Any] = {
        "source_format": "array",
        "photometric_interpretation": photometric_interpretation,
        "pixel_spacing_mm": None,
    }

    if isinstance(source, np.ndarray):
        return source.copy(), meta

    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"Radiograph file not found: {path}")

    ext = path.suffix.lower()
    meta["source_format"] = ext.lstrip(".")

    if ext == ".dcm":
        import pydicom  # lazy import so non-DICOM usage has zero overhead

        ds = pydicom.dcmread(str(path))
        arr = ds.pixel_array.astype(np.float32)
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        arr = arr * slope + intercept

        pi = photometric_interpretation or str(
            getattr(ds, "PhotometricInterpretation", "MONOCHROME2")
        ).strip()
        meta["photometric_interpretation"] = pi

        wc = getattr(ds, "WindowCenter", None)
        ww = getattr(ds, "WindowWidth", None)
        if wc is not None and ww is not None:
            wc_f = float(np.atleast_1d(wc)[0])
            ww_f = float(np.atleast_1d(ww)[0])
            if ww_f > 0:
                arr = np.clip(arr, wc_f - ww_f / 2.0, wc_f + ww_f / 2.0)

        for attr in ("PixelSpacing", "ImagerPixelSpacing"):
            sp = getattr(ds, attr, None)
            if sp is not None and len(sp) >= 2:
                try:
                    meta["pixel_spacing_mm"] = float(sp[0])
                    break
                except (TypeError, ValueError):
                    pass
        return arr, meta

    arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise ValueError(f"Failed to decode radiograph image: {path}")
    return arr, meta


def convert_to_grayscale(
    img: np.ndarray,
    is_monochrome1: bool = False,
) -> np.ndarray:
    """
    Convert RGB/RGBA/BGR/16-bit/float/2D radiograph arrays to 2D grayscale.

    If ``is_monochrome1`` is True (white background, dark bone), intensities are
    inverted so bone remains radiopaque (bright).
    """
    arr = np.asarray(img)
    if arr.ndim == 2:
        gray = arr.copy()
    elif arr.ndim == 3:
        channels = arr.shape[2]
        if channels == 1:
            gray = arr[:, :, 0].copy()
        elif channels == 3:
            if arr.dtype in (np.uint8, np.uint16, np.float32):
                gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
            else:
                gray = (0.114 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.299 * arr[:, :, 2]).astype(np.float32)
        elif channels == 4:
            if arr.dtype in (np.uint8, np.uint16, np.float32):
                gray = cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)
            else:
                gray = (0.114 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.299 * arr[:, :, 2]).astype(np.float32)
        else:
            gray = np.mean(arr, axis=2).astype(np.float32)
    else:
        raise ValueError(f"Expected 2D or 3D image array, got shape {arr.shape}")

    if is_monochrome1:
        if gray.dtype == np.uint8:
            gray = (255 - gray).astype(np.uint8)
        else:
            g_min = float(np.min(gray))
            g_max = float(np.max(gray))
            gray = (g_max + g_min - gray.astype(np.float32)).astype(gray.dtype if np.issubdtype(gray.dtype, np.floating) else np.float32)

    return gray


def normalize_intensity(
    gray: np.ndarray,
    low_pct: float = 0.5,
    high_pct: float = 99.5,
) -> np.ndarray:
    """
    Percentile-clip a 2D grayscale array (default 0.5-99.5) and min-max scale to uint8 [0, 255].
    """
    arr = np.asarray(gray, dtype=np.float32)
    if arr.size == 0:
        raise ValueError("Cannot normalize an empty array")

    p_lo, p_hi = np.percentile(arr, [low_pct, high_pct])
    if p_hi <= p_lo:
        a_min, a_max = float(np.min(arr)), float(np.max(arr))
        if a_max <= a_min:
            return np.zeros(arr.shape, dtype=np.uint8)
        scaled = (arr - a_min) * 255.0 / (a_max - a_min)
        return np.clip(np.round(scaled), 0, 255).astype(np.uint8)

    clipped = np.clip(arr, p_lo, p_hi)
    c_min = float(np.min(clipped))
    c_max = float(np.max(clipped))
    if c_max <= c_min:
        return np.zeros(arr.shape, dtype=np.uint8)

    scaled = (clipped - c_min) * 255.0 / (c_max - c_min)
    return np.clip(np.round(scaled), 0, 255).astype(np.uint8)


def crop_uniform_borders(
    img_u8: np.ndarray,
    dark_thresh: int = 8,
    bright_thresh: int = 247,
    std_thresh: float = 4.0,
    min_keep_ratio: float = 0.5,
) -> Tuple[np.ndarray, Tuple[int, int, int, int], bool]:
    """
    Detect and crop near-uniform black or white scanner borders.

    Returns
    -------
    tuple[np.ndarray, tuple[int, int, int, int], bool]
        Cropped image, ``crop_box`` ``(x0, y0, x1, y1)``, and ``was_cropped`` flag.
    """
    h, w = img_u8.shape[:2]
    if h < 16 or w < 16:
        return img_u8.copy(), (0, 0, w, h), False

    row_mean = img_u8.mean(axis=1)
    row_std = img_u8.std(axis=1)
    col_mean = img_u8.mean(axis=0)
    col_std = img_u8.std(axis=0)

    def _is_uniform_line(mean_arr: np.ndarray, std_arr: np.ndarray) -> np.ndarray:
        uniform = std_arr <= std_thresh
        extreme = (mean_arr <= dark_thresh) | (mean_arr >= bright_thresh)
        return uniform & extreme

    row_border = _is_uniform_line(row_mean, row_std)
    col_border = _is_uniform_line(col_mean, col_std)

    y0 = 0
    while y0 < h - 1 and row_border[y0]:
        y0 += 1
    y1 = h
    while y1 > y0 + 1 and row_border[y1 - 1]:
        y1 -= 1

    x0 = 0
    while x0 < w - 1 and col_border[x0]:
        x0 += 1
    x1 = w
    while x1 > x0 + 1 and col_border[x1 - 1]:
        x1 -= 1

    # Safety guard: never crop away more than (1 - min_keep_ratio) of either dimension
    if (x1 - x0) < int(w * min_keep_ratio) or (y1 - y0) < int(h * min_keep_ratio):
        return img_u8.copy(), (0, 0, w, h), False

    was_cropped = (x0 > 0) or (y0 > 0) or (x1 < w) or (y1 < h)
    return img_u8[y0:y1, x0:x1].copy(), (int(x0), int(y0), int(x1), int(y1)), was_cropped


def mask_border_markers(
    img_u8: np.ndarray,
    border_margin_ratio: float = 0.18,
    min_area_px: int = 16,
    max_area_ratio: float = 0.015,
    intensity_quantile: float = 97.5,
    min_intensity: int = 215,
    inpaint_radius: int = 3,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    """
    Detect bright, small, high-contrast blobs near image borders (L/R markers, annotations)
    and inpaint ONLY those flagged pixels with ``cv2.inpaint``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, list[dict]]
        ``(inpainted_u8, marker_mask_u8, marker_records)`` where ``marker_mask_u8``
        is 255 on flagged pixels and 0 elsewhere. Unflagged pixels remain identical
        to ``img_u8``.
    """
    h, w = img_u8.shape[:2]
    img_area = float(h * w)
    thr = max(float(min_intensity), float(np.percentile(img_u8, intensity_quantile)))

    bright = (img_u8 >= thr).astype(np.uint8) * 255
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(bright, connectivity=8)

    marker_mask = np.zeros((h, w), dtype=np.uint8)
    records: List[Dict[str, Any]] = []

    margin_x = max(8, int(round(w * border_margin_ratio)))
    margin_y = max(8, int(round(h * border_margin_ratio)))

    for i in range(1, num_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area_px or area > int(img_area * max_area_ratio):
            continue

        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        cx, cy = float(centroids[i][0]), float(centroids[i][1])

        near_border = (
            (cx <= margin_x)
            or (cx >= w - margin_x)
            or (cy <= margin_y)
            or (cy >= h - margin_y)
        )
        if not near_border:
            continue

        # Local contrast check around the blob so bright cortical edge is not masked
        pad = max(4, int(max(bw, bh) * 0.5))
        rx0, ry0 = max(0, x - pad), max(0, y - pad)
        rx1, ry1 = min(w, x + bw + pad), min(h, y + bh + pad)
        patch = img_u8[ry0:ry1, rx0:rx1]
        patch_mask = labels[ry0:ry1, rx0:rx1] == i
        bg_vals = patch[~patch_mask]
        if bg_vals.size > 0:
            blob_mean = float(np.mean(patch[patch_mask]))
            bg_median = float(np.median(bg_vals))
            if (blob_mean - bg_median) < 40.0:
                continue

        marker_mask[labels == i] = 255
        aspect = max(bw, bh) / max(1.0, float(min(bw, bh)))
        if aspect > 8.0:
            continue
        side_pos = "image_left" if cx < w * 0.5 else "image_right"
        records.append({
            "bbox": [x, y, bw, bh],
            "area_px": area,
            "centroid": [round(cx, 2), round(cy, 2)],
            "position": side_pos,
        })

    if not np.any(marker_mask):
        return img_u8.copy(), marker_mask, []

    # Dilate mask slightly for clean inpainting, but guarantee unflagged pixels are untouched
    # by tracking the exact dilated mask as the flagged region.
    dilate_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    flagged_mask = cv2.dilate(marker_mask, dilate_k, iterations=1)
    inpainted_full = cv2.inpaint(img_u8, flagged_mask, inpaintRadius=inpaint_radius, flags=cv2.INPAINT_TELEA)

    out = img_u8.copy()
    out[flagged_mask > 0] = inpainted_full[flagged_mask > 0]
    return out, flagged_mask, records


def resize_with_padding(
    img_u8: np.ndarray,
    target_size: Tuple[int, int] = (512, 512),
    pad_value: int = 0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Resize ``img_u8`` to ``target_size`` (width, height) while preserving aspect ratio via padding.

    Returns
    -------
    tuple[np.ndarray, dict]
        Padded image and geometry dict with ``scale``, ``pad_x``, ``pad_y``,
        ``resized_w``, ``resized_h``, ``source_shape``, ``target_size``.
    """
    tw, th = int(target_size[0]), int(target_size[1])
    h, w = img_u8.shape[:2]
    scale = min(tw / float(w), th / float(h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(img_u8, (nw, nh), interpolation=interp)

    canvas = np.full((th, tw), pad_value, dtype=img_u8.dtype)
    pad_x = (tw - nw) // 2
    pad_y = (th - nh) // 2
    canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized

    geom = {
        "source_shape": (int(h), int(w)),
        "target_size": (tw, th),
        "scale": float(scale),
        "pad_x": int(pad_x),
        "pad_y": int(pad_y),
        "content_w": int(nw),
        "content_h": int(nh),
    }
    return canvas, geom


def map_mask_to_original(
    mask_resized: np.ndarray,
    geometry: Dict[str, Any],
) -> np.ndarray:
    """
    Map a mask from ``resized`` pad-space back to the original image coordinates.
    """
    orig_h, orig_w = geometry["orig_shape"]
    cx0, cy0, cx1, cy1 = geometry["crop_box"]
    crop_h, crop_w = cy1 - cy0, cx1 - cx0

    px, py = geometry["pad_x"], geometry["pad_y"]
    cw, ch = geometry["content_w"], geometry["content_h"]

    unpadded = mask_resized[py:py + ch, px:px + cw]
    restored_crop = cv2.resize(unpadded, (crop_w, crop_h), interpolation=cv2.INTER_NEAREST)

    full = np.zeros((orig_h, orig_w), dtype=mask_resized.dtype)
    full[cy0:cy1, cx0:cx1] = restored_crop
    return full


def detect_metal_implant(
    img_u8: np.ndarray,
    min_bone_area_ratio: float = QUALITY_CONFIG["implant_min_bone_area_ratio"],
    min_img_area_ratio: float = QUALITY_CONFIG["implant_min_img_area_ratio"],
) -> Dict[str, Any]:
    """
    Detect suspected metallic implants as large saturated regions (>99.8th percentile)
    inside the bone foreground.
    """
    h, w = img_u8.shape[:2]
    img_area = float(h * w)

    # Approximate bone region via Otsu threshold
    blurred = cv2.GaussianBlur(img_u8, (5, 5), 0)
    _, bone_bin = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k_bone = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    bone_bin = cv2.morphologyEx(bone_bin, cv2.MORPH_CLOSE, k_bone)
    bone_mask = bone_bin > 0
    bone_area = max(1.0, float(np.count_nonzero(bone_mask)))

    p998 = float(np.percentile(img_u8, 99.8))
    # When a large implant saturates >0.2% of pixels, p998 hits 255; keep saturated >=252 threshold
    sat_thresh = min(252.0, p998) if p998 >= 250.0 else max(240.0, p998)

    sat_mask = ((img_u8.astype(np.float32) >= sat_thresh) & bone_mask).astype(np.uint8) * 255
    k_imp = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    sat_mask = cv2.morphologyEx(sat_mask, cv2.MORPH_OPEN, k_imp)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(sat_mask, connectivity=8)
    clean_mask = np.zeros((h, w), dtype=np.uint8)
    min_comp_px = max(25, int(min(bone_area * min_bone_area_ratio, img_area * min_img_area_ratio)))

    for i in range(1, num_labels):
        if int(stats[i, cv2.CC_STAT_AREA]) >= min_comp_px:
            clean_mask[labels == i] = 255

    implant_px = int(np.count_nonzero(clean_mask))
    implant_area_pct = (implant_px / bone_area) * 100.0
    implant_img_pct = (implant_px / img_area) * 100.0
    suspected = (
        (implant_px / bone_area) >= min_bone_area_ratio
        and (implant_px / img_area) >= min_img_area_ratio
    )

    return {
        "implant_suspected": bool(suspected),
        "implant_area_pct": round(float(implant_area_pct), 3),
        "implant_img_area_pct": round(float(implant_img_pct), 3),
        "implant_mask": clean_mask,
        "p998_intensity": round(p998, 2),
    }


def apply_controlled_clahe(
    img_u8: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
    use_bilateral: bool = True,
    content_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Apply optional edge-preserving bilateral denoising followed by controlled CLAHE
    (``clip_limit`` validated within [1.0, 4.0]).
    """
    if not (1.0 <= float(clip_limit) <= 4.0):
        raise ValueError(f"clip_limit must be in [1.0, 4.0], got {clip_limit}")
    if len(tile_grid_size) != 2 or tile_grid_size[0] < 1 or tile_grid_size[1] < 1:
        raise ValueError(f"Invalid tile_grid_size: {tile_grid_size}")

    work = img_u8.copy()
    if use_bilateral:
        work = cv2.bilateralFilter(work, d=5, sigmaColor=25, sigmaSpace=25)

    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit),
        tileGridSize=(int(tile_grid_size[0]), int(tile_grid_size[1])),
    )
    enhanced = clahe.apply(work)
    if content_mask is not None:
        enhanced[content_mask == 0] = 0
    return enhanced


def evaluate_quality_gate(
    img_u8: np.ndarray,
    config: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """
    Compute sharpness (Laplacian variance), contrast (std dev), and exposure metrics
    with PASS/WARN flags driven by ``QUALITY_CONFIG``.
    """
    cfg = {**QUALITY_CONFIG, **(config or {})}
    sharpness = float(cv2.Laplacian(img_u8, cv2.CV_64F).var())
    contrast = float(np.std(img_u8))
    over_pct = float(np.count_nonzero(img_u8 >= 250) / max(1, img_u8.size) * 100.0)
    under_pct = float(np.count_nonzero(img_u8 <= 5) / max(1, img_u8.size) * 100.0)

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


def render_preprocessing_comparison(
    original: np.ndarray,
    enhanced: np.ndarray,
    artefact_report: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """
    Create a side-by-side BGR visual comparison of ``original`` vs ``enhanced``.
    """
    orig_gray = convert_to_grayscale(original)
    orig_u8 = normalize_intensity(orig_gray) if orig_gray.dtype != np.uint8 else orig_gray

    oh, ow = orig_u8.shape[:2]
    eh, ew = enhanced.shape[:2]
    if (oh, ow) != (eh, ew):
        orig_disp = resize_with_padding(orig_u8, target_size=(ew, eh))[0]
    else:
        orig_disp = orig_u8

    left_bgr = cv2.cvtColor(orig_disp, cv2.COLOR_GRAY2BGR)
    right_bgr = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

    # Optionally annotate marker/implant detections on the right panel copy if requested
    if artefact_report is not None:
        m_mask = artefact_report.get("marker_mask_resized")
        if m_mask is not None and m_mask.shape == (eh, ew) and np.any(m_mask):
            right_bgr[m_mask > 0] = (0, 215, 255)  # amber highlight for inpainted markers

    cv2.putText(left_bgr, "Original", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(right_bgr, "Preprocessed (CLAHE)", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 180), 2, cv2.LINE_AA)
    return np.hstack([left_bgr, right_bgr])


def preprocess_pipeline(
    img: Union[np.ndarray, str, Path],
    target_size: Tuple[int, int] = (512, 512),
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
    use_bilateral: bool = True,
    photometric_interpretation: Optional[str] = None,
    quality_config: Optional[Dict[str, float]] = None,
    crop_borders: bool = True,
    inpaint_markers: bool = True,
) -> Dict[str, Any]:
    """
    Standardize and enhance an AP hip/pelvis radiograph while preserving bone structure.

    Parameters
    ----------
    img : np.ndarray | str | Path
        Input radiograph array (2D/RGB/RGBA/16-bit/float) or path (PNG/JPG/BMP/DICOM).
    target_size : tuple[int, int]
        Output ``(width, height)`` for aspect-preserving pad-resize.
    clip_limit : float
        CLAHE contrast clip limit in ``[1.0, 4.0]``.
    tile_grid_size : tuple[int, int]
        CLAHE tile grid size (default ``(8, 8)``).
    use_bilateral : bool
        Whether to apply edge-preserving bilateral denoising before CLAHE.
    photometric_interpretation : str | None
        Explicit photometric interpretation (set ``"MONOCHROME1"`` to invert).
    quality_config : dict | None
        Optional threshold overrides for the quality gate.
    crop_borders : bool
        Whether to crop near-uniform black/white scanner borders.
    inpaint_markers : bool
        Whether to detect and ``cv2.inpaint`` small bright border markers/annotations.

    Returns
    -------
    dict
        Dictionary containing ``original``, ``gray``, ``normalized``, ``resized``,
        ``enhanced``, and ``artefact_report``.
    """
    raw, load_meta = load_radiograph_input(img, photometric_interpretation=photometric_interpretation)
    pi = load_meta.get("photometric_interpretation") or ""
    is_mono1 = pi.upper() == "MONOCHROME1"

    gray = convert_to_grayscale(raw, is_monochrome1=is_mono1)
    normalized = normalize_intensity(gray, low_pct=0.5, high_pct=99.5)

    orig_h, orig_w = normalized.shape[:2]

    # 4a. Border cropping
    if crop_borders:
        cropped, crop_box, was_cropped = crop_uniform_borders(normalized)
    else:
        cropped, crop_box, was_cropped = normalized.copy(), (0, 0, orig_w, orig_h), False

    # 4b. Text / L-R border marker masking
    if inpaint_markers:
        cleaned, marker_mask_crop, marker_records = mask_border_markers(cropped)
    else:
        cleaned = cropped.copy()
        marker_mask_crop = np.zeros_like(cropped)
        marker_records = []

    # 4c. Metal implant detection inside bone foreground (on cleaned/cropped image)
    implant_info = detect_metal_implant(
        cleaned,
        min_bone_area_ratio=(quality_config or {}).get(
            "implant_min_bone_area_ratio", QUALITY_CONFIG["implant_min_bone_area_ratio"]
        ),
        min_img_area_ratio=(quality_config or {}).get(
            "implant_min_img_area_ratio", QUALITY_CONFIG["implant_min_img_area_ratio"]
        ),
    )

    # 3. Aspect-preserving pad-resize
    resized, resize_geom = resize_with_padding(cleaned, target_size=target_size, pad_value=0)
    content_mask = np.zeros_like(resized, dtype=np.uint8)
    px, py = resize_geom["pad_x"], resize_geom["pad_y"]
    cw, ch = resize_geom["content_w"], resize_geom["content_h"]
    content_mask[py:py + ch, px:px + cw] = 255

    # Map marker & implant masks into resized frame for optional visualization
    marker_mask_resized, _ = resize_with_padding(marker_mask_crop, target_size=target_size, pad_value=0)
    implant_mask_resized, _ = resize_with_padding(implant_info["implant_mask"], target_size=target_size, pad_value=0)

    geometry = {
        "orig_shape": (int(orig_h), int(orig_w)),
        "crop_box": crop_box,
        "was_cropped": bool(was_cropped),
        **resize_geom,
    }

    # 5. Controlled CLAHE + optional bilateral denoise
    enhanced = apply_controlled_clahe(
        resized,
        clip_limit=clip_limit,
        tile_grid_size=tile_grid_size,
        use_bilateral=use_bilateral,
        content_mask=content_mask,
    )

    # 6. Quality gate (evaluate on cleaned radiograph before zero-padding so padding doesn't skew exposure)
    quality = evaluate_quality_gate(cleaned, config=quality_config)

    # Map marker boxes back to original normalized coordinates
    cx0, cy0, _, _ = crop_box
    marker_boxes_orig = [
        [r["bbox"][0] + cx0, r["bbox"][1] + cy0, r["bbox"][2], r["bbox"][3]]
        for r in marker_records
    ]

    artefact_report: Dict[str, Any] = {
        "source_format": load_meta["source_format"],
        "photometric_interpretation": pi or "MONOCHROME2",
        "inverted_monochrome1": bool(is_mono1),
        "pixel_spacing_mm": load_meta["pixel_spacing_mm"],
        "geometry": geometry,
        "border_cropped": bool(was_cropped),
        "crop_box": crop_box,
        "markers_detected": len(marker_records),
        "marker_boxes": marker_boxes_orig,
        "marker_records": marker_records,
        "marker_mask": marker_mask_crop,
        "marker_mask_resized": marker_mask_resized,
        "implant_suspected": implant_info["implant_suspected"],
        "implant_area_pct": implant_info["implant_area_pct"],
        "implant_mask": implant_info["implant_mask"],
        "implant_mask_resized": implant_mask_resized,
        "quality": quality,
        "clahe_clip_limit": float(clip_limit),
        "clahe_tile_grid_size": tuple(tile_grid_size),
        "bilateral_applied": bool(use_bilateral),
    }

    return {
        "original": raw,
        "gray": gray,
        "normalized": normalized,
        "resized": resized,
        "enhanced": enhanced,
        "artefact_report": artefact_report,
    }
