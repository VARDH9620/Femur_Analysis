#!/usr/bin/env python3
"""
Pure Segmentation Evaluation Metrics (Dice, IoU, Precision, Recall, HD95).

Implements exact edge-case handling:
- Empty prediction & empty ground truth -> NaN (excluded from means, never 1.0).
- Absent in GT but predicted -> 0.0 and flagged as false-positive-only.
- Present in GT but not predicted -> 0.0.
- Background (class 0) excluded from per-class tables and means.
"""

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from src.classes import CLASS_NAMES, NUM_CLASSES


def _validate_mask_pair(
    pred: np.ndarray,
    gt: np.ndarray,
    allowed_max: Optional[int] = None,
    binary_only: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Validate mask shapes, integer dtypes, and label value ranges."""
    if not isinstance(pred, np.ndarray) or not isinstance(gt, np.ndarray):
        raise TypeError("pred and gt must be numpy.ndarray instances.")
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} != gt {gt.shape}.")
    if pred.ndim != 2:
        raise ValueError(f"Masks must be 2D (H, W), got {pred.ndim}D shape {pred.shape}.")
    if not np.issubdtype(pred.dtype, np.integer):
        raise TypeError(f"pred must have an integer dtype, got {pred.dtype}.")
    if not np.issubdtype(gt.dtype, np.integer):
        raise TypeError(f"gt must have an integer dtype, got {gt.dtype}.")

    if binary_only:
        for name, arr in (("pred", pred), ("gt", gt)):
            valid = (arr == 0) | (arr == 1) | (arr == 255)
            if not bool(np.all(valid)):
                bad = np.unique(arr[~valid])[:5].tolist()
                raise ValueError(
                    f"{name} binary mask contains values outside {{0, 1, 255}}: {bad}"
                )
    elif allowed_max is not None:
        for name, arr in (("pred", pred), ("gt", gt)):
            amin = int(arr.min()) if arr.size > 0 else 0
            amax = int(arr.max()) if arr.size > 0 else 0
            if amin < 0 or amax > allowed_max:
                raise ValueError(
                    f"{name} label values [{amin}, {amax}] outside valid range [0, {allowed_max}]."
                )

    return pred, gt


def dice_iou(pred: np.ndarray, gt: np.ndarray) -> Tuple[float, float]:
    """
    Compute binary Dice Similarity Coefficient and Intersection over Union.

    Exact definitions:
    - ``Dice = 2 * |P ∩ G| / (|P| + |G|)``
    - ``IoU  = |P ∩ G| / |P ∪ G|``
    - If both ``P`` and ``G`` are empty, returns ``(nan, nan)``.
    - If only one of ``P`` or ``G`` is empty, returns ``(0.0, 0.0)``.
    """
    _validate_mask_pair(pred, gt, binary_only=True)
    p = pred > 0
    g = gt > 0

    p_sum = int(np.count_nonzero(p))
    g_sum = int(np.count_nonzero(g))
    if p_sum == 0 and g_sum == 0:
        return float("nan"), float("nan")
    if p_sum == 0 or g_sum == 0:
        return 0.0, 0.0

    inter = int(np.count_nonzero(p & g))
    union = int(np.count_nonzero(p | g))
    eps = 1e-12
    dice = (2.0 * inter) / (p_sum + g_sum + eps)
    iou = inter / (union + eps)
    return float(dice), float(iou)


def _extract_surface_pixels(mask_bool: np.ndarray) -> np.ndarray:
    """Extract 4-connected boundary pixels of a boolean 2D mask."""
    if not np.any(mask_bool):
        return mask_bool
    eroded = ndi.binary_erosion(mask_bool, structure=np.ones((3, 3), dtype=bool), border_value=0)
    surface = mask_bool ^ eroded
    return surface if np.any(surface) else mask_bool


def binary_classification_and_hd95(
    pred: np.ndarray,
    gt: np.ndarray,
    pixel_spacing_mm: float = 0.175,
    compute_hd95: bool = True,
) -> Dict[str, float]:
    """
    Compute binary Dice, IoU, pixel precision, recall, and optional 95th-percentile
    Hausdorff distance (HD95 in px and mm) using ``scipy.ndimage.distance_transform_edt``.
    """
    _validate_mask_pair(pred, gt, binary_only=True)
    dice, iou = dice_iou(pred, gt)

    p = pred > 0
    g = gt > 0
    tp = int(np.count_nonzero(p & g))
    fp = int(np.count_nonzero(p & ~g))
    fn = int(np.count_nonzero(~p & g))

    if (tp + fp) == 0 and (tp + fn) == 0:
        precision = float("nan")
        recall = float("nan")
    else:
        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0

    hd95_px = float("nan")
    hd95_mm = float("nan")
    if compute_hd95 and (tp + fp) > 0 and (tp + fn) > 0:
        p_surf = _extract_surface_pixels(p)
        g_surf = _extract_surface_pixels(g)
        dt_g = ndi.distance_transform_edt(~g_surf)
        dt_p = ndi.distance_transform_edt(~p_surf)
        dists = np.concatenate([dt_g[p_surf], dt_p[g_surf]])
        if dists.size > 0:
            hd95_px = float(np.percentile(dists, 95))
            hd95_mm = float(hd95_px * float(pixel_spacing_mm))

    return {
        "dice": dice,
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "hd95_px": hd95_px,
        "hd95_mm": hd95_mm,
        "tp_pixels": float(tp),
        "fp_pixels": float(fp),
        "fn_pixels": float(fn),
    }


def per_class_metrics(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    num_classes: int = NUM_CLASSES,
    class_names: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """
    Compute per-class Dice and IoU for classes ``1 .. num_classes - 1`` (excluding background 0).

    Returns a DataFrame with columns:
    ``class_id, class_name, dice, iou, gt_pixels, pred_pixels, present_in_gt, false_positive_only``.
    """
    if num_classes < 2:
        raise ValueError(f"num_classes must be >= 2, got {num_classes}.")
    _validate_mask_pair(pred_mask, gt_mask, allowed_max=num_classes - 1, binary_only=False)

    names = list(class_names) if class_names is not None else list(CLASS_NAMES)
    rows = []
    for cid in range(1, num_classes):
        cname = names[cid] if cid < len(names) else f"Class_{cid}"
        p_bin = (pred_mask == cid).astype(np.uint8)
        g_bin = (gt_mask == cid).astype(np.uint8)
        gt_px = int(np.count_nonzero(g_bin))
        pred_px = int(np.count_nonzero(p_bin))

        dice, iou = dice_iou(p_bin, g_bin)
        rows.append({
            "class_id": int(cid),
            "class_name": cname,
            "dice": dice,
            "iou": iou,
            "gt_pixels": gt_px,
            "pred_pixels": pred_px,
            "present_in_gt": bool(gt_px > 0),
            "false_positive_only": bool(gt_px == 0 and pred_px > 0),
        })

    return pd.DataFrame(rows)


def mean_metrics_excluding_nan(df: pd.DataFrame) -> Tuple[float, float]:
    """
    Return ``(mean_dice, mean_iou)`` across rows in ``df``, excluding NaN entries.
    """
    if df.empty:
        return float("nan"), float("nan")
    d_vals = df["dice"].dropna()
    i_vals = df["iou"].dropna()
    mean_d = float(d_vals.mean()) if not d_vals.empty else float("nan")
    mean_i = float(i_vals.mean()) if not i_vals.empty else float("nan")
    return mean_d, mean_i
