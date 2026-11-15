"""Evaluation metrics for the executed demo (localisation, segmentation,
measurements). All metrics are computed against the phantom ground truth.
"""

import cv2
import numpy as np


def iou_boxes(box_a, box_b):
    """Intersection-over-union of two xyxy boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def iou_masks(mask_a, mask_b):
    a = mask_a > 0
    b = mask_b > 0
    inter = np.count_nonzero(a & b)
    union = np.count_nonzero(a | b)
    return inter / union if union else 0.0


def dice_masks(mask_a, mask_b):
    a, b = mask_a > 0, mask_b > 0
    inter = np.count_nonzero(a & b)
    card = np.count_nonzero(a) + np.count_nonzero(b)
    return 2 * inter / card if card else 0.0


def localisation_metrics(per_image):
    """per_image: list of dicts {side: {'gt_bbox', 'det_bbox', 'status'}}.
    Returns success rate, mean IoU (successful sides) and mean localisation
    error of the box centre (px)."""
    n_total, n_ok, ious, centre_errs = 0, 0, [], []
    for rec in per_image:
        for side in ("Left", "Right"):
            n_total += 1
            det, gt = rec.get(side, {}).get("det_bbox"), \
                rec.get(side, {}).get("gt_bbox")
            if det is None or gt is None:
                continue
            n_ok += 1
            ious.append(iou_boxes(det, gt))
            c_det = ((det[0] + det[2]) / 2.0, (det[1] + det[3]) / 2.0)
            c_gt = ((gt[0] + gt[2]) / 2.0, (gt[1] + gt[3]) / 2.0)
            centre_errs.append(float(np.hypot(c_det[0] - c_gt[0],
                                              c_det[1] - c_gt[1])))
    return {
        "sides_total": n_total,
        "sides_localised": n_ok,
        "success_rate": n_ok / n_total if n_total else 0.0,
        "mean_iou": float(np.mean(ious)) if ious else None,
        "mean_centre_error_px": float(np.mean(centre_errs))
        if centre_errs else None,
    }


def segmentation_metrics(per_side):
    """per_side: list of {'iou', 'dice'} for successfully segmented sides."""
    ious = [s["iou"] for s in per_side]
    dices = [s["dice"] for s in per_side]
    return {
        "n": len(per_side),
        "mean_iou": float(np.mean(ious)) if ious else None,
        "std_iou": float(np.std(ious)) if ious else None,
        "mean_dice": float(np.mean(dices)) if dices else None,
        "std_dice": float(np.std(dices)) if dices else None,
    }


def measurement_errors(per_side):
    """per_side: list of {'measured', 'gt'} with ground-truth head radius,
    neck width and NSA. Returns MAE / RMSE / bias per quantity (None where
    no overlapping successful pairs). Measured keys differ from GT keys,
    so both are mapped explicitly."""
    out = {}
    for m_key, g_key, label in (
            ("femoral_head_radius_px", "head_radius_eq_px", "head_radius"),
            ("femoral_neck_width_px", "neck_width_px", "neck_width"),
            ("neck_shaft_angle_deg", "neck_shaft_angle_deg",
             "neck_shaft_angle")):
        errs = [s["measured"][m_key] - s["gt"][g_key]
                for s in per_side
                if s["measured"].get(m_key) is not None and
                s["gt"].get(g_key) is not None]
        if errs:
            errs = np.array(errs, dtype=float)
            out[label] = {
                "n": int(errs.size),
                "mae": float(np.mean(np.abs(errs))),
                "rmse": float(np.sqrt(np.mean(errs ** 2))),
                "bias": float(np.mean(errs)),
            }
        else:
            out[label] = {"n": 0, "mae": None, "rmse": None, "bias": None}
    return out
