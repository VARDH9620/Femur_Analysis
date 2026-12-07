#!/usr/bin/env python3
"""
Objective 2: Automatically Identify and Separate Left and Right Proximal Femora.

Combines:
1. Primary segmentation-driven localisation using multi-class pelvic predictions
   (classes 3/4 Femur, 5/6 GreaterTrochanter, 11/12 LesserTrochanter) and
   AP coordinate convention (patient RIGHT on image LEFT; patient LEFT on image RIGHT).
2. Independent localisation cross-check: YOLOv8 bounding-box detector if weights
   exist and ``ultralytics`` is available, otherwise an intensity/connected-component
   anatomical fallback.
3. L/R border-marker verification against Objective 1 ``artefact_report`` with
   mismatch warnings.
4. Graceful unilateral / missing-femur handling without crashing.
5. Ground-truth centroid derivation from ``*_gtmask19.png`` and error metrics (px, mm).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


# Class groups from medical_engine.CLASS_NAMES
RIGHT_FEMUR_CLASSES = (4, 6, 12)  # FemurR, GreaterTrochanterR, LesserTrochanterR
LEFT_FEMUR_CLASSES = (3, 5, 11)   # FemurL, GreaterTrochanterL, LesserTrochanterL


def _bbox_iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    """Compute IoU between two ``(x0, y0, x1, y1)`` bounding boxes."""
    ax0, ay0, ax1, ay1 = box_a
    bx0, by0, bx1, by1 = box_b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = float((ix1 - ix0) * (iy1 - iy0))
    area_a = max(0.0, float((ax1 - ax0) * (ay1 - ay0)))
    area_b = max(0.0, float((bx1 - bx0) * (by1 - by0)))
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _extract_side_from_multimask(
    multi_mask: np.ndarray,
    side: str,
    min_area_ratio: float = 0.0015,
) -> Optional[Dict[str, Any]]:
    """
    Extract bounding box and centroid for one patient side from 19-class segmentation.

    AP convention:
    - Patient Right -> image left (x < 0.55 * w), classes {4, 6, 12}
    - Patient Left  -> image right (x > 0.45 * w), classes {3, 5, 11}
    """
    h, w = multi_mask.shape[:2]
    if side == "Right":
        class_ids = RIGHT_FEMUR_CLASSES
        min_x, max_x = 0, int(w * 0.55)
    else:
        class_ids = LEFT_FEMUR_CLASSES
        min_x, max_x = int(w * 0.45), w

    hemi = np.isin(multi_mask, class_ids).astype(np.uint8)
    hemi[:, :min_x] = 0
    hemi[:, max_x:] = 0

    n_comp, labels, stats, centroids = cv2.connectedComponentsWithStats(hemi, connectivity=8)
    if n_comp <= 1:
        return None

    largest_idx = int(np.argmax(stats[1:, cv2.CC_STAT_AREA]) + 1)
    prim_area = int(stats[largest_idx, cv2.CC_STAT_AREA])
    if prim_area < int(h * w * min_area_ratio):
        return None

    px = int(stats[largest_idx, cv2.CC_STAT_LEFT])
    py = int(stats[largest_idx, cv2.CC_STAT_TOP])
    pw = int(stats[largest_idx, cv2.CC_STAT_WIDTH])
    ph = int(stats[largest_idx, cv2.CC_STAT_HEIGHT])

    # Include adjacent trochanteric components belonging to the same proximal femur
    local_mask = np.zeros_like(hemi)
    for i in range(1, n_comp):
        area_i = int(stats[i, cv2.CC_STAT_AREA])
        if area_i >= prim_area * 0.04:
            cx_i, cy_i = int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP])
            if abs(cx_i - px) < pw + int(w * 0.1) and abs(cy_i - py) < ph + int(h * 0.1):
                local_mask[labels == i] = 1

    ys, xs = np.nonzero(local_mask)
    if ys.size == 0:
        return None

    x0, y0 = int(xs.min()), int(ys.min())
    x1, y1 = int(xs.max()) + 1, int(ys.max()) + 1
    cx, cy = float(xs.mean()), float(ys.mean())
    area_px = int(ys.size)

    # Confidence heuristic based on anatomical completeness (femur + trochanters) & size
    has_femur = bool(np.any((multi_mask[y0:y1, x0:x1] == class_ids[0]) & (local_mask[y0:y1, x0:x1] > 0)))
    has_gt = bool(np.any((multi_mask[y0:y1, x0:x1] == class_ids[1]) & (local_mask[y0:y1, x0:x1] > 0)))
    has_lt = bool(np.any((multi_mask[y0:y1, x0:x1] == class_ids[2]) & (local_mask[y0:y1, x0:x1] > 0)))
    completeness = 0.65 + (0.15 if has_femur else 0.0) + (0.10 if has_gt else 0.0) + (0.10 if has_lt else 0.0)

    return {
        "present": True,
        "side": side,
        "bbox": (x0, y0, x1, y1),
        "bbox_xywh": (x0, y0, x1 - x0, y1 - y0),
        "centroid": (round(cx, 2), round(cy, 2)),
        "area_px": area_px,
        "confidence": round(min(0.99, completeness), 4),
        "method": "segmentation_unet",
    }


def _detect_with_yolo(
    img_gray: np.ndarray,
    weights_path: Path,
    conf_threshold: float = 0.25,
) -> Optional[Dict[str, Optional[Dict[str, Any]]]]:
    """Run YOLOv8 detection if ``ultralytics`` is installed and weights exist."""
    if not weights_path.exists():
        return None
    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError:
        return None

    model = YOLO(str(weights_path))
    img_bgr = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR) if img_gray.ndim == 2 else img_gray
    result = model.predict(img_bgr, conf=conf_threshold, verbose=False)[0]
    out: Dict[str, Optional[Dict[str, Any]]] = {"Right": None, "Left": None}
    if result.boxes is None or len(result.boxes) == 0:
        return out

    w = img_gray.shape[1]
    for xyxy, conf, cls_id in zip(
        result.boxes.xyxy.cpu().numpy(),
        result.boxes.conf.cpu().numpy(),
        result.boxes.cls.cpu().numpy().astype(int),
    ):
        x0, y0, x1, y1 = [int(round(v)) for v in xyxy]
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        side = "Right" if cx < w * 0.5 else "Left"
        cand = {
            "present": True,
            "side": side,
            "bbox": (x0, y0, x1, y1),
            "bbox_xywh": (x0, y0, max(1, x1 - x0), max(1, y1 - y0)),
            "centroid": (round(cx, 2), round(cy, 2)),
            "confidence": round(float(conf), 4),
            "method": "yolov8",
        }
        if out[side] is None or cand["confidence"] > out[side]["confidence"]:
            out[side] = cand
    return out


def _detect_intensity_fallback(img_gray: np.ndarray) -> Dict[str, Optional[Dict[str, Any]]]:
    """
    Independent classical OpenCV anatomical/intensity fallback localiser.
    Uses Otsu thresholding, morphology, and AP lateral/vertical geometric priors.
    """
    gray = img_gray if img_gray.ndim == 2 else cv2.cvtColor(img_gray, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    img_area = float(h * w)

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    thr, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary = (blurred > thr).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    n_comp, _, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    candidates: List[Dict[str, Any]] = []
    for i in range(1, n_comp):
        area = float(stats[i, cv2.CC_STAT_AREA])
        if area < 0.0035 * img_area:
            continue
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        cx, cy = float(centroids[i][0]), float(centroids[i][1])

        if bh < 0.16 * h:
            continue
        if not (0.22 * h <= cy <= 0.90 * h):
            continue
        if not (cx < 0.46 * w or cx > 0.54 * w):
            continue

        candidates.append({
            "bbox": (x, y, x + bw, y + bh),
            "bbox_xywh": (x, y, bw, bh),
            "centroid": (round(cx, 2), round(cy, 2)),
            "area": area,
            "cx": cx,
        })

    out: Dict[str, Optional[Dict[str, Any]]] = {"Right": None, "Left": None}
    right_cands = [c for c in candidates if c["cx"] < w * 0.50]
    left_cands = [c for c in candidates if c["cx"] >= w * 0.50]

    for side, group in (("Right", right_cands), ("Left", left_cands)):
        if not group:
            continue
        best = max(group, key=lambda c: c["area"])
        conf = min(0.95, 0.50 + best["area"] / img_area * 2.0)
        out[side] = {
            "present": True,
            "side": side,
            "bbox": best["bbox"],
            "bbox_xywh": best["bbox_xywh"],
            "centroid": best["centroid"],
            "area_px": int(best["area"]),
            "confidence": round(float(conf), 4),
            "method": "intensity_fallback",
        }
    return out


def localise_independent(
    img_gray: np.ndarray,
    yolo_weights: Optional[Path] = None,
) -> Tuple[Dict[str, Optional[Dict[str, Any]]], str]:
    """
    Run the independent localiser (YOLOv8 if weights exist, else classical intensity fallback).
    """
    default_weights = Path(__file__).parent / "proximal_femur_analysis_master" / "outputs" / "checkpoints" / "best_detection.pt"
    weights_path = Path(yolo_weights) if yolo_weights is not None else default_weights
    yolo_res = _detect_with_yolo(img_gray, weights_path)
    if yolo_res is not None:
        return yolo_res, "yolov8"
    return _detect_intensity_fallback(img_gray), "intensity_fallback"


def _verify_markers_with_sides(
    sides: Dict[str, Dict[str, Any]],
    artefact_report: Optional[Dict[str, Any]],
    img_width: int,
) -> List[str]:
    """
    Verify assigned Left/Right sides against Objective 1 L/R border markers.

    AP convention:
    - Marker 'R' belongs on image-left (Patient Right).
    - Marker 'L' belongs on image-right (Patient Left).
    """
    warnings: List[str] = []
    if not artefact_report:
        return warnings

    marker_records = artefact_report.get("marker_records", []) or []
    for rec in marker_records:
        label = str(rec.get("label", "")).strip().upper()
        if not label:
            continue
        pos = rec.get("position")
        if pos is None and "centroid" in rec:
            pos = "image_left" if float(rec["centroid"][0]) < img_width * 0.5 else "image_right"

        if label.startswith("R") and pos == "image_right":
            warnings.append(
                "L/R marker mismatch: 'R' marker detected on image-right (expected image-left for Patient Right)."
            )
        elif label.startswith("L") and pos == "image_left":
            warnings.append(
                "L/R marker mismatch: 'L' marker detected on image-left (expected image-right for Patient Left)."
            )
    return warnings


def localise_proximal_femora(
    img_gray: np.ndarray,
    multi_mask: Optional[np.ndarray] = None,
    artefact_report: Optional[Dict[str, Any]] = None,
    yolo_weights: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Identify and separate Patient Left and Right proximal femora.

    Uses 19-class segmentation (classes 3/4, 5/6, 11/12) when ``multi_mask`` is
    provided, cross-checked against an independent localiser (YOLOv8 or classical
    intensity fallback). Handles unilateral or missing detections gracefully.
    """
    h, w = img_gray.shape[:2]
    indep_res, indep_method = localise_independent(img_gray, yolo_weights=yolo_weights)

    warnings: List[str] = []
    sides: Dict[str, Dict[str, Any]] = {}

    for side in ("Right", "Left"):
        seg_det = _extract_side_from_multimask(multi_mask, side) if multi_mask is not None else None
        ind_det = indep_res.get(side)

        if seg_det is not None:
            cross_check = {
                "independent_method": indep_method,
                "independent_present": ind_det is not None,
                "iou": None,
                "centroid_diff_px": None,
                "agreed": False,
            }
            conf = seg_det["confidence"]
            method_label = "segmentation_unet"

            if ind_det is not None:
                iou = _bbox_iou(seg_det["bbox"], ind_det["bbox"])
                dx = seg_det["centroid"][0] - ind_det["centroid"][0]
                dy = seg_det["centroid"][1] - ind_det["centroid"][1]
                cdiff = float(np.hypot(dx, dy))
                agreed = (iou >= 0.25) or (cdiff <= max(h, w) * 0.12)
                cross_check.update({
                    "iou": round(iou, 4),
                    "centroid_diff_px": round(cdiff, 2),
                    "agreed": bool(agreed),
                    "independent_bbox": ind_det["bbox"],
                })
                if agreed:
                    conf = min(0.99, 0.5 * (conf + max(conf, ind_det["confidence"])) + 0.05)
                    method_label = f"segmentation_unet+{indep_method}"
                else:
                    warnings.append(
                        f"{side} femur cross-check discrepancy ({indep_method} IoU={iou:.2f}, Δcentroid={cdiff:.1f}px)."
                    )

            sides[side] = {
                **seg_det,
                "confidence": round(float(conf), 4),
                "method": method_label,
                "cross_check": cross_check,
            }
        elif ind_det is not None:
            sides[side] = {
                **ind_det,
                "cross_check": {
                    "independent_method": indep_method,
                    "independent_present": True,
                    "iou": None,
                    "centroid_diff_px": None,
                    "agreed": True,
                },
            }
        else:
            sides[side] = {
                "present": False,
                "side": side,
                "bbox": None,
                "bbox_xywh": None,
                "centroid": None,
                "confidence": 0.0,
                "method": "none",
                "cross_check": {
                    "independent_method": indep_method,
                    "independent_present": False,
                    "iou": None,
                    "centroid_diff_px": None,
                    "agreed": False,
                },
            }

    # Check coordinate convention consistency if both present
    if sides["Right"]["present"] and sides["Left"]["present"]:
        if sides["Right"]["centroid"][0] >= sides["Left"]["centroid"][0]:
            warnings.append(
                "AP orientation anomaly: Right centroid X >= Left centroid X; verify radiograph orientation."
            )

    # Unilateral or bilateral missing warnings
    present_sides = [s for s in ("Right", "Left") if sides[s]["present"]]
    unilateral = len(present_sides) == 1
    if unilateral:
        missing = "Left" if present_sides[0] == "Right" else "Right"
        warnings.append(
            f"Unilateral localisation: {missing} proximal femur was not detected; returning {present_sides[0]} side only."
        )
    elif len(present_sides) == 0:
        warnings.append("No proximal femora detected on either side.")

    # Cross-check L/R border markers from Objective 1
    warnings.extend(_verify_markers_with_sides(sides, artefact_report, w))

    return {
        "sides": sides,
        "Right": sides["Right"],
        "Left": sides["Left"],
        "present_sides": present_sides,
        "unilateral": unilateral,
        "warnings": warnings,
        "independent_method": indep_method,
    }


def derive_gt_centroids_from_mask19(gt_mask19: np.ndarray) -> Dict[str, Optional[Tuple[float, float]]]:
    """
    Derive ground-truth proximal-femur centroids for Patient Right and Left from a ``*_gtmask19.png`` mask.
    """
    centroids: Dict[str, Optional[Tuple[float, float]]] = {"Right": None, "Left": None}
    for side in ("Right", "Left"):
        det = _extract_side_from_multimask(gt_mask19, side, min_area_ratio=0.0005)
        if det is not None:
            centroids[side] = det["centroid"]
    return centroids


def compute_centroid_error(
    localisation_result: Dict[str, Any],
    gt_mask19: np.ndarray,
    pixel_spacing_mm: float = 0.175,
) -> Dict[str, Any]:
    """
    Compute per-side and mean Euclidean centroid error in pixels and mm against ``*_gtmask19.png``.
    """
    gt_centroids = derive_gt_centroids_from_mask19(gt_mask19)
    per_side: Dict[str, Dict[str, Optional[float]]] = {}
    errors_px: List[float] = []

    for side in ("Right", "Left"):
        pred_c = localisation_result.get("sides", localisation_result).get(side, {}).get("centroid")
        gt_c = gt_centroids.get(side)
        if pred_c is not None and gt_c is not None:
            err_px = float(np.hypot(pred_c[0] - gt_c[0], pred_c[1] - gt_c[1]))
            err_mm = err_px * float(pixel_spacing_mm)
            errors_px.append(err_px)
            per_side[side] = {
                "pred_centroid": pred_c,
                "gt_centroid": gt_c,
                "error_px": round(err_px, 2),
                "error_mm": round(err_mm, 2),
            }
        else:
            per_side[side] = {
                "pred_centroid": pred_c,
                "gt_centroid": gt_c,
                "error_px": None,
                "error_mm": None,
            }

    mean_px = float(np.mean(errors_px)) if errors_px else None
    mean_mm = mean_px * float(pixel_spacing_mm) if mean_px is not None else None
    return {
        "per_side": per_side,
        "mean_error_px": round(mean_px, 2) if mean_px is not None else None,
        "mean_error_mm": round(mean_mm, 2) if mean_mm is not None else None,
    }
