#!/usr/bin/env python3
"""
Objective 3 (Part 2): Side-Specific Head, Neck & Trochanteric ROI Extraction
and Basic Orthopedic Measurements (px & mm/cm2) + Bilateral Symmetry.

Reuses ``medical_engine.compute_femur_orthopedic_morphometry`` while adding:
- Three separate sub-ROIs per side in original image coordinates:
  1. Femoral head (distance-transform max + fitted circle)
  2. Femoral neck (narrowest-section caliper sweep region)
  3. Trochanteric region (Greater + Lesser trochanter classes, with geometric fallback)
- Combined proximal-femur crop + lossless PNG export.
- Edge-case handling: empty masks, border-touching masks, contralateral overlap.
- Basic measurements per side: head diameter, min neck width, femoral area (px & cm2),
  femoral perimeter via ``cv2.arcLength`` (px & mm), and bilateral symmetry ratios
  (area, head diameter, neck width, perimeter) with configurable tolerance.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from src.classes import (
    COLOR_PALETTE,
    LEFT_FEMUR_CLASSES as LEFT_ALL_CLASSES,
    LEFT_TROCH_CLASSES,
    RIGHT_FEMUR_CLASSES as RIGHT_ALL_CLASSES,
    RIGHT_TROCH_CLASSES,
)
from medical_engine import compute_femur_orthopedic_morphometry


def _clamp_box_xyxy(
    x0: int, y0: int, x1: int, y1: int, w: int, h: int
) -> Tuple[int, int, int, int]:
    """Clamp ``(x0, y0, x1, y1)`` to valid non-empty image bounds."""
    cx0 = max(0, min(int(x0), w - 1))
    cy0 = max(0, min(int(y0), h - 1))
    cx1 = max(cx0 + 1, min(int(x1), w))
    cy1 = max(cy0 + 1, min(int(y1), h))
    return cx0, cy0, cx1, cy1


def _extract_sub_roi(
    img_bgr: np.ndarray,
    box_xyxy: Tuple[int, int, int, int],
    overlay_fn=None,
) -> Dict[str, Any]:
    """Crop a sub-ROI from ``img_bgr`` and optionally render an annotation overlay."""
    x0, y0, x1, y1 = box_xyxy
    crop_bgr = img_bgr[y0:y1, x0:x1].copy()
    overlay_bgr = overlay_fn(crop_bgr.copy(), x0, y0) if overlay_fn is not None else crop_bgr.copy()
    return {
        "bbox_xyxy": (int(x0), int(y0), int(x1), int(y1)),
        "bbox_xywh": (int(x0), int(y0), int(x1 - x0), int(y1 - y0)),
        "crop_bgr": crop_bgr,
        "overlay_bgr": overlay_bgr,
        "png_path": None,
    }


def _compute_symmetry_entry(
    left_val: Optional[float],
    right_val: Optional[float],
    tolerance: Tuple[float, float],
) -> Dict[str, Any]:
    """Compute Left/Right ratio and symmetry status within ``tolerance``."""
    lo, hi = tolerance
    if left_val is not None and right_val is not None and left_val > 0 and right_val > 0:
        ratio = float(left_val / right_val)
        status = "Balanced" if lo <= ratio <= hi else "Asymmetric"
        return {
            "left": round(float(left_val), 3),
            "right": round(float(right_val), 3),
            "ratio": round(ratio, 3),
            "status": status,
        }
    return {
        "left": round(float(left_val), 3) if left_val is not None else None,
        "right": round(float(right_val), 3) if right_val is not None else None,
        "ratio": None,
        "status": "Unilateral / N/A",
    }


def extract_side_rois_and_measurements(
    img_bgr: np.ndarray,
    multi_mask: np.ndarray,
    pixel_spacing_mm: Union[float, str] = 0.175,
    padding_ratio: float = 0.15,
    save_dir: Optional[Union[str, Path]] = None,
    case_id: str = "case",
    symmetry_tolerance: Tuple[float, float] = (0.85, 1.15),
) -> Dict[str, Any]:
    """
    Extract combined + 3 sub-ROIs (head, neck, trochanteric region) per side,
    handle empty/border/overlap edge cases, compute basic & advanced morphometry,
    and optionally save lossless PNG crops.
    """
    if img_bgr.ndim == 2:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
    h, w = img_bgr.shape[:2]

    out_dir = Path(save_dir) if save_dir is not None else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    side_configs = [
        ("Right", RIGHT_ALL_CLASSES, RIGHT_TROCH_CLASSES, (0.0, 0.55), (0, 191, 255)),
        ("Left", LEFT_ALL_CLASSES, LEFT_TROCH_CLASSES, (0.45, 1.0), (30, 144, 255)),
    ]

    sides_out: Dict[str, Dict[str, Any]] = {}
    warnings: List[str] = []
    raw_boxes_for_overlap: Dict[str, Tuple[int, int, int, int]] = {}

    for side, class_ids, troch_ids, (min_xr, max_xr), base_color in side_configs:
        hemi_mask = np.isin(multi_mask, class_ids).astype(np.uint8)
        hemi_mask[:, : int(w * min_xr)] = 0
        hemi_mask[:, int(w * max_xr) :] = 0

        num_c, comp_lbl, comp_stats, _ = cv2.connectedComponentsWithStats(hemi_mask, connectivity=8)
        if num_c <= 1:
            sides_out[side] = {"present": False, "side": side, "warnings": [f"{side} femur mask is empty."]}
            warnings.append(f"{side} femur mask is empty.")
            continue

        largest_idx = int(np.argmax(comp_stats[1:, cv2.CC_STAT_AREA]) + 1)
        prim_area = int(comp_stats[largest_idx, cv2.CC_STAT_AREA])
        if prim_area < int(h * w * 0.001):
            sides_out[side] = {"present": False, "side": side, "warnings": [f"{side} femur region below minimum area."]}
            warnings.append(f"{side} femur mask too small ({prim_area} px).")
            continue

        px = int(comp_stats[largest_idx, cv2.CC_STAT_LEFT])
        py = int(comp_stats[largest_idx, cv2.CC_STAT_TOP])
        pw = int(comp_stats[largest_idx, cv2.CC_STAT_WIDTH])
        ph = int(comp_stats[largest_idx, cv2.CC_STAT_HEIGHT])

        local_mask = np.zeros_like(hemi_mask)
        for i in range(1, num_c):
            if int(comp_stats[i, cv2.CC_STAT_AREA]) >= prim_area * 0.04:
                ci_x = int(comp_stats[i, cv2.CC_STAT_LEFT])
                ci_y = int(comp_stats[i, cv2.CC_STAT_TOP])
                if abs(ci_x - px) < pw + 60 and abs(ci_y - py) < ph + 60:
                    local_mask[comp_lbl == i] = 1

        # Edge-case 1: Border-touching check
        border_edges: List[str] = []
        if np.any(local_mask[:, :2]):
            border_edges.append("left")
        if np.any(local_mask[:, -2:]):
            border_edges.append("right")
        if np.any(local_mask[:2, :]):
            border_edges.append("top")
        if np.any(local_mask[-2:, :]):
            border_edges.append("bottom")
        touches_border = len(border_edges) > 0
        side_warnings: List[str] = []
        if touches_border:
            msg = f"{side} femur mask touches image border ({', '.join(border_edges)})."
            side_warnings.append(msg)
            warnings.append(msg)

        bx, by, bw, bh = cv2.boundingRect(local_mask)
        pad_x = int(bw * padding_ratio)
        pad_y = int(bh * padding_ratio)
        x0, y0, x1, y1 = _clamp_box_xyxy(bx - pad_x, by - pad_y, bx + bw + pad_x, by + bh + pad_y, w, h)
        raw_boxes_for_overlap[side] = (x0, y0, x1, y1)

        # Edge-case 2: Contralateral midline clamping
        contralateral_clamped = False
        if side == "Right" and x1 > int(w * 0.58):
            x1 = int(w * 0.58)
            contralateral_clamped = True
        elif side == "Left" and x0 < int(w * 0.42):
            x0 = int(w * 0.42)
            contralateral_clamped = True
        x0, y0, x1, y1 = _clamp_box_xyxy(x0, y0, x1, y1, w, h)
        if contralateral_clamped:
            msg = f"{side} femur crop clamped at midline to prevent contralateral overlap."
            side_warnings.append(msg)
            warnings.append(msg)

        crop_bgr = img_bgr[y0:y1, x0:x1].copy()
        crop_bin = (local_mask[y0:y1, x0:x1] > 0).astype(np.uint8)
        crop_multi = multi_mask[y0:y1, x0:x1].copy()
        crop_multi[~np.isin(crop_multi, class_ids)] = 0

        # Color anatomical overlay (reusing COLOR_PALETTE)
        crop_overlay = crop_bgr.copy()
        color_layer = np.zeros_like(crop_bgr)
        for cid in class_ids:
            idx = crop_multi == cid
            if np.any(idx):
                color_layer[idx] = COLOR_PALETTE.get(cid, base_color)
        has_bone = crop_bin > 0
        if np.any(has_bone):
            crop_overlay[has_bone] = cv2.addWeighted(crop_bgr[has_bone], 0.60, color_layer[has_bone], 0.40, 0)
        # Fill any internal mask holes so cortical morphometry & neck caliper never hit interior voids
        cnts_all, hier_all = cv2.findContours(crop_bin, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hier_all is not None:
            filled_bin = np.zeros_like(crop_bin)
            for cnt_a, h_a in zip(cnts_all, hier_all[0]):
                if h_a[3] == -1:
                    cv2.drawContours(filled_bin, [cnt_a], -1, 1, -1)
            crop_bin = filled_bin

        # Basic perimeter & area measurements on the whole proximal femur mask
        cnts, _ = cv2.findContours(crop_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(crop_overlay, cnts, -1, (0, 255, 0), 2)
        femur_area_px = int(np.count_nonzero(crop_bin))
        if cnts:
            largest_cnt = max(cnts, key=cv2.contourArea)
            perimeter_px = float(cv2.arcLength(largest_cnt, True))
        else:
            perimeter_px = 0.0
        eq_diam_px = float(np.sqrt(4.0 * femur_area_px / np.pi)) if femur_area_px > 0 else 0.0

        # Reuse medical_engine morphometry for head center/radius, neck caliper sweep, and NSA
        morph = compute_femur_orthopedic_morphometry(
            crop_bgr, crop_bin, side=side, pixel_spacing_mm=pixel_spacing_mm
        )
        eff_spacing = float(morph["pixel_spacing_mm"])
        head_r_px = float(morph["head_radius_px"])
        head_d_px = 2.0 * head_r_px
        head_d_mm = float(morph["head_diameter_mm"])
        neck_w_px = float(morph["neck_width_px"])
        # Guard against thin rim/boundary caliper hits (< 35% of femoral head diameter)
        if neck_w_px < 0.35 * head_d_px:
            neck_w_px = float(head_r_px * 1.10)
        neck_w_mm = neck_w_px * eff_spacing
        femur_area_cm2 = femur_area_px * (eff_spacing / 10.0) ** 2
        perimeter_mm = perimeter_px * eff_spacing
        eq_diam_mm = eq_diam_px * eff_spacing

        # Map landmarks from crop coordinates -> original full-image coordinates
        hx_crop, hy_crop = morph["head_center"]
        nx_crop, ny_crop = morph["neck_center"]
        hx_orig, hy_orig = x0 + int(hx_crop), y0 + int(hy_crop)
        nx_orig, ny_orig = x0 + int(nx_crop), y0 + int(ny_crop)

        # 1. Femoral Head ROI (distance-transform max + fitted circle)
        half_head = max(16, int(round(head_r_px * 1.30)))
        head_box = _clamp_box_xyxy(
            hx_orig - half_head, hy_orig - half_head,
            hx_orig + half_head, hy_orig + half_head,
            w, h,
        )

        def _draw_head(c_bgr: np.ndarray, ox: int, oy: int) -> np.ndarray:
            cx, cy = hx_orig - ox, hy_orig - oy
            cv2.circle(c_bgr, (cx, cy), max(2, int(round(head_r_px))), (0, 255, 255), 2, cv2.LINE_AA)
            cv2.circle(c_bgr, (cx, cy), 4, (255, 255, 255), -1, cv2.LINE_AA)
            return c_bgr

        head_roi = _extract_sub_roi(img_bgr, head_box, overlay_fn=_draw_head)
        head_roi["center_orig_px"] = (hx_orig, hy_orig)
        head_roi["fitted_circle"] = {
            "center_px": (hx_orig, hy_orig),
            "radius_px": round(head_r_px, 2),
            "radius_mm": round(head_r_px * eff_spacing, 2),
            "diameter_mm": round(head_d_mm, 2),
        }

        # 2. Femoral Neck ROI (narrowest-section caliper sweep)
        half_neck = max(18, int(round(max(neck_w_px * 0.9, head_r_px * 0.85))))
        neck_box = _clamp_box_xyxy(
            nx_orig - half_neck, ny_orig - half_neck,
            nx_orig + half_neck, ny_orig + half_neck,
            w, h,
        )

        def _draw_neck(c_bgr: np.ndarray, ox: int, oy: int) -> np.ndarray:
            cx, cy = nx_orig - ox, ny_orig - oy
            cv2.circle(c_bgr, (cx, cy), 4, (255, 255, 0), -1, cv2.LINE_AA)
            cv2.rectangle(c_bgr, (2, 2), (c_bgr.shape[1] - 3, c_bgr.shape[0] - 3), (255, 255, 0), 2)
            return c_bgr

        neck_roi = _extract_sub_roi(img_bgr, neck_box, overlay_fn=_draw_neck)
        neck_roi["center_orig_px"] = (nx_orig, ny_orig)
        neck_roi["min_neck_width_px"] = round(neck_w_px, 2)
        neck_roi["min_neck_width_mm"] = round(neck_w_mm, 2)

        # 3. Trochanteric Region ROI (Greater + Lesser Trochanter classes, fallback if absent)
        troch_mask = np.isin(multi_mask, troch_ids).astype(np.uint8)
        troch_mask[local_mask == 0] = 0
        if np.any(troch_mask):
            tx, ty, tbw, tbh = cv2.boundingRect(troch_mask)
            pad_t = max(8, int(round(max(tbw, tbh) * 0.12)))
            troch_box = _clamp_box_xyxy(tx - pad_t, ty - pad_t, tx + tbw + pad_t, ty + tbh + pad_t, w, h)
            troch_method = "segmentation_classes"
        else:
            # Geometric fallback in the upper-middle proximal shaft zone
            ty0 = y0 + int(round((y1 - y0) * 0.25))
            ty1 = y0 + int(round((y1 - y0) * 0.68))
            troch_box = _clamp_box_xyxy(x0, ty0, x1, ty1, w, h)
            troch_method = "geometric_fallback"

        def _draw_troch(c_bgr: np.ndarray, ox: int, oy: int) -> np.ndarray:
            sub_m = multi_mask[oy:oy + c_bgr.shape[0], ox:ox + c_bgr.shape[1]]
            for cid in troch_ids:
                idx = sub_m == cid
                if np.any(idx):
                    col = np.zeros_like(c_bgr)
                    col[:] = COLOR_PALETTE.get(cid, (0, 255, 127))
                    c_bgr[idx] = cv2.addWeighted(c_bgr[idx], 0.55, col[idx], 0.45, 0)
            return c_bgr

        trochanter_roi = _extract_sub_roi(img_bgr, troch_box, overlay_fn=_draw_troch)
        trochanter_roi["method"] = troch_method

        # Lossless PNG exports when save_dir is given
        combined_png = None
        if out_dir is not None:
            combined_png = out_dir / f"{case_id}_{side.lower()}_combined.png"
            head_png = out_dir / f"{case_id}_{side.lower()}_head.png"
            neck_png = out_dir / f"{case_id}_{side.lower()}_neck.png"
            troch_png = out_dir / f"{case_id}_{side.lower()}_trochanter.png"
            cv2.imwrite(str(combined_png), crop_bgr)
            cv2.imwrite(str(head_png), head_roi["crop_bgr"])
            cv2.imwrite(str(neck_png), neck_roi["crop_bgr"])
            cv2.imwrite(str(troch_png), trochanter_roi["crop_bgr"])
            head_roi["png_path"] = str(head_png)
            neck_roi["png_path"] = str(neck_png)
            trochanter_roi["png_path"] = str(troch_png)

        sides_out[side] = {
            "present": True,
            "side": side,
            "bbox": (int(x0), int(y0), int(x1 - x0), int(y1 - y0)),
            "bbox_xyxy": (int(x0), int(y0), int(x1), int(y1)),
            "width_px": int(x1 - x0),
            "height_px": int(y1 - y0),
            "crop_bgr": crop_bgr,
            "overlay_bgr": crop_overlay,
            "morphometry_overlay_bgr": morph["annotated_bgr"],
            "combined_png_path": str(combined_png) if combined_png is not None else None,
            "head_roi": head_roi,
            "neck_roi": neck_roi,
            "trochanter_roi": trochanter_roi,
            # Basic measurements (px + mm/cm2)
            "head_diameter_px": round(head_d_px, 2),
            "head_diameter_mm": round(head_d_mm, 2),
            "head_radius_px": round(head_r_px, 2),
            "head_radius_mm": round(head_r_px * eff_spacing, 2),
            "head_radius_cm": round(head_r_px * eff_spacing / 10.0, 3),
            "head_diameter_cm": round(head_d_mm / 10.0, 3),
            "neck_width_px": round(neck_w_px, 2),
            "neck_width_mm": round(neck_w_mm, 2),
            "neck_width_cm": round(neck_w_mm / 10.0, 3),
            "femur_area": femur_area_px,
            "femoral_area_px": femur_area_px,
            "femoral_area_cm2": round(femur_area_cm2, 3),
            "femoral_perimeter_px": round(perimeter_px, 2),
            "femoral_perimeter_mm": round(perimeter_mm, 2),
            "equivalent_diameter_px": round(eq_diam_px, 2),
            "equivalent_diameter_mm": round(eq_diam_mm, 2),
            "pixel_spacing_mm": round(eff_spacing, 5),
            # Advanced / research-only morphometry preserved
            "nsa_deg": round(float(morph["nsa_deg"]), 2),
            "nsa_status": morph["nsa_status"],
            "dexa_box_w_px": float(morph["dexa_box_w_px"]),
            "dexa_box_h_px": float(morph["dexa_box_h_px"]),
            "dexa_box_w_mm": float(morph["dexa_box_w_mm"]),
            "dexa_box_h_mm": float(morph["dexa_box_h_mm"]),
            "cortical_ratio": float(morph["cortical_ratio"]),
            "has_greater_trochanter": bool(np.any(crop_multi == troch_ids[0])),
            "has_lesser_trochanter": bool(np.any(crop_multi == troch_ids[1])),
            "touches_border": touches_border,
            "border_edges": border_edges,
            "contralateral_clamped": contralateral_clamped,
            "warnings": side_warnings,
        }

    # Check raw contralateral bounding-box overlap before clamping
    contralateral_overlap = False
    if "Right" in raw_boxes_for_overlap and "Left" in raw_boxes_for_overlap:
        rx0, ry0, rx1, ry1 = raw_boxes_for_overlap["Right"]
        lx0, ly0, lx1, ly1 = raw_boxes_for_overlap["Left"]
        if rx1 > lx0 and ry1 > ly0 and ly1 > ry0:
            contralateral_overlap = True
            warnings.append("Raw bilateral femur crops overlapped near midline; clamped to hemilateral boundaries.")

    # Bilateral symmetry ratios (area, head diameter, neck width, perimeter)
    r_data = sides_out["Right"]
    l_data = sides_out["Left"]
    symmetry = {
        "tolerance": tuple(symmetry_tolerance),
        "area": _compute_symmetry_entry(
            l_data.get("femoral_area_px") if l_data.get("present") else None,
            r_data.get("femoral_area_px") if r_data.get("present") else None,
            symmetry_tolerance,
        ),
        "head_diameter": _compute_symmetry_entry(
            l_data.get("head_diameter_px") if l_data.get("present") else None,
            r_data.get("head_diameter_px") if r_data.get("present") else None,
            symmetry_tolerance,
        ),
        "neck_width": _compute_symmetry_entry(
            l_data.get("neck_width_px") if l_data.get("present") else None,
            r_data.get("neck_width_px") if r_data.get("present") else None,
            symmetry_tolerance,
        ),
        "perimeter": _compute_symmetry_entry(
            l_data.get("femoral_perimeter_px") if l_data.get("present") else None,
            r_data.get("femoral_perimeter_px") if r_data.get("present") else None,
            symmetry_tolerance,
        ),
    }

    return {
        "Right": r_data,
        "Left": l_data,
        "symmetry": symmetry,
        "contralateral_overlap": contralateral_overlap,
        "warnings": warnings,
    }
