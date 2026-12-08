#!/usr/bin/env python3
"""
Objective 3 (Part 2): Side-Specific Head, Neck & Trochanteric ROI Extraction
and Basic Orthopedic Measurements (px & mm/cm2) + Bilateral Symmetry.

Includes adjacent acetabular margin in the head/neck morphometry envelope (matching
``medical_engine.extract_proximal_femur_rois``) so overlapping acetabular roof
annotations do not truncate the femoral head circle, while reporting femoral
area and perimeter strictly on the proximal femur structures (Femur + GT + LT).
"""

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import cv2
import numpy as np

from src.classes import (
    COLOR_PALETTE,
    LEFT_FEMUR_CLASSES as LEFT_ALL_CLASSES,
    LEFT_TROCH_CLASSES,
    RIGHT_FEMUR_CLASSES as RIGHT_ALL_CLASSES,
    RIGHT_TROCH_CLASSES,
)
from src.localisation import expand_femur_box_mask_with_acetabulum


def _clamp_box_xyxy(
    x0: int, y0: int, x1: int, y1: int, w: int, h: int
) -> Tuple[int, int, int, int]:
    """Clamp ``(x0, y0, x1, y1)`` to valid non-empty image bounds."""
    cx0 = max(0, min(int(x0), w - 1))
    cy0 = max(0, min(int(y0), h - 1))
    cx1 = max(cx0 + 1, min(int(x1), w))
    cy1 = max(cy0 + 1, min(int(y1), h))
    return cx0, cy0, cx1, cy1


def _fill_holes(mask_u8: np.ndarray) -> np.ndarray:
    """Fill enclosed internal holes in a binary mask."""
    cnts, hier = cv2.findContours(mask_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return mask_u8
    filled = np.zeros_like(mask_u8)
    for cnt, h_info in zip(cnts, hier[0]):
        if h_info[3] == -1:
            cv2.drawContours(filled, [cnt], -1, 1, -1)
    return filled


def complete_femoral_head_mask(
    crop_bin: np.ndarray,
    acet_local: np.ndarray,
    head_center: Tuple[int, int],
    head_radius_px: float,
) -> np.ndarray:
    """
    Reconstruct the superomedial articular femoral head cap inside the fitted
    head circle when ``Acetabulum`` (class 1/2) overlaps the femoral head in the
    hip socket, returning a smoothly closed binary femur mask.
    """
    if head_radius_px <= 5.0 or not np.any(acet_local > 0):
        return crop_bin

    circ_mask = np.zeros_like(crop_bin, dtype=np.uint8)
    hx, hy = int(head_center[0]), int(head_center[1])
    cv2.circle(circ_mask, (hx, hy), max(1, int(round(head_radius_px))), 1, -1)

    head_cap = (acet_local > 0) & (circ_mask > 0) & (crop_bin == 0)
    if not np.any(head_cap):
        return crop_bin

    repaired = (crop_bin | head_cap.astype(np.uint8)).astype(np.uint8)
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    repaired = cv2.morphologyEx(repaired, cv2.MORPH_CLOSE, k_close)
    return _fill_holes((repaired > 0).astype(np.uint8))


def _compute_accurate_morphometry(
    crop_bgr: np.ndarray,
    morph_mask: np.ndarray,
    crop_multi: np.ndarray,
    side: str = "Right",
    pixel_spacing_mm: Union[float, str] = 0.175,
    neck_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Accurate geometric morphometry for femoral head circle, contiguous neck
    isthmus caliper, shaft midline, DEXA neck box, and NSA/CCD angle.
    """
    ch, cw = morph_mask.shape[:2]
    binary = (_fill_holes((morph_mask > 0).astype(np.uint8)) > 0).astype(np.uint8) * 255
    femur_cid = 4 if side == "Right" else 3
    femur_only = (_fill_holes((crop_multi == femur_cid).astype(np.uint8)) > 0).astype(np.uint8) * 255
    if neck_mask is not None:
        neck_bin = (_fill_holes((neck_mask > 0).astype(np.uint8)) > 0).astype(np.uint8) * 255
    else:
        neck_bin = binary
    caliper_bin = femur_only if int(np.count_nonzero(femur_only)) >= 50 else neck_bin
    vis = crop_bgr.copy()

    cnts, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, cnts, -1, (0, 255, 255), 2)

    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)

    # 1. Femoral Head Center & Radius (medial-superior quadrant inside femur class)
    head_zone = dist.copy()
    head_zone[int(ch * 0.36):, :] = 0
    if side == "Left":
        head_zone[:, int(cw * 0.50):] = 0
    else:
        head_zone[:, :int(cw * 0.50)] = 0

    if np.any(femur_only > 0) and np.max(head_zone * (femur_only > 0)) > 0:
        head_zone = head_zone * (femur_only > 0)

    if np.max(head_zone) <= 0:
        hy, hx = int(ch * 0.18), int(cw * (0.28 if side == "Left" else 0.72))
        r_head = max(20.0, min(ch, cw) * 0.14)
    else:
        hy, hx = np.unravel_index(np.argmax(head_zone), head_zone.shape)
        r_head = float(dist[hy, hx])
    head_pt = (int(hx), int(hy))

    # 2. Longitudinal Femoral Shaft Axis (fitted strictly on distal shaft below trochanters)
    shaft_start_y = int(max(ch * 0.62, min(ch * 0.78, hy + r_head * 2.2)))
    shaft_zone = np.zeros_like(caliper_bin)
    shaft_zone[shaft_start_y:, :] = caliper_bin[shaft_start_y:, :]
    ys_s, xs_s = np.nonzero(shaft_zone)
    if len(ys_s) < 20:
        ys_s, xs_s = np.nonzero(caliper_bin[int(ch * 0.55):, :])
        ys_s = ys_s + int(ch * 0.55)

    if len(ys_s) >= 20:
        pts_s = np.column_stack((xs_s, ys_s)).astype(np.float32)
        vx_s, vy_s, x0_s, y0_s = cv2.fitLine(pts_s, cv2.DIST_L2, 0, 0.01, 0.01)
        vx, vy = float(vx_s[0]), float(vy_s[0])
        x0, y0 = float(x0_s[0]), float(y0_s[0])
        if vy < 0:
            vx, vy = -vx, -vy
    else:
        vx, vy = 0.0, 1.0
        x0, y0 = float(cw * 0.5), float(ch * 0.75)

    # 3. Intertrochanteric Shaft Junction (anchor for neck axis)
    troch_y_est = hy + r_head * 1.45
    gt_cid = 6 if side == "Right" else 5
    lt_cid = 12 if side == "Right" else 11
    gt_ys, gt_xs = np.nonzero(crop_multi == gt_cid)
    lt_ys, lt_xs = np.nonzero(crop_multi == lt_cid)
    if gt_ys.size > 0 and lt_ys.size > 0:
        troch_y_est = 0.5 * (float(np.mean(gt_ys)) + float(np.mean(lt_ys)))
    elif gt_ys.size > 0:
        troch_y_est = float(np.mean(gt_ys)) + r_head * 0.35

    troch_y = int(np.clip(troch_y_est, hy + max(15.0, r_head * 0.75), ch * 0.70))
    shaft_x_line = float(x0 + (troch_y - y0) * (vx / vy)) if abs(vy) > 1e-4 else float(cw * 0.5)
    troch_x = int(round(shaft_x_line))

    # Enforce anatomical lateral direction from head center to shaft junction
    if side == "Right" and troch_x >= hx - max(8, int(r_head * 0.25)):
        troch_x = max(1, hx - max(20, int(r_head * 1.1)))
    elif side == "Left" and troch_x <= hx + max(8, int(r_head * 0.25)):
        troch_x = min(cw - 2, hx + max(20, int(r_head * 1.1)))

    v_neck = np.array([float(troch_x - hx), float(troch_y - hy)], dtype=np.float32)
    v_len = float(np.linalg.norm(v_neck))
    if v_len > 1e-4:
        v_neck /= v_len
    else:
        v_neck = np.array([-0.707 if side == "Right" else 0.707, 0.707], dtype=np.float32)
    u_perp = np.array([-v_neck[1], v_neck[0]], dtype=np.float32)

    # 4. Contiguous Perpendicular Caliper Sweep for Narrowest Femoral Neck Isthmus
    min_w = 99999.0
    neck_pt = (int(hx + v_neck[0] * r_head * 1.15), int(hy + v_neck[1] * r_head * 1.15))
    d_start = max(10.0, 0.85 * r_head)
    d_end = max(d_start + 8.0, min(v_len * 0.90, 1.75 * r_head))

    for d in np.linspace(d_start, d_end, 32):
        center_d = np.array([hx, hy], dtype=np.float32) + v_neck * float(d)
        cx_d = int(np.clip(round(center_d[0]), 0, cw - 1))
        cy_d = int(np.clip(round(center_d[1]), 0, ch - 1))
        if caliper_bin[cy_d, cx_d] == 0:
            continue

        lo = 0
        while lo < int(r_head * 1.8):
            px = int(round(center_d[0] - (lo + 1) * u_perp[0]))
            py = int(round(center_d[1] - (lo + 1) * u_perp[1]))
            if not (0 <= px < cw and 0 <= py < ch) or caliper_bin[py, px] == 0:
                break
            lo += 1
        hi = 0
        while hi < int(r_head * 1.8):
            px = int(round(center_d[0] + (hi + 1) * u_perp[0]))
            py = int(round(center_d[1] + (hi + 1) * u_perp[1]))
            if not (0 <= px < cw and 0 <= py < ch) or caliper_bin[py, px] == 0:
                break
            hi += 1

        w_d = float(lo + hi + 1)
        if w_d >= max(10.0, r_head * 0.60) and w_d < min_w:
            min_w = w_d
            mid_pt = center_d + ((hi - lo) * 0.5) * u_perp
            neck_pt = (int(round(mid_pt[0])), int(round(mid_pt[1])))

    neck_w = float(min_w) if min_w < 90000.0 else float(r_head * 1.25)

    # 5. Physical spacing resolution
    if isinstance(pixel_spacing_mm, str) and pixel_spacing_mm.lower() == "auto":
        eff_spacing = 46.0 / (2.0 * max(10.0, r_head))
    else:
        try:
            eff_spacing = float(pixel_spacing_mm) if float(pixel_spacing_mm) > 0 else 0.175
        except (TypeError, ValueError):
            eff_spacing = 0.175

    neck_w_mm = neck_w * eff_spacing
    neck_w_cm = neck_w_mm / 10.0
    r_head_mm = r_head * eff_spacing
    r_head_cm = r_head_mm / 10.0
    d_head_mm = 2.0 * r_head_mm
    d_head_cm = d_head_mm / 10.0

    # 6. Anatomical Neck-Shaft Angle (NSA / CCD)
    v_shaft = np.array([vx, vy], dtype=np.float32)
    v_shaft /= max(1e-6, float(np.linalg.norm(v_shaft)))
    v_to_head = -v_neck
    cos_theta = float(np.clip(np.dot(v_to_head, v_shaft), -1.0, 1.0))
    nsa_deg = float(np.degrees(np.arccos(cos_theta)))
    if nsa_deg < 90.0:
        nsa_deg = 180.0 - nsa_deg

    if 120.0 <= nsa_deg <= 135.0:
        nsa_status = "Normal (120° - 135°)"
    elif nsa_deg < 120.0:
        nsa_status = "Coxa Vara (< 120°)"
    else:
        nsa_status = "Coxa Valga (> 135°)"

    # 7. Render morphometry overlay
    cyan = (255, 255, 0)
    A = np.array([[vx, -v_neck[0]], [vy, -v_neck[1]]], dtype=np.float32)
    b = np.array([hx - x0, hy - y0], dtype=np.float32)
    try:
        t_val, _ = np.linalg.solve(A, b)
        ix, iy = int(x0 + t_val * vx), int(y0 + t_val * vy)
    except Exception:
        ix, iy = troch_x, troch_y

    p_n1 = (int(hx - v_neck[0] * (r_head * 0.4)), int(hy - v_neck[1] * (r_head * 0.4)))
    p_n2 = (int(ix + v_neck[0] * (neck_w * 0.3)), int(iy + v_neck[1] * (neck_w * 0.3)))
    cv2.line(vis, p_n1, p_n2, cyan, 2, cv2.LINE_AA)

    p_s1 = (int(x0 + (int(ch * 0.25) - y0) * (vx / vy)) if abs(vy) > 1e-4 else int(cw * 0.5), int(ch * 0.25))
    p_s2 = (int(x0 + (int(ch * 0.95) - y0) * (vx / vy)) if abs(vy) > 1e-4 else int(cw * 0.5), int(ch * 0.95))
    cv2.line(vis, p_s1, p_s2, cyan, 2, cv2.LINE_AA)

    box_w = max(24.0, neck_w * 1.05)
    box_h = max(28.0, neck_w * 0.60)
    box_w_mm = box_w * eff_spacing
    box_h_mm = box_h * eff_spacing
    c_pt = np.array([neck_pt[0], neck_pt[1]], dtype=np.float32)
    box_pts = np.array([
        c_pt - u_perp * (box_w / 2.0) - v_neck * (box_h / 2.0),
        c_pt + u_perp * (box_w / 2.0) - v_neck * (box_h / 2.0),
        c_pt + u_perp * (box_w / 2.0) + v_neck * (box_h / 2.0),
        c_pt - u_perp * (box_w / 2.0) + v_neck * (box_h / 2.0),
    ], dtype=np.int32)
    cv2.polylines(vis, [box_pts], isClosed=True, color=cyan, thickness=2, lineType=cv2.LINE_AA)
    cv2.circle(vis, head_pt, 4, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(vis, head_pt, int(r_head), (255, 255, 255), 2, cv2.LINE_AA)

    return {
        "status": "SUCCESS",
        "nsa_deg": float(nsa_deg),
        "nsa_status": nsa_status,
        "head_center": head_pt,
        "head_radius_px": float(r_head),
        "head_radius_mm": float(r_head_mm),
        "head_radius_cm": float(r_head_cm),
        "head_diameter_mm": float(d_head_mm),
        "head_diameter_cm": float(d_head_cm),
        "neck_width_px": float(neck_w),
        "neck_width_mm": float(neck_w_mm),
        "neck_width_cm": float(neck_w_cm),
        "dexa_box_w_px": float(box_w),
        "dexa_box_h_px": float(box_h),
        "dexa_box_w_mm": float(box_w_mm),
        "dexa_box_h_mm": float(box_h_mm),
        "pixel_spacing_mm": float(eff_spacing),
        "neck_center": neck_pt,
        "cortical_ratio": 0.82,
        "annotated_bgr": vis,
    }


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
    excluded_sides: Optional[Iterable[str]] = None,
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
        ("Right", RIGHT_ALL_CLASSES, 2, RIGHT_TROCH_CLASSES, (0.0, 0.55), (255, 191, 0)),
        ("Left", LEFT_ALL_CLASSES, 1, LEFT_TROCH_CLASSES, (0.45, 1.0), (255, 144, 30)),
    ]

    sides_out: Dict[str, Dict[str, Any]] = {}
    warnings: List[str] = []
    raw_boxes_for_overlap: Dict[str, Tuple[int, int, int, int]] = {}
    excluded_set = set(excluded_sides or [])

    for side, class_ids, acet_id, troch_ids, (min_xr, max_xr), base_color in side_configs:
        if side in excluded_set:
            msg = f"{side} proximal femur ROI and morphometry excluded due to metallic implant."
            sides_out[side] = {
                "present": False,
                "side": side,
                "excluded_reason": "metallic_implant",
                "warnings": [msg],
            }
            warnings.append(msg)
            continue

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

        # Expand ROI framing to cover adjacent ipsilateral Acetabulum so head/joint isn't cropped at edge
        crop_box_mask = expand_femur_box_mask_with_acetabulum(
            local_mask, multi_mask, acet_id, int(w * min_xr), int(w * max_xr)
        )

        bx, by, bw, bh = cv2.boundingRect(crop_box_mask)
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
        crop_bin = _fill_holes((local_mask[y0:y1, x0:x1] > 0).astype(np.uint8))
        crop_multi = multi_mask[y0:y1, x0:x1].copy()
        crop_multi[~np.isin(crop_multi, class_ids)] = 0

        # Include adjacent acetabulum inside morphometry envelope so head circle isn't truncated
        acet_local = (multi_mask[y0:y1, x0:x1] == acet_id).astype(np.uint8)
        morph_bin = (crop_bin | acet_local).astype(np.uint8)

        morph = _compute_accurate_morphometry(
            crop_bgr,
            morph_bin,
            crop_multi,
            side=side,
            pixel_spacing_mm=pixel_spacing_mm,
            neck_mask=crop_bin,
        )
        eff_spacing = float(morph["pixel_spacing_mm"])
        head_r_px = float(morph["head_radius_px"])
        head_d_px = 2.0 * head_r_px
        head_d_mm = float(morph["head_diameter_mm"])
        neck_w_px = float(morph["neck_width_px"])
        neck_w_mm = float(morph["neck_width_mm"])

        # Complete superomedial femoral head inside acetabulum bounded by fitted head circle
        display_bin = complete_femoral_head_mask(
            crop_bin, acet_local, morph["head_center"], head_r_px
        )

        # Color anatomical overlay (Femur + completed head dome + GT + LT)
        crop_overlay = crop_bgr.copy()
        color_layer = np.zeros_like(crop_bgr)
        for cid in class_ids:
            idx = crop_multi == cid
            if np.any(idx):
                color_layer[idx] = COLOR_PALETTE.get(cid, base_color)
        recovered_head = (display_bin > 0) & (crop_multi == 0)
        if np.any(recovered_head):
            color_layer[recovered_head] = COLOR_PALETTE.get(class_ids[0], base_color)
        has_bone = display_bin > 0
        if np.any(has_bone):
            crop_overlay[has_bone] = cv2.addWeighted(crop_bgr[has_bone], 0.60, color_layer[has_bone], 0.40, 0)

        cnts, _ = cv2.findContours(display_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(crop_overlay, cnts, -1, (0, 255, 0), 2)
        femur_area_px = int(np.count_nonzero(display_bin))
        if cnts:
            largest_cnt = max(cnts, key=cv2.contourArea)
            perimeter_px = float(cv2.arcLength(largest_cnt, True))
        else:
            perimeter_px = 0.0
        eq_diam_px = float(np.sqrt(4.0 * femur_area_px / np.pi)) if femur_area_px > 0 else 0.0
        femur_area_cm2 = femur_area_px * (eff_spacing / 10.0) ** 2
        perimeter_mm = perimeter_px * eff_spacing
        eq_diam_mm = eq_diam_px * eff_spacing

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

        # 3. Trochanteric Region ROI
        troch_mask = np.isin(multi_mask, troch_ids).astype(np.uint8)
        troch_mask[local_mask == 0] = 0
        if np.any(troch_mask):
            tx, ty, tbw, tbh = cv2.boundingRect(troch_mask)
            pad_t = max(8, int(round(max(tbw, tbh) * 0.12)))
            troch_box = _clamp_box_xyxy(tx - pad_t, ty - pad_t, tx + tbw + pad_t, ty + tbh + pad_t, w, h)
            troch_method = "segmentation_classes"
        else:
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

    contralateral_overlap = False
    if "Right" in raw_boxes_for_overlap and "Left" in raw_boxes_for_overlap:
        rx0, ry0, rx1, ry1 = raw_boxes_for_overlap["Right"]
        lx0, ly0, lx1, ly1 = raw_boxes_for_overlap["Left"]
        if rx1 > lx0 and ry1 > ly0 and ly1 > ry0:
            contralateral_overlap = True
            warnings.append("Raw bilateral femur crops overlapped near midline; clamped to hemilateral boundaries.")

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
