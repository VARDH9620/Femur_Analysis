#!/usr/bin/env python3
"""
Objective 3 (Part 1): Femur Segmentation, Confidence Scoring, Classical Baseline,
and Held-Out Test Split Benchmarking.

Reuses ``medical_engine.py`` MONAI 2D U-Net inference paths without modifying the
existing prediction functions, adds softmax probability extraction for per-side
segmentation confidence, implements a classical OpenCV Otsu/adaptive threshold
baseline, and benchmarks both on the held-out test cohort.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from src.baseline import segment_baseline_threshold
from src.classes import BILATERAL_SWAP_MAP, LEFT_FEMUR_CLASSES, RIGHT_FEMUR_CLASSES
from src.preprocessing import normalize_intensity
from medical_engine import (
    compute_segmentation_metrics,
    predict_bone_mask_industry,
    preprocess_radiograph,
    refine_mask_with_edges,
    regularize_anatomical_mask,
)


def compute_side_segmentation_confidence(
    multi_mask: np.ndarray,
    prob_multi: np.ndarray,
    side: str,
    low_prob_threshold: float = 0.6,
) -> Dict[str, Any]:
    """
    Compute segmentation confidence for one patient femur side from softmax probabilities.

    Computes:
    - ``mean_prob``: mean foreground femur softmax probability inside the predicted side mask.
    - ``low_conf_fraction``: fraction of predicted mask pixels with probability < 0.6.
    - ``confidence``: single summary confidence score in ``[0.0, 1.0]``.
    """
    h, w = multi_mask.shape[:2]
    if side == "Right":
        class_ids = RIGHT_FEMUR_CLASSES
        hemi_valid = np.zeros((h, w), dtype=bool)
        hemi_valid[:, : int(w * 0.58)] = True
    else:
        class_ids = LEFT_FEMUR_CLASSES
        hemi_valid = np.zeros((h, w), dtype=bool)
        hemi_valid[:, int(w * 0.42) :] = True

    side_mask = np.isin(multi_mask, class_ids) & hemi_valid
    n_px = int(np.count_nonzero(side_mask))
    if n_px == 0 or prob_multi is None:
        return {
            "side": side,
            "present": False,
            "pixel_count": 0,
            "mean_prob": 0.0,
            "low_conf_fraction": 1.0,
            "confidence": 0.0,
        }

    # Sum softmax probabilities over this side's femur classes
    fg_prob = np.zeros((h, w), dtype=np.float32)
    for cid in class_ids:
        if cid < prob_multi.shape[0]:
            fg_prob += prob_multi[cid]
    fg_prob = np.clip(fg_prob, 0.0, 1.0)

    vals = fg_prob[side_mask]
    mean_prob = float(np.mean(vals))
    low_frac = float(np.mean(vals < low_prob_threshold))
    confidence = float(np.clip(mean_prob * (1.0 - 0.5 * low_frac), 0.0, 1.0))

    return {
        "side": side,
        "present": True,
        "pixel_count": n_px,
        "mean_prob": round(mean_prob, 4),
        "low_conf_fraction": round(low_frac, 4),
        "confidence": round(confidence, 4),
    }


@torch.no_grad()
def segment_pelvis_with_confidence(
    bin_model: Optional[torch.nn.Module],
    pelvis_model: Optional[torch.nn.Module],
    img_gray: np.ndarray,
    device: torch.device,
    confidence_th: float = 0.45,
    enable_ultra: bool = True,
    use_bilateral_tta: bool = True,
) -> Dict[str, Any]:
    """
    Execute the MONAI 2D U-Net segmentation pipeline (reusing ``medical_engine.py``
    logic) while also returning the 19-class softmax probabilities and per-side
    segmentation confidence metrics.
    """
    h, w = img_gray.shape[:2]
    preprocessed = preprocess_radiograph(img_gray)

    if pelvis_model is None:
        empty_multi = np.zeros((h, w), dtype=np.uint8)
        empty_bone = np.zeros((h, w), dtype=np.uint8)
        empty_prob = np.zeros((19, h, w), dtype=np.float32)
        return {
            "multi_mask": empty_multi,
            "bone_mask": empty_bone,
            "prob_multi": empty_prob,
            "confidence": {
                "Right": compute_side_segmentation_confidence(empty_multi, empty_prob, "Right"),
                "Left": compute_side_segmentation_confidence(empty_multi, empty_prob, "Left"),
            },
        }

    if enable_ultra:
        # 1. Cortical Bone Envelope Prior (Binary Anchor)
        if bin_model is not None:
            bone_mask_clean, _ = predict_bone_mask_industry(
                bin_model, img_gray, device, confidence=confidence_th, use_tta=use_bilateral_tta
            )
        else:
            bone_mask_clean = np.ones((h, w), dtype=np.uint8) * 255

        # 2. Multi-Scale + Bilateral Symmetry TTA on 19-class U-Net
        scales = [512, 640]
        prob_accum = torch.zeros((1, 19, h, w), device=device)

        for sz in scales:
            resized = cv2.resize(preprocessed, (sz, sz), interpolation=cv2.INTER_LINEAR)
            t_in = torch.from_numpy(resized).float().unsqueeze(0).unsqueeze(0).to(device) / 255.0

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                p_fwd = F.softmax(pelvis_model(t_in), dim=1)
                if use_bilateral_tta:
                    t_flip = torch.flip(t_in, dims=[3])
                    p_flip = torch.flip(F.softmax(pelvis_model(t_flip), dim=1), dims=[3])
                    p_flip_swap = p_flip.clone()
                    for c1, c2 in BILATERAL_SWAP_MAP.items():
                        p_flip_swap[:, c1] = p_flip[:, c2]
                    p_scale = 0.5 * (p_fwd + p_flip_swap)
                else:
                    p_scale = p_fwd

            prob_accum += F.interpolate(p_scale, size=(h, w), mode="bilinear", align_corners=False)

        p_multi = (prob_accum / len(scales))[0].cpu().numpy()

        # 3. Dual-Engine Cortical Gating
        p_fused = p_multi.copy()
        outside_bone = bone_mask_clean == 0
        for c in range(1, 19):
            if c != 13:
                p_fused[c][outside_bone] = 0.0
        p_fused[0][outside_bone] = 1.0

        raw_pred = np.argmax(p_fused, axis=0).astype(np.uint8)
        multi_mask = regularize_anatomical_mask(raw_pred)

        bone_mask = np.zeros((h, w), dtype=np.uint8)
        for c in range(1, 19):
            if c != 13:
                bone_mask[multi_mask == c] = 255
        bone_mask = refine_mask_with_edges(bone_mask.astype(np.float32) / 255.0, img_gray, threshold=confidence_th)
        prob_for_conf = p_fused
    else:
        resized_in = cv2.resize(preprocessed, (512, 512), interpolation=cv2.INTER_LINEAR)
        t_in = torch.from_numpy(resized_in).float().unsqueeze(0).unsqueeze(0).to(device) / 255.0
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            p_raw = F.softmax(pelvis_model(t_in), dim=1)
        p_full = F.interpolate(p_raw, size=(h, w), mode="bilinear", align_corners=False)[0].cpu().numpy()
        pred_p = np.argmax(p_full, axis=0).astype(np.uint8)
        multi_mask = regularize_anatomical_mask(pred_p)

        bone_mask = np.zeros((h, w), dtype=np.uint8)
        for c in range(1, 19):
            if c != 13:
                bone_mask[multi_mask == c] = 255
        bone_mask = refine_mask_with_edges(bone_mask.astype(np.float32) / 255.0, img_gray, threshold=confidence_th)
        prob_for_conf = p_full

    multi_mask = repair_proximal_femur_mask(multi_mask, bone_mask)
    multi_mask, bone_mask = clean_spurious_segmentation_islands(multi_mask, bone_mask)
    conf_dict = {
        "Right": compute_side_segmentation_confidence(multi_mask, prob_for_conf, "Right"),
        "Left": compute_side_segmentation_confidence(multi_mask, prob_for_conf, "Left"),
    }

    return {
        "multi_mask": multi_mask,
        "bone_mask": bone_mask,
        "prob_multi": prob_for_conf,
        "confidence": conf_dict,
    }


def clean_spurious_segmentation_islands(
    multi_mask: np.ndarray,
    bone_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Remove disconnected soft-tissue false-positive islands (e.g. stray blobs
    below the pelvis between or lateral to the thighs) and isolated tiny
    trochanteric fragments without affecting main pelvic/femoral structures.
    """
    h, w = multi_mask.shape[:2]
    cleaned = multi_mask.copy()
    clean_bone = bone_mask.copy() if bone_mask is not None else None

    # 1. Remove isolated foreground bone islands in the lower pelvic/femur half
    fg = ((cleaned > 0) & (cleaned != 13)).astype(np.uint8)
    n_fg, fg_lbl, fg_stats, fg_cents = cv2.connectedComponentsWithStats(fg, connectivity=8)
    min_fg_area = max(400, int(h * w * 0.008))
    if n_fg > 1:
        max_fg = int(np.max(fg_stats[1:, cv2.CC_STAT_AREA]))
        for i in range(1, n_fg):
            area_i = int(fg_stats[i, cv2.CC_STAT_AREA])
            cy_i = float(fg_cents[i][1])
            if cy_i > h * 0.45 and area_i < min(min_fg_area, int(max_fg * 0.15)):
                island = fg_lbl == i
                cleaned[island] = 0
                if clean_bone is not None:
                    clean_bone[island] = 0

    # 2. Prune small detached secondary fragments on trochanteric classes (5, 6, 11, 12)
    fg_all = ((cleaned > 0) & (cleaned != 13)).astype(np.uint8)
    for cid in (5, 6, 11, 12):
        cm = (cleaned == cid).astype(np.uint8)
        if not np.any(cm):
            continue
        nc, clbl, cst, _ = cv2.connectedComponentsWithStats(cm, connectivity=8)
        if nc <= 2:
            continue
        largest = int(np.max(cst[1:, cv2.CC_STAT_AREA]))
        other_fg = fg_all & (cm == 0)
        other_dil = cv2.dilate(other_fg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
        for i in range(1, nc):
            area_i = int(cst[i, cv2.CC_STAT_AREA])
            comp = clbl == i
            if area_i < largest * 0.18 and not np.any(comp & other_dil):
                cleaned[comp] = 0
                if clean_bone is not None:
                    clean_bone[comp] = 0

    return cleaned, clean_bone


def repair_proximal_femur_mask(
    multi_mask: np.ndarray,
    bone_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Repair internal holes and intertrochanteric clefts inside each proximal femur
    (e.g. when Ilium is mispredicted inside the femur-trochanter junction) while
    staying strictly within the cortical bone mask and preserving Acetabulum (1/2).
    """
    h, w = multi_mask.shape[:2]
    repaired = multi_mask.copy()
    bone_bin = (bone_mask > 0).astype(np.uint8) if bone_mask is not None else np.ones((h, w), dtype=np.uint8)

    k_sz = max(7, int(min(h, w) * 0.022) | 1)
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))

    configs = [
        (4, RIGHT_FEMUR_CLASSES, 0, int(w * 0.58)),
        (3, LEFT_FEMUR_CLASSES, int(w * 0.42), w),
    ]
    for femur_id, cids, min_x, max_x in configs:
        hemi = np.isin(repaired, cids).astype(np.uint8)
        hemi[:, :min_x] = 0
        hemi[:, max_x:] = 0
        if not np.any(hemi):
            continue

        closed = cv2.morphologyEx(hemi, cv2.MORPH_CLOSE, k_close)
        cnts, hier = cv2.findContours(closed, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(closed)
        if hier is not None:
            for c, h_i in zip(cnts, hier[0]):
                if h_i[3] == -1:
                    cv2.drawContours(filled, [c], -1, 1, -1)

        added = (filled == 1) & (hemi == 0) & (bone_bin == 1) & (~np.isin(repaired, [1, 2]))
        repaired[added] = femur_id
    return repaired


def extract_femur_side_masks(multi_mask: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Extract clean Patient Right and Patient Left binary femur masks (0/255 uint8)
    from the 19-class segmentation mask using AP hemilateral conventions.
    """
    h, w = multi_mask.shape[:2]
    out: Dict[str, np.ndarray] = {}
    configs = [
        ("Right", RIGHT_FEMUR_CLASSES, 0, int(w * 0.58)),
        ("Left", LEFT_FEMUR_CLASSES, int(w * 0.42), w),
    ]
    for side, cids, min_x, max_x in configs:
        hemi = np.isin(multi_mask, cids).astype(np.uint8) * 255
        hemi[:, :min_x] = 0
        hemi[:, max_x:] = 0

        n_comp, labels, stats, _ = cv2.connectedComponentsWithStats(hemi, connectivity=8)
        clean = np.zeros((h, w), dtype=np.uint8)
        if n_comp > 1:
            largest_idx = int(np.argmax(stats[1:, cv2.CC_STAT_AREA]) + 1)
            prim_area = int(stats[largest_idx, cv2.CC_STAT_AREA])
            if prim_area >= int(h * w * 0.001):
                px = int(stats[largest_idx, cv2.CC_STAT_LEFT])
                py = int(stats[largest_idx, cv2.CC_STAT_TOP])
                pw = int(stats[largest_idx, cv2.CC_STAT_WIDTH])
                ph = int(stats[largest_idx, cv2.CC_STAT_HEIGHT])
                for i in range(1, n_comp):
                    if int(stats[i, cv2.CC_STAT_AREA]) >= prim_area * 0.04:
                        cx = int(stats[i, cv2.CC_STAT_LEFT])
                        cy = int(stats[i, cv2.CC_STAT_TOP])
                        if abs(cx - px) < pw + int(w * 0.1) and abs(cy - py) < ph + int(h * 0.1):
                            clean[labels == i] = 255
        out[side] = clean
    return out


def _map_implant_mask_to_shape(
    artefact_report: Dict[str, Any],
    target_shape: Tuple[int, int],
) -> np.ndarray:
    """
    Map ``artefact_report['implant_mask']`` from cropped normalized frame back
    to ``target_shape`` ``(h, w)``.
    """
    th, tw = int(target_shape[0]), int(target_shape[1])
    imp_crop = artefact_report.get("implant_mask")
    if imp_crop is None or not np.any(imp_crop > 0):
        return np.zeros((th, tw), dtype=np.uint8)

    geom = artefact_report.get("geometry") or {}
    orig_shape = geom.get("orig_shape")
    crop_box = artefact_report.get("crop_box")
    if orig_shape is not None and crop_box is not None:
        oh, ow = int(orig_shape[0]), int(orig_shape[1])
        cx0, cy0, cx1, cy1 = [int(v) for v in crop_box]
        full = np.zeros((oh, ow), dtype=np.uint8)
        ch, cw = max(1, cy1 - cy0), max(1, cx1 - cx0)
        imp_fit = imp_crop if imp_crop.shape[:2] == (ch, cw) else cv2.resize(
            imp_crop, (cw, ch), interpolation=cv2.INTER_NEAREST
        )
        full[cy0:cy1, cx0:cx1] = imp_fit
        if (oh, ow) == (th, tw):
            return full
        return cv2.resize(full, (tw, th), interpolation=cv2.INTER_NEAREST)

    return cv2.resize(imp_crop, (tw, th), interpolation=cv2.INTER_NEAREST)


def identify_implanted_femur_sides(
    artefact_report: Dict[str, Any],
    multi_mask: np.ndarray,
    img_gray: Optional[np.ndarray] = None,
    min_overlap_ratio: float = 0.025,
    min_overlap_px: int = 150,
) -> Tuple[List[str], np.ndarray]:
    """
    Determine which femur side(s) (``'Right'``, ``'Left'``) contain a detected
    metallic implant using:
    1. Spatial overlap of Objective 1 ``implant_mask`` with each proximal femur.
    2. Localized per-hip dense-metal intensity & bilateral asymmetry checks
       (catching implants even when spine/text clips whole-image percentiles).
    """
    h, w = multi_mask.shape[:2]
    inf_imp = _map_implant_mask_to_shape(artefact_report, (h, w))
    global_suspected = bool(artefact_report.get("implant_suspected"))

    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    side_configs = [
        ("Right", RIGHT_FEMUR_CLASSES + (2,), 0, int(w * 0.58), int(w * 0.05), int(w * 0.44)),
        ("Left", LEFT_FEMUR_CLASSES + (1,), int(w * 0.42), w, int(w * 0.56), int(w * 0.95)),
    ]

    # Signal 1: mapped global implant_mask overlap per femur side
    imp_bin = inf_imp > 0
    implanted: List[str] = []
    side_masks_dil: Dict[str, np.ndarray] = {}
    for side, cids, hx0, hx1, lat_x0, lat_x1 in side_configs:
        sm = np.isin(multi_mask, cids).astype(np.uint8)
        sm[:, :hx0] = 0
        sm[:, hx1:] = 0
        sdil = cv2.dilate(sm, k_dil) > 0
        side_masks_dil[side] = sdil
        if not (global_suspected and np.any(imp_bin)):
            continue
        side_px = int(np.count_nonzero(sdil))
        if side_px >= int(h * w * 0.002):
            ov_px = int(np.count_nonzero(imp_bin & sdil))
            if ov_px >= min_overlap_px and (ov_px / float(side_px)) >= min_overlap_ratio:
                implanted.append(side)
        else:
            lat_imp = int(np.count_nonzero(imp_bin[int(h * 0.25):, lat_x0:lat_x1]))
            if lat_imp >= max(min_overlap_px, int(h * w * 0.002)):
                implanted.append(side)

    # Signal 2: localized per-hip metal detection on hip-band & gentle-normalized radiograph
    if img_gray is not None:
        g_norm = normalize_intensity(img_gray, low_pct=0.2, high_pct=99.8)
        if g_norm.shape[:2] != (h, w):
            g_norm = cv2.resize(g_norm, (w, h), interpolation=cv2.INTER_AREA)

        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        open245 = cv2.morphologyEx((g_norm >= 245).astype(np.uint8) * 255, cv2.MORPH_OPEN, k_open) > 0
        open238 = cv2.morphologyEx((g_norm >= 238).astype(np.uint8) * 255, cv2.MORPH_OPEN, k_open) > 0

        side_p95: Dict[str, float] = {}
        side_f230: Dict[str, float] = {}
        for side, _, _, _, _, _ in side_configs:
            sd = side_masks_dil[side]
            if np.any(sd):
                vals = g_norm[sd]
                side_p95[side] = float(np.percentile(vals, 95))
                side_f230[side] = float(np.mean(vals >= 230))
            else:
                side_p95[side] = 0.0
                side_f230[side] = 0.0

        # Hip-band normalization (excludes upper lumbar spine rods and corner scanner text)
        y0_b, y1_b = int(0.28 * h), int(0.95 * h)
        x0_b, x1_b = int(0.05 * w), int(0.95 * w)
        band_o235_full = np.zeros((h, w), dtype=bool)
        band_pct: Dict[str, float] = {"Right": 0.0, "Left": 0.0}
        band_p99: Dict[str, float] = {"Right": 0.0, "Left": 0.0}
        if y1_b > y0_b + 10 and x1_b > x0_b + 10:
            hb_src = img_gray[y0_b:y1_b, x0_b:x1_b]
            if hb_src.shape[:2] != (y1_b - y0_b, x1_b - x0_b):
                hb_src = cv2.resize(
                    img_gray, (w, h), interpolation=cv2.INTER_AREA
                )[y0_b:y1_b, x0_b:x1_b]
            hb = normalize_intensity(hb_src, low_pct=0.5, high_pct=99.9)
            bw_b = hb.shape[1]
            k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            o235_hb = cv2.morphologyEx((hb >= 235).astype(np.uint8) * 255, cv2.MORPH_OPEN, k5) > 0
            band_o235_full[y0_b:y1_b, x0_b:x1_b] = o235_hb
            r_slice = o235_hb[:, : int(bw_b * 0.40)]
            l_slice = o235_hb[:, int(bw_b * 0.60) :]
            band_pct["Right"] = float(np.count_nonzero(r_slice)) / max(1.0, float(hb.size)) * 100.0
            band_pct["Left"] = float(np.count_nonzero(l_slice)) / max(1.0, float(hb.size)) * 100.0
            if hb[:, : int(bw_b * 0.40)].size > 0:
                band_p99["Right"] = float(np.percentile(hb[:, : int(bw_b * 0.40)], 99))
            if hb[:, int(bw_b * 0.60) :].size > 0:
                band_p99["Left"] = float(np.percentile(hb[:, int(bw_b * 0.60) :], 99))

        for side, _, _, _, lat_x0, lat_x1 in side_configs:
            other = "Left" if side == "Right" else "Right"
            lat_roi = np.zeros((h, w), dtype=bool)
            lat_roi[int(h * 0.30):int(h * 0.96), lat_x0:lat_x1] = True
            lat_metal_px = int(np.count_nonzero(open245 & lat_roi))
            ov_238_px = int(np.count_nonzero(open238 & side_masks_dil[side]))

            has_lat_metal = lat_metal_px >= int(h * w * 0.0035) and ov_238_px >= int(h * w * 0.001)
            has_asym_metal = (
                side_p95[side] >= 244.0
                and side_f230[side] >= 0.22
                and (
                    (side_f230[side] - side_f230[other]) >= 0.18
                    or (side_p95[side] - side_p95[other]) >= 18.0
                )
            )
            has_band_asym = (
                band_p99[side] >= 245.0
                and band_pct[side] >= 0.65
                and (band_p99[side] - band_p99[other]) >= 25.0
                and (band_pct[side] - band_pct[other]) >= 0.55
            )
            if (has_lat_metal or has_asym_metal or has_band_asym) and side not in implanted:
                implanted.append(side)
            if side in implanted:
                hip_metal = ((open238 | band_o235_full) & (side_masks_dil[side] | lat_roi)).astype(np.uint8) * 255
                inf_imp = np.maximum(inf_imp, hip_metal)

    return implanted, inf_imp


def exclude_implanted_femora(
    multi_mask: np.ndarray,
    bone_mask: np.ndarray,
    side_masks: Dict[str, np.ndarray],
    implanted_sides: List[str],
    implant_mask_inf: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """
    Eliminate femur segmentation masks (and any overlapping prosthetic fragments
    in the implanted hip) for any side containing a metallic implant while keeping
    contralateral native femur structures intact.
    """
    if not implanted_sides:
        return multi_mask, bone_mask, side_masks

    h, w = multi_mask.shape[:2]
    clean_multi = multi_mask.copy()
    clean_bone = bone_mask.copy()
    clean_sides = {k: v.copy() for k, v in side_masks.items()}

    imp_dil = None
    if implant_mask_inf is not None and implant_mask_inf.shape[:2] == (h, w) and np.any(implant_mask_inf > 0):
        k_imp = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
        imp_dil = cv2.dilate((implant_mask_inf > 0).astype(np.uint8), k_imp) > 0

    configs = {
        "Right": (RIGHT_FEMUR_CLASSES, 0, int(w * 0.58)),
        "Left": (LEFT_FEMUR_CLASSES, int(w * 0.42), w),
    }
    for side in implanted_sides:
        if side not in configs:
            continue
        cids, x0, x1 = configs[side]
        hemi_slice = np.zeros((h, w), dtype=bool)
        hemi_slice[:, x0:x1] = True
        femur_region = np.isin(clean_multi, cids) & hemi_slice
        clean_multi[femur_region] = 0
        clean_bone[femur_region] = 0
        if side in clean_sides:
            clean_bone[clean_sides[side] > 0] = 0
            clean_sides[side] = np.zeros((h, w), dtype=np.uint8)
        if imp_dil is not None:
            metal_hemi = imp_dil & hemi_slice
            clean_multi[metal_hemi] = 0
            clean_bone[metal_hemi] = 0
            # Prune small fragmented acetabulum/pelvis bits left inside that hip socket/shaft next to metal
            acet_cid = 2 if side == "Right" else 1
            clean_multi[(clean_multi == acet_cid) & hemi_slice] = 0
            lat_x0, lat_x1 = (0, int(w * 0.35)) if side == "Right" else (int(w * 0.65), w)
            lat_zone = np.zeros((h, w), dtype=bool)
            lat_zone[int(h * 0.45):, lat_x0:lat_x1] = True
            stray_pelvis = np.isin(clean_multi, (7, 8, 9, 10, 15, 16)) & lat_zone
            clean_multi[stray_pelvis] = 0
            clean_bone[stray_pelvis] = 0

    return clean_multi, clean_bone, clean_sides


def benchmark_segmentation_models(
    test_dir: Path,
    bin_model: Optional[torch.nn.Module],
    pelvis_model: Optional[torch.nn.Module],
    device: torch.device,
    output_dir: Path = Path("outputs/evaluation"),
    baseline_method: str = "otsu",
    max_cases: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Compare MONAI U-Net vs classical threshold baseline on the held-out test split.
    Writes ``results.csv`` and ``segmentation_comparison.png`` into ``output_dir``.
    """
    test_dir = Path(test_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    test_files = sorted(
        p for p in test_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"} and "_gt" not in p.name
    )
    if max_cases is not None:
        test_files = test_files[:max_cases]

    rows: List[Dict[str, Any]] = []
    for tf in test_files:
        gt_path = tf.with_name(f"{tf.stem}_gtmask.png")
        if not gt_path.exists():
            continue
        img_gray = cv2.imread(str(tf), cv2.IMREAD_GRAYSCALE)
        gt_mask = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
        if img_gray is None or gt_mask is None:
            continue

        # 1. Baseline timing + metrics
        t0 = time.perf_counter()
        base_mask = segment_baseline_threshold(img_gray, method=baseline_method)
        base_ms = (time.perf_counter() - t0) * 1000.0
        base_dice, base_iou = compute_segmentation_metrics(base_mask, gt_mask)

        # 2. U-Net timing + metrics
        unet_dice, unet_iou, unet_ms = np.nan, np.nan, np.nan
        if pelvis_model is not None or bin_model is not None:
            t1 = time.perf_counter()
            if pelvis_model is not None:
                seg_out = segment_pelvis_with_confidence(
                    bin_model=bin_model,
                    pelvis_model=pelvis_model,
                    img_gray=img_gray,
                    device=device,
                    enable_ultra=(bin_model is not None),
                    use_bilateral_tta=True,
                )
                unet_mask = seg_out["bone_mask"]
            else:
                unet_mask, _ = predict_bone_mask_industry(bin_model, img_gray, device)
            unet_ms = (time.perf_counter() - t1) * 1000.0
            unet_dice, unet_iou = compute_segmentation_metrics(unet_mask, gt_mask)

        rows.append({
            "case_id": tf.stem,
            "unet_dice": round(float(unet_dice), 4) if not np.isnan(unet_dice) else None,
            "unet_iou": round(float(unet_iou), 4) if not np.isnan(unet_iou) else None,
            "unet_time_ms": round(float(unet_ms), 2) if not np.isnan(unet_ms) else None,
            "baseline_dice": round(float(base_dice), 4),
            "baseline_iou": round(float(base_iou), 4),
            "baseline_time_ms": round(float(base_ms), 2),
        })

    csv_path = output_dir / "results.csv"
    fieldnames = [
        "case_id",
        "unet_dice",
        "unet_iou",
        "unet_time_ms",
        "baseline_dice",
        "baseline_iou",
        "baseline_time_ms",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    def _safe_mean(key: str) -> float:
        vals = [r[key] for r in rows if r.get(key) is not None]
        return float(np.mean(vals)) if vals else 0.0

    summary = {
        "n_cases": len(rows),
        "unet_mean_dice": round(_safe_mean("unet_dice"), 4),
        "unet_mean_iou": round(_safe_mean("unet_iou"), 4),
        "unet_mean_time_ms": round(_safe_mean("unet_time_ms"), 2),
        "baseline_mean_dice": round(_safe_mean("baseline_dice"), 4),
        "baseline_mean_iou": round(_safe_mean("baseline_iou"), 4),
        "baseline_mean_time_ms": round(_safe_mean("baseline_time_ms"), 2),
        "csv_path": str(csv_path),
        "rows": rows,
    }

    # Comparison bar chart
    chart_path = output_dir / "segmentation_comparison.png"
    fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=150)
    metrics_labels = ["Dice (DSC)", "IoU (Jaccard)"]
    unet_vals = [summary["unet_mean_dice"], summary["unet_mean_iou"]]
    base_vals = [summary["baseline_mean_dice"], summary["baseline_mean_iou"]]

    x = np.arange(len(metrics_labels))
    width = 0.34
    b1 = ax.bar(x - width / 2, unet_vals, width, label="MONAI 2D U-Net", color="#0284C7")
    b2 = ax.bar(x + width / 2, base_vals, width, label=f"Baseline ({baseline_method.upper()})", color="#94A3B8")

    ax.set_ylabel("Score (0 - 1)")
    ax.set_title(f"Held-Out Test Segmentation Benchmark (n={len(rows)})")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_labels)
    ax.set_ylim(0, 1.08)
    ax.legend(frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    for bars in (b1, b2):
        for bar in bars:
            val = bar.get_height()
            ax.annotate(
                f"{val:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, val),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.tight_layout()
    fig.savefig(chart_path)
    plt.close(fig)
    summary["chart_path"] = str(chart_path)
    return summary
