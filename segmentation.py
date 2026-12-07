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

from medical_engine import (
    BILATERAL_SWAP_MAP,
    compute_segmentation_metrics,
    predict_bone_mask_industry,
    preprocess_radiograph,
    refine_mask_with_edges,
    regularize_anatomical_mask,
)


RIGHT_FEMUR_CLASSES = (4, 6, 12)
LEFT_FEMUR_CLASSES = (3, 5, 11)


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
