#!/usr/bin/env python3
"""
Reproducible Segmentation & Localisation Evaluation Suite (CLI + Importable).

Evaluates MONAI 2D U-Net (binary & 19-class) and classical OpenCV baseline
against original-resolution ground-truth masks (``*_gtmask.png``, ``*_gtmask19.png``).
"""

import argparse
import hashlib
import json
import platform
import random
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import monai
import numpy as np
import pandas as pd
import scipy
from scipy.stats import wilcoxon
import torch
import torch.nn.functional as F
from monai.networks.nets import UNet

from src.baseline import baseline_bone_mask, baseline_femur_masks
from src.classes import BILATERAL_SWAP_MAP, CLASS_NAMES, NUM_CLASSES
from src.config import (
    BASE_DIR,
    BINARY_CKPT,
    DATA_PELVIS_V5,
    DEFAULT_PIXEL_SPACING_MM,
    EVAL_DIR,
    PELVIS_CKPT,
)
from medical_engine import (
    predict_bone_mask_industry,
    preprocess_radiograph,
    refine_mask_with_edges,
    regularize_anatomical_mask,
)
from src.metrics import (
    binary_classification_and_hd95,
    dice_iou,
    mean_metrics_excluding_nan,
    per_class_metrics,
)
from src.segmentation import repair_proximal_femur_mask


LANDMARK_CLASSES: Dict[str, int] = {
    "FemurL": 3,
    "FemurR": 4,
    "GreaterTrochanterL": 5,
    "GreaterTrochanterR": 6,
    "LesserTrochanterL": 11,
    "LesserTrochanterR": 12,
}


def set_deterministic_seed(seed: int) -> None:
    """Fix RNG seeds and deterministic flags for reproducible evaluation."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(device_arg: str = "auto") -> torch.device:
    """Resolve ``auto|cpu|cuda`` into a ``torch.device``."""
    arg = device_arg.lower()
    if arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested via --device cuda, but no GPU is available.")
        return torch.device("cuda")
    if arg == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device: {device_arg}")


def file_sha256(path: Path) -> Optional[str]:
    """Compute SHA-256 hex digest of a file if it exists."""
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def get_git_commit_hash() -> str:
    """Return the current git commit SHA or ``'unknown'``."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(BASE_DIR),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def load_checkpoints(
    device: torch.device,
    models_mode: str = "both",
) -> Tuple[Optional[torch.nn.Module], Optional[torch.nn.Module]]:
    """Load pre-trained MONAI 2D U-Net checkpoints in ``eval()`` mode."""
    bin_model = None
    pelvis_model = None

    if models_mode in ("both", "binary") and BINARY_CKPT.exists():
        ckpt = torch.load(BINARY_CKPT, map_location=device, weights_only=True)
        ch = ckpt.get("channels", (32, 64, 128, 256, 512))
        m = UNet(
            spatial_dims=2, in_channels=1, out_channels=2,
            channels=ch, strides=((2, 2), (2, 2), (2, 2), (2, 2)),
            num_res_units=2, dropout=0.15,
        ).to(device)
        m.load_state_dict(ckpt["model_state_dict"])
        m.eval()
        bin_model = m

    if models_mode in ("both", "multi") and PELVIS_CKPT.exists():
        ckpt = torch.load(PELVIS_CKPT, map_location=device, weights_only=True)
        ch = ckpt.get("channels", (32, 64, 128, 256, 512))
        m = UNet(
            spatial_dims=2, in_channels=1, out_channels=NUM_CLASSES,
            channels=ch, strides=((2, 2), (2, 2), (2, 2), (2, 2)),
            num_res_units=2, dropout=0.15,
        ).to(device)
        m.load_state_dict(ckpt["model_state_dict"])
        m.eval()
        pelvis_model = m

    return bin_model, pelvis_model


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def _infer_multi_class_with_stages(
    pelvis_model: torch.nn.Module,
    bin_mask: Optional[np.ndarray],
    preprocessed_u8: np.ndarray,
    orig_gray: np.ndarray,
    device: torch.device,
    scales: Sequence[int],
    use_tta: bool,
    use_ultra: bool,
    confidence_th: float = 0.45,
) -> Tuple[np.ndarray, float, float]:
    """
    Run 19-class U-Net inference across ``scales`` and return:
    ``(multi_mask, multi_infer_ms, postprocess_ms)``.
    """
    h, w = orig_gray.shape[:2]

    _sync_cuda(device)
    t_inf0 = time.perf_counter()
    prob_accum = torch.zeros((1, NUM_CLASSES, h, w), device=device)
    for sz in scales:
        resized = cv2.resize(preprocessed_u8, (int(sz), int(sz)), interpolation=cv2.INTER_LINEAR)
        t_in = torch.from_numpy(resized).float().unsqueeze(0).unsqueeze(0).to(device) / 255.0
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            p_fwd = F.softmax(pelvis_model(t_in), dim=1)
            if use_tta:
                t_flip = torch.flip(t_in, dims=[3])
                p_flip = torch.flip(F.softmax(pelvis_model(t_flip), dim=1), dims=[3])
                p_swap = p_flip.clone()
                for c1, c2 in BILATERAL_SWAP_MAP.items():
                    p_swap[:, c1] = p_flip[:, c2]
                p_scale = 0.5 * (p_fwd + p_swap)
            else:
                p_scale = p_fwd
        prob_accum += F.interpolate(p_scale, size=(h, w), mode="bilinear", align_corners=False)

    p_multi = (prob_accum / float(len(scales)))[0].cpu().numpy()
    _sync_cuda(device)
    multi_infer_ms = (time.perf_counter() - t_inf0) * 1000.0

    _sync_cuda(device)
    t_post0 = time.perf_counter()
    p_fused = p_multi.copy()
    if use_ultra and bin_mask is not None:
        outside = bin_mask == 0
        for c in range(1, NUM_CLASSES):
            if c != 13:
                p_fused[c][outside] = 0.0
        p_fused[0][outside] = 1.0

    raw_pred = np.argmax(p_fused, axis=0).astype(np.uint8)
    multi_mask = regularize_anatomical_mask(raw_pred)

    # Smooth solid-bone envelope for hole/cleft repair
    solid_bin = ((multi_mask > 0) & (multi_mask != 13)).astype(np.float32)
    solid_clean = refine_mask_with_edges(solid_bin, orig_gray, threshold=confidence_th)
    multi_mask = repair_proximal_femur_mask(multi_mask, solid_clean)
    _sync_cuda(device)
    post_ms = (time.perf_counter() - t_post0) * 1000.0

    return multi_mask, multi_infer_ms, post_ms


def _mask_centroid(mask_bool: np.ndarray) -> Optional[Tuple[float, float]]:
    ys, xs = np.nonzero(mask_bool)
    if xs.size == 0:
        return None
    return float(xs.mean()), float(ys.mean())


def render_tp_fp_fn_overlay(
    img_gray: np.ndarray,
    pred_bin: np.ndarray,
    gt_bin: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """
    Render a BGR overlay highlighting TP (green), FP (red), and FN (blue).
    """
    base = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
    p = pred_bin > 0
    g = gt_bin > 0
    tp = p & g
    fp = p & ~g
    fn = ~p & g

    layer = base.copy()
    layer[tp] = (0, 220, 0)     # Green (BGR)
    layer[fp] = (0, 0, 255)     # Red (BGR)
    layer[fn] = (255, 100, 0)   # Blue (BGR)

    mask_any = tp | fp | fn
    out = base.copy()
    if np.any(mask_any):
        out[mask_any] = cv2.addWeighted(base[mask_any], 1.0 - alpha, layer[mask_any], alpha, 0)
    return out


def _bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 1000,
    seed: int = 42,
) -> Tuple[Optional[float], Optional[float]]:
    arr = np.asarray([v for v in values if not np.isnan(v)], dtype=np.float64)
    if arr.size < 2:
        val = float(arr[0]) if arr.size == 1 else None
        return val, val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def _aggregate_stats(values: Sequence[float], seed: int = 42) -> Dict[str, Any]:
    arr = np.asarray([v for v in values if v is not None and not np.isnan(v)], dtype=np.float64)
    if arr.size == 0:
        return {
            "n": 0, "mean": None, "std": None, "median": None,
            "min": None, "max": None, "ci95_low": None, "ci95_high": None,
        }
    ci_lo, ci_hi = _bootstrap_ci(arr, n_resamples=1000, seed=seed)
    return {
        "n": int(arr.size),
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0, 4),
        "median": round(float(np.median(arr)), 4),
        "min": round(float(np.min(arr)), 4),
        "max": round(float(np.max(arr)), 4),
        "ci95_low": ci_lo,
        "ci95_high": ci_hi,
    }


def _warmup_models(
    bin_model: Optional[torch.nn.Module],
    pelvis_model: Optional[torch.nn.Module],
    device: torch.device,
) -> None:
    dummy = torch.zeros((1, 1, 512, 512), device=device)
    with torch.no_grad():
        if bin_model is not None:
            _ = bin_model(dummy)
        if pelvis_model is not None:
            _ = pelvis_model(dummy)
    _sync_cuda(device)


def run_evaluation(
    data_root: Path = DATA_PELVIS_V5,
    split: str = "test",
    models_mode: str = "both",
    use_ultra: bool = True,
    use_tta: bool = True,
    scales: Optional[Sequence[int]] = None,
    out_dir: Path = EVAL_DIR,
    max_images: Optional[int] = None,
    device_arg: str = "auto",
    seed: int = 42,
    pixel_spacing_mm: float = DEFAULT_PIXEL_SPACING_MM,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> Dict[str, Any]:
    """
    Execute reproducible segmentation & localisation evaluation and save all artifacts to ``out_dir``.
    """
    set_deterministic_seed(seed)
    device = resolve_device(device_arg)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    worst_dir = out_dir / "worst_cases"
    worst_dir.mkdir(parents=True, exist_ok=True)

    split_dir = Path(data_root) / split
    if not split_dir.exists():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")

    image_files = sorted(
        p for p in split_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"} and "_gt" not in p.name
    )
    if max_images is not None:
        image_files = image_files[:max_images]
    if not image_files:
        raise RuntimeError(f"No evaluation images found in {split_dir}")

    eff_scales = list(scales) if scales is not None else ([512, 640] if use_ultra else [512])
    bin_model, pelvis_model = load_checkpoints(device, models_mode=models_mode)
    _warmup_models(bin_model, pelvis_model, device)

    per_image_rows: List[Dict[str, Any]] = []
    per_class_frames: List[pd.DataFrame] = []
    timing_rows: List[Dict[str, float]] = []
    worst_candidates: List[Dict[str, Any]] = []

    total = len(image_files)
    for idx, img_path in enumerate(image_files):
        if progress_callback is not None:
            progress_callback(idx, total, img_path.stem)

        gt_bin_path = img_path.with_name(f"{img_path.stem}_gtmask.png")
        gt_19_path = img_path.with_name(f"{img_path.stem}_gtmask19.png")
        if not gt_bin_path.exists() and not gt_19_path.exists():
            continue

        img_gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img_gray is None:
            continue
        gt_bin = cv2.imread(str(gt_bin_path), cv2.IMREAD_GRAYSCALE) if gt_bin_path.exists() else None
        gt_19 = cv2.imread(str(gt_19_path), cv2.IMREAD_GRAYSCALE) if gt_19_path.exists() else None

        # 1. Preprocessing stage timing
        t_p0 = time.perf_counter()
        preprocessed_u8 = preprocess_radiograph(img_gray)
        prep_ms = (time.perf_counter() - t_p0) * 1000.0

        # 2. Binary U-Net inference
        bin_pred = None
        bin_ms = 0.0
        if bin_model is not None:
            _sync_cuda(device)
            t_b0 = time.perf_counter()
            bin_pred, _ = predict_bone_mask_industry(
                bin_model, img_gray, device, img_size=512, confidence=0.5, use_tta=use_tta
            )
            _sync_cuda(device)
            bin_ms = (time.perf_counter() - t_b0) * 1000.0

        # 3. 19-class U-Net inference + postprocess
        multi_pred = None
        multi_ms = 0.0
        post_ms = 0.0
        if pelvis_model is not None:
            multi_pred, multi_ms, post_ms = _infer_multi_class_with_stages(
                pelvis_model=pelvis_model,
                bin_mask=bin_pred,
                preprocessed_u8=preprocessed_u8,
                orig_gray=img_gray,
                device=device,
                scales=eff_scales,
                use_tta=use_tta,
                use_ultra=use_ultra,
            )

        # 4. Classical baseline
        t_base0 = time.perf_counter()
        base_bone = baseline_bone_mask(img_gray)
        base_femurs = baseline_femur_masks(img_gray)
        base_ms = (time.perf_counter() - t_base0) * 1000.0

        timing_rows.append({
            "case_id": img_path.stem,
            "preprocess_ms": round(prep_ms, 2),
            "binary_inference_ms": round(bin_ms, 2),
            "multi_inference_ms": round(multi_ms, 2),
            "postprocess_ms": round(post_ms, 2),
            "baseline_ms": round(base_ms, 2),
        })

        row: Dict[str, Any] = {"case_id": img_path.stem}

        # Binary U-Net vs *_gtmask.png + baseline vs *_gtmask.png
        if gt_bin is not None:
            base_m = binary_classification_and_hd95(base_bone, gt_bin, pixel_spacing_mm=pixel_spacing_mm)
            row["baseline_dice"] = round(base_m["dice"], 6)
            row["baseline_iou"] = round(base_m["iou"], 6)
            row["baseline_precision"] = round(base_m["precision"], 6)
            row["baseline_recall"] = round(base_m["recall"], 6)
            row["baseline_hd95_px"] = round(base_m["hd95_px"], 4)
            row["baseline_hd95_mm"] = round(base_m["hd95_mm"], 4)

            if bin_pred is not None:
                bm_m = binary_classification_and_hd95(bin_pred, gt_bin, pixel_spacing_mm=pixel_spacing_mm)
                row["unet_binary_dice"] = round(bm_m["dice"], 6)
                row["unet_binary_iou"] = round(bm_m["iou"], 6)
                row["unet_binary_precision"] = round(bm_m["precision"], 6)
                row["unet_binary_recall"] = round(bm_m["recall"], 6)
                row["unet_binary_hd95_px"] = round(bm_m["hd95_px"], 4)
                row["unet_binary_hd95_mm"] = round(bm_m["hd95_mm"], 4)
                row["dice_diff_unet_minus_baseline"] = round(bm_m["dice"] - base_m["dice"], 6)

        # 19-class & solid-bone (excluding class 13 PelvicBrim) vs *_gtmask19.png
        if gt_19 is not None:
            gt_solid = ((gt_19 > 0) & (gt_19 != 13)).astype(np.uint8) * 255
            gt_fem_l = (gt_19 == 3).astype(np.uint8) * 255
            gt_fem_r = (gt_19 == 4).astype(np.uint8) * 255

            bf_l_d, bf_l_i = dice_iou(base_femurs["Left"], gt_fem_l)
            bf_r_d, bf_r_i = dice_iou(base_femurs["Right"], gt_fem_r)
            row["baseline_femur_l_dice"] = round(bf_l_d, 6)
            row["baseline_femur_r_dice"] = round(bf_r_d, 6)
            row["baseline_femur_l_iou"] = round(bf_l_i, 6)
            row["baseline_femur_r_iou"] = round(bf_r_i, 6)

            if multi_pred is not None:
                pred_solid = ((multi_pred > 0) & (multi_pred != 13)).astype(np.uint8) * 255
                solid_m = binary_classification_and_hd95(pred_solid, gt_solid, pixel_spacing_mm=pixel_spacing_mm)
                row["unet_solid_bone_dice"] = round(solid_m["dice"], 6)
                row["unet_solid_bone_iou"] = round(solid_m["iou"], 6)
                row["unet_solid_bone_hd95_px"] = round(solid_m["hd95_px"], 4)
                row["unet_solid_bone_hd95_mm"] = round(solid_m["hd95_mm"], 4)

                pc_df = per_class_metrics(multi_pred, gt_19, num_classes=NUM_CLASSES)
                pc_df["case_id"] = img_path.stem
                per_class_frames.append(pc_df)

                m_d, m_i = mean_metrics_excluding_nan(pc_df)
                row["multi_mean_dice"] = round(m_d, 6)
                row["multi_mean_iou"] = round(m_i, 6)

                fl_row = pc_df.loc[pc_df["class_id"] == 3].iloc[0]
                fr_row = pc_df.loc[pc_df["class_id"] == 4].iloc[0]
                row["unet_femur_l_dice"] = round(float(fl_row["dice"]), 6)
                row["unet_femur_l_iou"] = round(float(fl_row["iou"]), 6)
                row["unet_femur_r_dice"] = round(float(fr_row["dice"]), 6)
                row["unet_femur_r_iou"] = round(float(fr_row["iou"]), 6)

                # Side-labelling AP check: Right centroid < 0.5W, Left centroid > 0.5W, Right_X < Left_X
                w_img = img_gray.shape[1]
                c_r = _mask_centroid(multi_pred == 4)
                c_l = _mask_centroid(multi_pred == 3)
                side_ok = (
                    c_r is not None
                    and c_l is not None
                    and c_r[0] < 0.55 * w_img
                    and c_l[0] > 0.45 * w_img
                    and c_r[0] < c_l[0]
                )
                row["side_label_ok"] = bool(side_ok)

                # Landmark centroid error (px & mm)
                errs_px: List[float] = []
                for lm_name, cid in LANDMARK_CLASSES.items():
                    cp = _mask_centroid(multi_pred == cid)
                    cg = _mask_centroid(gt_19 == cid)
                    if cp is not None and cg is not None:
                        d_px = float(np.hypot(cp[0] - cg[0], cp[1] - cg[1]))
                        row[f"{lm_name}_centroid_err_px"] = round(d_px, 3)
                        row[f"{lm_name}_centroid_err_mm"] = round(d_px * pixel_spacing_mm, 3)
                        errs_px.append(d_px)
                    else:
                        row[f"{lm_name}_centroid_err_px"] = float("nan")
                        row[f"{lm_name}_centroid_err_mm"] = float("nan")
                row["mean_landmark_err_px"] = round(float(np.mean(errs_px)), 3) if errs_px else float("nan")
                row["mean_landmark_err_mm"] = (
                    round(float(np.mean(errs_px)) * pixel_spacing_mm, 3) if errs_px else float("nan")
                )

        per_image_rows.append(row)
        worst_candidates.append({
            "case_id": img_path.stem,
            "img_gray": img_gray,
            "bin_pred": bin_pred,
            "gt_bin": gt_bin,
            "solid_pred": ((multi_pred > 0) & (multi_pred != 13)).astype(np.uint8) * 255 if multi_pred is not None else None,
            "gt_solid": ((gt_19 > 0) & (gt_19 != 13)).astype(np.uint8) * 255 if gt_19 is not None else None,
            "unet_binary_dice": row.get("unet_binary_dice"),
            "unet_solid_bone_dice": row.get("unet_solid_bone_dice"),
            "multi_mean_dice": row.get("multi_mean_dice"),
        })

    if progress_callback is not None:
        progress_callback(total, total, "complete")

    # Save deterministic per_image_metrics.csv
    df_img = pd.DataFrame(per_image_rows)
    df_img.to_csv(out_dir / "per_image_metrics.csv", index=False)

    # Save timing.csv (mean & std per stage)
    df_time = pd.DataFrame(timing_rows)
    stage_cols = ["preprocess_ms", "binary_inference_ms", "multi_inference_ms", "postprocess_ms", "baseline_ms"]
    timing_summary_rows = []
    for col in stage_cols:
        vals = df_time[col].dropna() if col in df_time else pd.Series([], dtype=float)
        timing_summary_rows.append({
            "stage": col,
            "mean_ms": round(float(vals.mean()), 2) if not vals.empty else 0.0,
            "std_ms": round(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, 2),
        })
    df_timing_summary = pd.DataFrame(timing_summary_rows)
    df_timing_summary.to_csv(out_dir / "timing.csv", index=False)

    # Aggregate per-class metrics
    per_class_summary_rows: List[Dict[str, Any]] = []
    if per_class_frames:
        df_all_cls = pd.concat(per_class_frames, ignore_index=True)
        for cid in range(1, NUM_CLASSES):
            sub = df_all_cls[df_all_cls["class_id"] == cid]
            cname = sub["class_name"].iloc[0] if not sub.empty else CLASS_NAMES[cid]
            d_valid = sub["dice"].dropna()
            i_valid = sub["iou"].dropna()
            per_class_summary_rows.append({
                "class_id": cid,
                "class_name": cname,
                "mean_dice": round(float(d_valid.mean()), 4) if not d_valid.empty else None,
                "std_dice": round(float(d_valid.std(ddof=1)) if len(d_valid) > 1 else 0.0, 4) if not d_valid.empty else None,
                "mean_iou": round(float(i_valid.mean()), 4) if not i_valid.empty else None,
                "std_iou": round(float(i_valid.std(ddof=1)) if len(i_valid) > 1 else 0.0, 4) if not i_valid.empty else None,
                "present_in_gt_count": int(sub["present_in_gt"].sum()),
                "false_positive_only_count": int(sub["false_positive_only"].sum()),
                "total_gt_pixels": int(sub["gt_pixels"].sum()),
                "total_pred_pixels": int(sub["pred_pixels"].sum()),
            })
    df_cls_summary = pd.DataFrame(per_class_summary_rows)
    df_cls_summary.to_csv(out_dir / "per_class_metrics.csv", index=False)

    # Paired U-Net vs Baseline + Wilcoxon test
    wilcoxon_res: Dict[str, Any] = {"stat": None, "p_value": None, "note": "Insufficient paired samples."}
    if "unet_binary_dice" in df_img and "baseline_dice" in df_img:
        paired = df_img[["unet_binary_dice", "baseline_dice"]].dropna()
        if len(paired) >= 2:
            diffs = paired["unet_binary_dice"] - paired["baseline_dice"]
            if np.any(diffs != 0):
                w_stat, p_val = wilcoxon(paired["unet_binary_dice"], paired["baseline_dice"])
                sig = "statistically significant (p < 0.05)" if p_val < 0.05 else "not significant (p >= 0.05)"
                wilcoxon_res = {
                    "n_pairs": int(len(paired)),
                    "mean_diff": round(float(diffs.mean()), 4),
                    "stat": round(float(w_stat), 4),
                    "p_value": float(p_val),
                    "note": f"Wilcoxon signed-rank test: {sig} (p={p_val:.2e}).",
                }

    # Aggregate metric dictionary
    metric_keys = [
        "unet_binary_dice", "unet_binary_iou", "unet_binary_precision", "unet_binary_recall",
        "unet_binary_hd95_px", "unet_binary_hd95_mm",
        "unet_solid_bone_dice", "unet_solid_bone_iou",
        "multi_mean_dice", "multi_mean_iou",
        "unet_femur_l_dice", "unet_femur_r_dice",
        "baseline_dice", "baseline_iou", "baseline_precision", "baseline_recall",
        "baseline_hd95_px", "baseline_hd95_mm",
        "baseline_femur_l_dice", "baseline_femur_r_dice",
        "mean_landmark_err_px", "mean_landmark_err_mm",
    ]
    aggregates: Dict[str, Any] = {}
    for k in metric_keys:
        if k in df_img:
            aggregates[k] = _aggregate_stats(df_img[k].tolist(), seed=seed)

    # Save unet_vs_baseline.csv + chart
    comp_rows = []
    for m_label, u_key, b_key in [
        ("Binary Bone Dice (vs _gtmask)", "unet_binary_dice", "baseline_dice"),
        ("Binary Bone IoU (vs _gtmask)", "unet_binary_iou", "baseline_iou"),
        ("Femur Left Dice (class 3)", "unet_femur_l_dice", "baseline_femur_l_dice"),
        ("Femur Right Dice (class 4)", "unet_femur_r_dice", "baseline_femur_r_dice"),
    ]:
        u_agg = aggregates.get(u_key, {})
        b_agg = aggregates.get(b_key, {})
        comp_rows.append({
            "metric": m_label,
            "unet_mean": u_agg.get("mean"),
            "unet_std": u_agg.get("std"),
            "baseline_mean": b_agg.get("mean"),
            "baseline_std": b_agg.get("std"),
        })
    df_comp = pd.DataFrame(comp_rows)
    df_comp.to_csv(out_dir / "unet_vs_baseline.csv", index=False)

    # Chart 1: U-Net vs Baseline grouped bar chart with error bars
    fig, ax = plt.subplots(figsize=(7.5, 4.4), dpi=150)
    x = np.arange(len(df_comp))
    w_bar = 0.35
    u_means = [v if v is not None else 0.0 for v in df_comp["unet_mean"]]
    u_stds = [v if v is not None else 0.0 for v in df_comp["unet_std"]]
    b_means = [v if v is not None else 0.0 for v in df_comp["baseline_mean"]]
    b_stds = [v if v is not None else 0.0 for v in df_comp["baseline_std"]]

    bars1 = ax.bar(x - w_bar / 2, u_means, w_bar, yerr=u_stds, capsize=4, label="MONAI 2D U-Net", color="#0284C7")
    bars2 = ax.bar(x + w_bar / 2, b_means, w_bar, yerr=b_stds, capsize=4, label="Classical Baseline (Otsu)", color="#94A3B8")
    ax.set_ylabel("Score (0 - 1)")
    ax.set_title(f"U-Net vs Classical Baseline ({split} split, n={len(df_img)})")
    ax.set_xticks(x)
    ax.set_xticklabels(df_comp["metric"], rotation=12, ha="right", fontsize=8.5)
    ax.set_ylim(0, 1.12)
    ax.legend(frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for bars in (bars1, bars2):
        for bar in bars:
            val = bar.get_height()
            ax.annotate(f"{val:.3f}", xy=(bar.get_x() + bar.get_width() / 2, val),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out_dir / "unet_vs_baseline.png")
    plt.close(fig)

    # Chart 2: Per-class Dice horizontal bar chart (sorted)
    if not df_cls_summary.empty:
        df_plot = df_cls_summary.dropna(subset=["mean_dice"]).sort_values("mean_dice", ascending=True)
        fig, ax = plt.subplots(figsize=(7.5, 5.5), dpi=150)
        y_pos = np.arange(len(df_plot))
        ax.barh(y_pos, df_plot["mean_dice"], xerr=df_plot["std_dice"], capsize=3, color="#0284C7", alpha=0.9)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(df_plot["class_name"], fontsize=8.5)
        ax.set_xlabel("Mean Dice (DSC)")
        ax.set_xlim(0, 1.08)
        ax.set_title(f"19-Class Per-Structure Dice ({split} split, n={len(df_img)})")
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        for yp, val in zip(y_pos, df_plot["mean_dice"]):
            ax.text(min(1.02, val + 0.015), yp, f"{val:.3f}", va="center", fontsize=7.5)
        fig.tight_layout()
        fig.savefig(out_dir / "per_class_dice.png")
        plt.close(fig)

    # Save 3 worst images per metric (TP=green, FP=red, FN=blue)
    worst_records: Dict[str, List[str]] = {}
    for m_key, pred_field, gt_field in [
        ("unet_binary_dice", "bin_pred", "gt_bin"),
        ("unet_solid_bone_dice", "solid_pred", "gt_solid"),
        ("multi_mean_dice", "solid_pred", "gt_solid"),
    ]:
        valid_cands = [c for c in worst_candidates if c.get(m_key) is not None and c.get(pred_field) is not None and c.get(gt_field) is not None]
        valid_cands.sort(key=lambda c: float(c[m_key]))
        saved_names = []
        for rank, c in enumerate(valid_cands[:3], 1):
            ov = render_tp_fp_fn_overlay(c["img_gray"], c[pred_field], c[gt_field])
            fname = f"worst_{m_key}_{rank}_{c['case_id'][:18]}.png"
            cv2.imwrite(str(worst_dir / fname), ov)
            saved_names.append(fname)
        worst_records[m_key] = saved_names

    # Build summary.json
    side_ok_rate = float(df_img["side_label_ok"].mean()) if "side_label_ok" in df_img and not df_img["side_label_ok"].empty else None
    summary: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit_hash(),
        "config": {
            "data_root": str(data_root),
            "split": split,
            "n_images": int(len(df_img)),
            "models_mode": models_mode,
            "use_ultra": bool(use_ultra),
            "use_tta": bool(use_tta),
            "scales": eff_scales,
            "seed": int(seed),
            "pixel_spacing_mm": float(pixel_spacing_mm),
            "pixel_spacing_assumption": "Assumes fixed detector spacing when DICOM PixelSpacing is absent.",
            "device": str(device),
        },
        "checkpoints": {
            "binary_ckpt": BINARY_CKPT.name,
            "binary_sha256": file_sha256(BINARY_CKPT),
            "pelvis_ckpt": PELVIS_CKPT.name,
            "pelvis_sha256": file_sha256(PELVIS_CKPT),
        },
        "library_versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "monai": monai.__version__,
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
        },
        "aggregates": aggregates,
        "side_labelling_accuracy": round(side_ok_rate, 4) if side_ok_rate is not None else None,
        "wilcoxon_unet_vs_baseline": wilcoxon_res,
        "timing_summary": timing_summary_rows,
        "worst_cases": worst_records,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Write human-readable report.md
    _write_markdown_report(out_dir / "report.md", summary, df_cls_summary, df_timing_summary)
    return summary


def _write_markdown_report(
    report_path: Path,
    summary: Dict[str, Any],
    df_cls: pd.DataFrame,
    df_timing: pd.DataFrame,
) -> None:
    cfg = summary["config"]
    aggs = summary["aggregates"]
    wil = summary["wilcoxon_unet_vs_baseline"]

    lines = [
        f"# Segmentation & Localisation Evaluation Report (`{cfg['split']}` split)",
        "",
        "> **Research Visualization Only:** Metrics below quantify segmentation and anatomical landmark agreement against ground-truth labels on research data. No clinical or osteoporosis diagnosis is performed.",
        "",
        "## Configuration & Caveats",
        f"- **Images Evaluated**: `n = {cfg['n_images']}` (small held-out cohort — interpret confidence intervals accordingly).",
        f"- **Device / Commit**: `{cfg['device']}` | Git `{summary['git_commit']}` | Seed `{cfg['seed']}`",
        f"- **Settings**: `models={cfg['models_mode']}`, `ultra={cfg['use_ultra']}`, `tta={cfg['use_tta']}`, `scales={cfg['scales']}`",
        f"- **Pixel Spacing Assumption**: `{cfg['pixel_spacing_mm']} mm/px` (assumed when DICOM `PixelSpacing` is absent).",
        "- **Binary vs Solid-Bone Definition**: `unet_binary_dice` compares `best_bone_v2.pt` directly against `*_gtmask.png` (which includes `PelvicBrim`). `unet_solid_bone_dice` excludes class `13` (`PelvicBrim`) from both 19-class prediction and `*_gtmask19.png`.",
        "",
        "## Aggregate Metrics",
        "| Metric | Mean | Std | Median | Min | Max | 95% Bootstrap CI |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for k, v in aggs.items():
        if v.get("mean") is None:
            continue
        lines.append(
            f"| `{k}` | {v['mean']:.4f} | {v['std']:.4f} | {v['median']:.4f} | {v['min']:.4f} | {v['max']:.4f} | [{v['ci95_low']:.4f}, {v['ci95_high']:.4f}] |"
        )

    lines.extend([
        "",
        "## Paired Comparison (U-Net vs. Classical Baseline)",
        f"- {wil.get('note', 'N/A')}",
        "",
        "## Per-Class 19-Class Results (Classes 1–18, Background Excluded)",
        "| ID | Structure | Mean Dice | Std Dice | Mean IoU | GT Images | FP-Only |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ])
    if not df_cls.empty:
        for _, r in df_cls.iterrows():
            md = f"{r['mean_dice']:.4f}" if pd.notna(r["mean_dice"]) else "NaN"
            sd = f"{r['std_dice']:.4f}" if pd.notna(r["std_dice"]) else "-"
            mi = f"{r['mean_iou']:.4f}" if pd.notna(r["mean_iou"]) else "NaN"
            lines.append(
                f"| {int(r['class_id'])} | {r['class_name']} | {md} | {sd} | {mi} | {int(r['present_in_gt_count'])} | {int(r['false_positive_only_count'])} |"
            )

    lines.extend([
        "",
        "## Mean Stage Timing (ms)",
        "| Stage | Mean (ms) | Std (ms) |",
        "|---|---:|---:|",
    ])
    for _, r in df_timing.iterrows():
        lines.append(f"| `{r['stage']}` | {r['mean_ms']:.2f} | {r['std_ms']:.2f} |")

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproducible segmentation evaluation CLI.")
    parser.add_argument("--data-root", type=Path, default=DATA_PELVIS_V5)
    parser.add_argument("--split", type=str, default="test", choices=["test", "valid", "train"])
    parser.add_argument("--models", type=str, default="both", choices=["both", "binary", "multi"])
    parser.add_argument("--ultra", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--tta", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--scales", type=int, nargs="+", default=None)
    parser.add_argument("--out-dir", type=Path, default=EVAL_DIR)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pixel-spacing", type=float, default=DEFAULT_PIXEL_SPACING_MM)
    args = parser.parse_args()

    summary = run_evaluation(
        data_root=args.data_root,
        split=args.split,
        models_mode=args.models,
        use_ultra=args.ultra,
        use_tta=args.tta,
        scales=args.scales,
        out_dir=args.out_dir,
        max_images=args.max_images,
        device_arg=args.device,
        seed=args.seed,
        pixel_spacing_mm=args.pixel_spacing,
    )
    print(json.dumps({
        "n_images": summary["config"]["n_images"],
        "device": summary["config"]["device"],
        "unet_binary_dice": summary["aggregates"].get("unet_binary_dice"),
        "unet_solid_bone_dice": summary["aggregates"].get("unet_solid_bone_dice"),
        "multi_mean_dice": summary["aggregates"].get("multi_mean_dice"),
        "baseline_dice": summary["aggregates"].get("baseline_dice"),
        "wilcoxon": summary["wilcoxon_unet_vs_baseline"],
    }, indent=2))


if __name__ == "__main__":
    main()
