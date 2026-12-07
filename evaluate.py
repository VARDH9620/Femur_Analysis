#!/usr/bin/env python3
"""
Held-Out Test Split Evaluation Script (Objectives 1-3).

Reports and saves to ``outputs/evaluation/``:
1. Segmentation Dice & IoU (MONAI 2D U-Net vs classical Otsu baseline) -> ``results.csv`` & bar chart.
2. Proximal-femur landmark/centroid error (px and mm) against ``*_gtmask19.png``.
3. Mean processing time per stage (preprocessing, segmentation, localisation, ROIs, QA).
4. Sample Objective 1 preprocessing comparison figure (``preprocessing_comparison.png``).
5. Full machine-readable summary -> ``evaluation_summary.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from monai.networks.nets import UNet

from localisation import compute_centroid_error, localise_proximal_femora
from medical_engine import compute_segmentation_metrics, evaluate_ai_qa_supervisor, CLASS_NAMES
from preprocessing import preprocess_pipeline, render_preprocessing_comparison
from roi import extract_side_rois_and_measurements
from segmentation import segment_baseline_threshold, segment_pelvis_with_confidence


BASE_DIR = Path(__file__).resolve().parent
MASTER_DIR = BASE_DIR / "proximal_femur_analysis_master"
CKPT_DIR = MASTER_DIR / "outputs" / "checkpoints"
DEFAULT_TEST_DIR = MASTER_DIR / "data" / "raw" / "pelvis_xray.v5i.coco" / "test"
DEFAULT_OUT_DIR = BASE_DIR / "outputs" / "evaluation"


def load_checkpoints(device: torch.device) -> Tuple[Optional[torch.nn.Module], Optional[torch.nn.Module]]:
    """Load the pre-trained MONAI binary and 19-class U-Net checkpoints."""
    bin_ckpt = CKPT_DIR / "best_bone_v2.pt"
    pelvis_ckpt = CKPT_DIR / "best_pelvis_v2.pt"

    bin_model = None
    if bin_ckpt.exists():
        ckpt = torch.load(bin_ckpt, map_location=device, weights_only=True)
        ch = ckpt.get("channels", (32, 64, 128, 256, 512))
        m = UNet(
            spatial_dims=2, in_channels=1, out_channels=2,
            channels=ch, strides=((2, 2), (2, 2), (2, 2), (2, 2)),
            num_res_units=2, dropout=0.15,
        ).to(device)
        m.load_state_dict(ckpt["model_state_dict"])
        m.eval()
        bin_model = m

    pelvis_model = None
    if pelvis_ckpt.exists():
        ckpt = torch.load(pelvis_ckpt, map_location=device, weights_only=True)
        ch = ckpt.get("channels", (32, 64, 128, 256, 512))
        m = UNet(
            spatial_dims=2, in_channels=1, out_channels=19,
            channels=ch, strides=((2, 2), (2, 2), (2, 2), (2, 2)),
            num_res_units=2, dropout=0.15,
        ).to(device)
        m.load_state_dict(ckpt["model_state_dict"])
        m.eval()
        pelvis_model = m

    return bin_model, pelvis_model


def run_evaluation(
    test_dir: Path = DEFAULT_TEST_DIR,
    output_dir: Path = DEFAULT_OUT_DIR,
    pixel_spacing_mm: float = 0.175,
    max_cases: Optional[int] = None,
    baseline_method: str = "otsu",
) -> Dict[str, Any]:
    """Execute end-to-end quantitative evaluation on the held-out test split."""
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bin_model, pelvis_model = load_checkpoints(device)

    test_files = sorted(
        p for p in test_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"} and "_gt" not in p.name
    )
    if max_cases is not None:
        test_files = test_files[:max_cases]

    rows: List[Dict[str, Any]] = []
    stage_timings: Dict[str, List[float]] = {
        "preprocessing_ms": [],
        "segmentation_unet_ms": [],
        "segmentation_baseline_ms": [],
        "localisation_ms": [],
        "roi_measurements_ms": [],
        "qa_supervisor_ms": [],
    }
    saved_sample_prep = False

    for tf in test_files:
        gt_bin_path = tf.with_name(f"{tf.stem}_gtmask.png")
        gt_19_path = tf.with_name(f"{tf.stem}_gtmask19.png")
        if not gt_bin_path.exists():
            continue

        img_gray = cv2.imread(str(tf), cv2.IMREAD_GRAYSCALE)
        gt_bin = cv2.imread(str(gt_bin_path), cv2.IMREAD_GRAYSCALE)
        gt_19 = cv2.imread(str(gt_19_path), cv2.IMREAD_GRAYSCALE) if gt_19_path.exists() else None
        if img_gray is None or gt_bin is None:
            continue
        h, w = img_gray.shape[:2]
        orig_bgr = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)

        # 1. Preprocessing timing
        t0 = time.perf_counter()
        prep = preprocess_pipeline(img_gray)
        prep_ms = (time.perf_counter() - t0) * 1000.0
        stage_timings["preprocessing_ms"].append(prep_ms)

        if not saved_sample_prep:
            comp_fig = render_preprocessing_comparison(
                prep["original"], prep["enhanced"], prep["artefact_report"]
            )
            cv2.imwrite(str(output_dir / "preprocessing_comparison.png"), comp_fig)
            saved_sample_prep = True

        # 2a. Baseline segmentation timing & metrics
        t1 = time.perf_counter()
        base_mask = segment_baseline_threshold(img_gray, method=baseline_method)
        base_ms = (time.perf_counter() - t1) * 1000.0
        stage_timings["segmentation_baseline_ms"].append(base_ms)
        base_dice, base_iou = compute_segmentation_metrics(base_mask, gt_bin)

        # 2b. U-Net segmentation timing & metrics
        t2 = time.perf_counter()
        seg_out = segment_pelvis_with_confidence(
            bin_model=bin_model,
            pelvis_model=pelvis_model,
            img_gray=img_gray,
            device=device,
            enable_ultra=(bin_model is not None),
            use_bilateral_tta=True,
        )
        unet_ms = (time.perf_counter() - t2) * 1000.0
        stage_timings["segmentation_unet_ms"].append(unet_ms)
        unet_dice, unet_iou = compute_segmentation_metrics(seg_out["bone_mask"], gt_bin)

        multi_mask = seg_out["multi_mask"]

        # 3. Localisation timing & centroid error
        t3 = time.perf_counter()
        loc = localise_proximal_femora(
            img_gray=img_gray,
            multi_mask=multi_mask,
            artefact_report=prep["artefact_report"],
        )
        loc_ms = (time.perf_counter() - t3) * 1000.0
        stage_timings["localisation_ms"].append(loc_ms)

        centroid_err = (
            compute_centroid_error(loc, gt_19, pixel_spacing_mm=pixel_spacing_mm)
            if gt_19 is not None
            else {"mean_error_px": None, "mean_error_mm": None, "per_side": {}}
        )

        # 4. ROI extraction & basic measurements timing
        t4 = time.perf_counter()
        _ = extract_side_rois_and_measurements(
            orig_bgr, multi_mask, pixel_spacing_mm=pixel_spacing_mm
        )
        roi_ms = (time.perf_counter() - t4) * 1000.0
        stage_timings["roi_measurements_ms"].append(roi_ms)

        # 5. AI QA timing
        t5 = time.perf_counter()
        bone_px = int(np.count_nonzero(seg_out["bone_mask"]))
        bone_pct = (bone_px / float(h * w)) * 100.0
        stats = {}
        for c in range(1, 19):
            c_idx = multi_mask == c
            a = int(np.count_nonzero(c_idx))
            stats[CLASS_NAMES[c]] = {"present": a > 0, "area": a}
        _ = evaluate_ai_qa_supervisor(stats, (h, w), multi_mask, bone_pct)
        qa_ms = (time.perf_counter() - t5) * 1000.0
        stage_timings["qa_supervisor_ms"].append(qa_ms)

        rows.append({
            "case_id": tf.stem,
            "unet_dice": round(unet_dice, 4),
            "unet_iou": round(unet_iou, 4),
            "unet_time_ms": round(unet_ms, 2),
            "baseline_dice": round(base_dice, 4),
            "baseline_iou": round(base_iou, 4),
            "baseline_time_ms": round(base_ms, 2),
            "centroid_error_px": centroid_err["mean_error_px"],
            "centroid_error_mm": centroid_err["mean_error_mm"],
            "right_seg_conf": seg_out["confidence"]["Right"]["confidence"],
            "left_seg_conf": seg_out["confidence"]["Left"]["confidence"],
            "preprocessing_ms": round(prep_ms, 2),
            "localisation_ms": round(loc_ms, 2),
            "roi_measurements_ms": round(roi_ms, 2),
            "qa_supervisor_ms": round(qa_ms, 2),
        })

    # Write results.csv
    csv_path = output_dir / "results.csv"
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    def _mean(key: str) -> Optional[float]:
        vals = [r[key] for r in rows if r.get(key) is not None]
        return round(float(np.mean(vals)), 4) if vals else None

    summary: Dict[str, Any] = {
        "n_cases": len(rows),
        "device": str(device),
        "pixel_spacing_mm": pixel_spacing_mm,
        "segmentation": {
            "unet_mean_dice": _mean("unet_dice"),
            "unet_mean_iou": _mean("unet_iou"),
            "baseline_mean_dice": _mean("baseline_dice"),
            "baseline_mean_iou": _mean("baseline_iou"),
        },
        "localisation": {
            "mean_centroid_error_px": _mean("centroid_error_px"),
            "mean_centroid_error_mm": _mean("centroid_error_mm"),
        },
        "mean_stage_times_ms": {
            k: round(float(np.mean(v)), 2) if v else 0.0
            for k, v in stage_timings.items()
        },
        "artifacts": {
            "results_csv": str(csv_path),
            "comparison_chart": str(output_dir / "segmentation_comparison.png"),
            "preprocessing_comparison": str(output_dir / "preprocessing_comparison.png"),
        },
    }

    # Save U-Net vs Baseline comparison bar chart
    fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=150)
    labels = ["Dice (DSC)", "IoU (Jaccard)"]
    u_vals = [summary["segmentation"]["unet_mean_dice"] or 0.0, summary["segmentation"]["unet_mean_iou"] or 0.0]
    b_vals = [summary["segmentation"]["baseline_mean_dice"] or 0.0, summary["segmentation"]["baseline_mean_iou"] or 0.0]
    x = np.arange(len(labels))
    w_bar = 0.34
    bars1 = ax.bar(x - w_bar / 2, u_vals, w_bar, label="MONAI 2D U-Net", color="#0284C7")
    bars2 = ax.bar(x + w_bar / 2, b_vals, w_bar, label=f"Baseline ({baseline_method.upper()})", color="#94A3B8")
    ax.set_ylabel("Score (0 - 1)")
    ax.set_title(f"Held-Out Test Split: U-Net vs Baseline (n={len(rows)})")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.08)
    ax.legend(frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for bars in (bars1, bars2):
        for bar in bars:
            val = bar.get_height()
            ax.annotate(f"{val:.3f}", xy=(bar.get_x() + bar.get_width() / 2, val),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "segmentation_comparison.png")
    plt.close(fig)

    summary_path = output_dir / "evaluation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Objectives 1-3 on held-out test split.")
    parser.add_argument("--test-dir", type=Path, default=DEFAULT_TEST_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--pixel-spacing", type=float, default=0.175)
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--baseline-method", type=str, default="otsu", choices=["otsu", "adaptive"])
    args = parser.parse_args()

    summary = run_evaluation(
        test_dir=args.test_dir,
        output_dir=args.output_dir,
        pixel_spacing_mm=args.pixel_spacing,
        max_cases=args.max_cases,
        baseline_method=args.baseline_method,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
