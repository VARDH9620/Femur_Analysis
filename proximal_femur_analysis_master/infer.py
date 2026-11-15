#!/usr/bin/env python3
"""Batch inference & evaluation: run the trained model over a directory of
images, save multiclass masks + per-image JSON/CSV metrics, and report
aggregate Dice / HD95 against any available ground truth.

Usage::

    python infer.py --checkpoint outputs/checkpoints/best_model.pt
    python infer.py --input data/raw --output outputs/inference
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils.config import (load_config, setup_logging, seed_everything,
                          get_device, project_root)
from data.dataloader import discover_pairs, IMAGE_EXTS
from data.transforms import infer_transforms, IMAGE_KEY, val_transforms, \
    LABEL_KEY, CLASS_NAMES, NUM_CLASSES
from models.segmenter import build_model, load_checkpoint, Metrics
from models.postprocess import full_postprocess
from utils.visualization import render_final_figure, save_image
from analysis.calibration import calibration_for
from analysis.geometry import compute_morphometry, CircleFit, largest_contour

logger = logging.getLogger("infer")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Batch inference")
    p.add_argument("--config", default=None)
    p.add_argument("--checkpoint", required=True,
                   help="Path to .pt checkpoint")
    p.add_argument("--input", default=None,
                   help="Input dir (defaults to cfg.paths.data_root)")
    p.add_argument("--output", default=None,
                   help="Output dir (defaults to cfg.paths.output_dir/inference)")
    p.add_argument("--device", default=None)
    p.add_argument("--mm-per-pixel", type=float, default=None,
                   help="Override calibration mm/px")
    p.add_argument("--max-images", type=int, default=None)
    p.add_argument("--log-level", default="INFO")
    return p.parse_args()


def _read_original(path: str) -> np.ndarray:
    """Read an image as grayscale uint8 (or HxW float)."""
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        img = np.array(Image.open(path))
    if img.ndim == 3:
        # collapse to grayscale
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def _load_label(path: str) -> Optional[np.ndarray]:
    if not path or not os.path.exists(path):
        return None
    lbl = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if lbl is None:
        return None
    if lbl.ndim == 3:
        lbl = cv2.cvtColor(lbl, cv2.COLOR_BGR2GRAY)
    return lbl


def _resize_mask(mask: np.ndarray, shape) -> np.ndarray:
    """Nearest-neighbour resize of an integer mask."""
    return cv2.resize(mask.astype(np.uint8), (shape[1], shape[0]),
                      interpolation=cv2.INTER_NEAREST).astype(np.int32)


def _label_to_classmap(lbl: np.ndarray) -> np.ndarray:
    """Normalise a raw label PNG into the 0..NUM_CLASSES-1 integer map.

    The repo's GT masks are binary (0/255) -> treat nonzero as class 1
    (femoral head) so it can be scored against predictions.
    """
    out = np.zeros_like(lbl, dtype=np.int32)
    if lbl.max() > NUM_CLASSES - 1:
        # Binary 0/255 mask: nonzero = femoral head.
        out[lbl > 0] = 1
    else:
        out = lbl.astype(np.int32)
    return out


def run_inference(model, device, cfg: dict, items, args) -> List[Dict[str, Any]]:
    """Run the model over a list of image paths and collect results."""
    tfm = infer_transforms(cfg)
    post_cfg = cfg["postprocess"]
    morph_cfg = cfg["morphometry"]
    cal_cfg = cfg["calibration"]
    results: List[Dict[str, Any]] = []

    for it in items:
        path = it.image
        logger.info("Inferring %s", Path(path).name)
        cal = calibration_for(
            path,
            default_mm_per_pixel=cal_cfg["default_mm_per_pixel"],
            allow_default_fallback=cal_cfg["allow_default_fallback"],
            non_square_policy=cal_cfg["non_square_policy"],
            user_mm_per_pixel=args.mm_per_pixel,
        )
        original = _read_original(path)

        # Build MONAI input.
        sample = {IMAGE_KEY: path}
        try:
            data = tfm(sample)
        except Exception as exc:
            logger.error("Transform failed on %s: %s", path, exc)
            results.append({"image": path, "error": str(exc)})
            continue
        img_t = data[IMAGE_KEY].to(device).float()
        if img_t.dim() == 3:
            img_t = img_t.unsqueeze(0)  # (1, C, H, W)

        with torch.no_grad():
            logits = model(img_t)
        mask = full_postprocess(
            logits,
            do_keep_largest=post_cfg["keep_largest_component"],
            do_fill_holes=post_cfg["fill_holes"],
            closing_radius=post_cfg["morph_closing_radius"],
        )
        # Resize mask back to original resolution.
        mask_full = _resize_mask(mask, original.shape)

        # ---- Per-side morphometry of the femoral head ---------------------
        per_image = {
            "image": path,
            "image_id": it.id,
            "mm_per_pixel": cal.mm_per_pixel,
            "calibration_source": cal.source,
            "shape": list(original.shape),
            "sides": {},
        }
        # If GT JSON exists, read its laterality info for richer reporting.
        side_infos = _gt_side_infos(path)
        sides = side_infos or {"head": None}
        # We fit a single femoral-head mask here; if two heads are present,
        # split via connected components.
        head_mask = (mask_full == 1).astype(np.uint8)
        head_comps = _split_components(head_mask)

        for idx, comp_mask in enumerate(head_comps):
            if comp_mask.sum() < morph_cfg["min_contour_points"]:
                continue
            side_key = list(side_infos.keys())[idx] if side_infos else \
                f"region_{idx}"
            try:
                morph = compute_morphometry(
                    comp_mask, cal,
                    fitter=morph_cfg["fitter"],
                    exclude_neck_fraction=morph_cfg["exclude_neck_fraction"],
                    min_contour_points=morph_cfg["min_contour_points"],
                    ransac_kwargs=morph_cfg.get("ransac", {}),
                    circularity_warning_threshold=morph_cfg[
                        "circularity_warning_threshold"],
                )
            except Exception as exc:
                logger.warning("Morphometry failed on %s side %s: %s",
                               it.id, side_key, exc)
                continue
            md = morph.to_dict()
            md["side"] = side_key
            per_image["sides"][side_key] = md
            # Save overlay figure.
            try:
                fit = CircleFit(
                    center=morph.center_px,
                    radius=morph.radius_px,
                    rms_residual=morph.rms_residual_px,
                    n_inliers=morph.n_contour_points,
                    method=morph.fit_method,
                )
                # Build a single-class mask for the visualisation.
                vis_mask = np.zeros_like(mask_full)
                vis_mask[comp_mask > 0] = 1
                fig = render_final_figure(
                    original, vis_mask, fit, morph,
                    side=side_key,
                    mm_per_pixel=cal.mm_per_pixel,
                )
                out_dir = Path(args.output) / "figures"
                fig_name = f"{it.id}_{side_key}_overlay.png"
                save_image(fig, out_dir / fig_name)
            except Exception as exc:
                logger.warning("Visualisation failed on %s/%s: %s",
                               it.id, side_key, exc)

        # Save raw multiclass mask.
        mask_out = Path(args.output) / "masks" / f"{it.id}_mask.png"
        mask_out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(mask_out), mask_full.astype(np.uint8))

        # Optional GT evaluation.
        gt = _load_label(it.label) if it.label else None
        if gt is not None:
            gt_classes = _label_to_classmap(gt)
            gt_resized = _resize_mask(gt_classes, original.shape)
            try:
                metrics = _eval_metrics(mask_full, gt_resized)
                per_image["metrics"] = metrics
                logger.info("  Dice=%.3f HD95=%.2f",
                            metrics.get("dice_mean", 0.0),
                            metrics.get("hd95_mean", 0.0))
            except Exception as exc:
                logger.warning("Metric eval failed: %s", exc)
        results.append(per_image)
    return results


def _gt_side_infos(image_path: str) -> Dict[str, Any]:
    """Load laterality info from a sibling *_gt.json if present."""
    p = Path(image_path)
    gt_json = p.with_name(p.stem + "_gt.json")
    if not gt_json.exists():
        return {}
    try:
        data = json.loads(gt_json.read_text())
        return data.get("sides", {})
    except Exception:
        return {}


def _split_components(binary: np.ndarray) -> List[np.ndarray]:
    """Split a binary mask into per-connected-component masks sorted left->right."""
    num, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary.astype(np.uint8), connectivity=8)
    if num <= 1:
        return [binary]
    comps = []
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] < 30:
            continue
        comps.append((labels == i).astype(np.uint8))
    # Sort by x centroid (left -> right) for stable side labeling.
    def _cx(m):
        ys, xs = np.where(m > 0)
        return float(xs.mean()) if xs.size else 0.0
    comps.sort(key=_cx)
    return comps


def _eval_metrics(pred: np.ndarray, gt: np.ndarray) -> Dict[str, float]:
    """Compute per-class Dice + HD95 between two (H,W) integer masks."""
    metrics = Metrics.from_config({"dummy": True})
    metrics.reset()
    n_cls = len(CLASS_NAMES)
    pred_oh = torch.zeros((n_cls, *pred.shape), dtype=torch.float32)
    gt_oh = torch.zeros((n_cls, *gt.shape), dtype=torch.float32)
    for c in range(n_cls):
        pred_oh[c] = torch.from_numpy((pred == c).astype(np.float32))
        gt_oh[c] = torch.from_numpy((gt == c).astype(np.float32))
    metrics.update(pred_oh, gt_oh)
    return metrics.aggregate()


def write_outputs(results: List[Dict[str, Any]], args) -> None:
    """Write per-image JSON, aggregate CSV and aggregate JSON."""
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    # Per-image detailed JSON.
    (out / "results.json").write_text(json.dumps(results, indent=2))

    # Flat CSV of all per-side morphometry rows.
    rows = []
    for r in results:
        base = {
            "image_id": r.get("image_id"),
            "image": r.get("image"),
            "mm_per_pixel": r.get("mm_per_pixel"),
            "calibration_source": r.get("calibration_source"),
        }
        if "metrics" in r:
            base.update({f"metric_{k}": v for k, v in r["metrics"].items()})
        sides = r.get("sides", {})
        if not sides:
            rows.append(base)
            continue
        for side, md in sides.items():
            row = dict(base)
            row["side"] = side
            for k, v in md.items():
                row[k] = v
            rows.append(row)
    if rows:
        keys = list({k for row in rows for k in row.keys()})
        # Stable column order.
        preferred = [
            "image_id", "side", "image", "mm_per_pixel", "calibration_source",
            "center_x_px", "center_y_px", "radius_px", "diameter_px",
            "radius_mm", "diameter_mm", "area_px2", "area_mm2",
            "perimeter_px", "perimeter_mm", "circularity",
            "rms_residual_px", "n_contour_points", "fit_method",
            "circularity_warning",
        ]
        keys = [k for k in preferred if k in keys] + \
               [k for k in keys if k not in preferred]
        with open(out / "results.csv", "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=keys)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: row.get(k, "") for k in keys})
    logger.info("Wrote results.json + results.csv to %s", out)


def main(args: argparse.Namespace) -> None:
    setup_logging(getattr(logging, args.log_level.upper(), logging.INFO))
    cfg = load_config(args.config)
    seed_everything(cfg["project"]["seed"])
    device = torch.device(args.device) if args.device else get_device()
    if args.input is None:
        args.input = cfg["paths"]["data_root"]
    if args.output is None:
        args.output = str(Path(cfg["paths"]["output_dir"]) / "inference")
    Path(args.output).mkdir(parents=True, exist_ok=True)

    items = discover_pairs(args.input)
    if args.max_images is not None:
        items = items[:args.max_images]
    logger.info("Running inference on %d images", len(items))

    model = build_model(cfg, device=device)
    load_checkpoint(model, args.checkpoint, device)
    model.eval()

    results = run_inference(model, device, cfg, items, args)
    write_outputs(results, args)


if __name__ == "__main__":
    main(parse_args())
