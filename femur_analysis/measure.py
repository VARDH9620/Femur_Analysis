#!/usr/bin/env python3
"""Morphometric measurement entrypoint.

Runs on either:
  - a single image + a pre-existing binary/segmentation mask, OR
  - a single image where the femoral-head mask is produced on-the-fly by the
    trained segmentation model (``--checkpoint``).

Computes radius, diameter, area, perimeter and sphericity of the femoral
head in both pixel and millimetre units and writes ``<id>_measurements.json``
and ``<id>_overlay.png``.

Usage::

    # From a trained model checkpoint
    python measure.py --input image.png --checkpoint outputs/checkpoints/best_model.pt

    # From a pre-segmented mask (binary 0/255)
    python measure.py --input image.png --mask image_gtmask.png --mm-per-pixel 0.143

    # Directory batch
    python measure.py --input dir/ --checkpoint best.pt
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
                          get_device)
from data.transforms import infer_transforms, IMAGE_KEY, CLASS_NAMES
from models.segmenter import build_model, load_checkpoint
from models.postprocess import full_postprocess
from analysis.calibration import calibration_for
from analysis.geometry import (compute_morphometry, CircleFit, GeometryError,
                                fill_holes, largest_contour, morphological_closing)
from utils.visualization import render_final_figure, save_image

logger = logging.getLogger("measure")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Femoral head morphometry")
    p.add_argument("--config", default=None)
    p.add_argument("--input", required=True,
                   help="Single image file or directory")
    p.add_argument("--mask", default=None,
                   help="Binary mask PNG (single-image mode only)")
    p.add_argument("--checkpoint", default=None,
                   help="Trained model .pt (if no --mask provided)")
    p.add_argument("--output", default=None,
                   help="Output dir (default outputs/measurements)")
    p.add_argument("--mm-per-pixel", type=float, default=None,
                   help="Override calibration mm/px")
    p.add_argument("--fitter", default=None,
                   help="Circle fitter: taubin|pratt|ransac|centroid")
    p.add_argument("--device", default=None)
    p.add_argument("--no-overlay", action="store_true",
                   help="Skip generating the overlay PNG")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args()


def _read_image(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        img = np.array(Image.open(path))
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def _read_mask(path: str) -> np.ndarray:
    m = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if m is None:
        m = np.array(Image.open(path))
    if m.ndim == 3:
        m = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY)
    # Accept 0/255 binary OR 0..3 class map.
    return m


def _mask_to_head(mask: np.ndarray) -> np.ndarray:
    """Return a binary mask of the femoral-head pixels."""
    if mask.max() == 255:
        return (mask > 0).astype(np.uint8)
    # Class map: 1 == femoral head.
    return (mask == 1).astype(np.uint8)


def _segment_with_model(image_path: str, model, device, cfg: dict) -> np.ndarray:
    """Run the trained model on a single image -> full-res multiclass mask."""
    tfm = infer_transforms(cfg)
    data = tfm({IMAGE_KEY: image_path})
    img_t = data[IMAGE_KEY].to(device).float()
    if img_t.dim() == 3:
        img_t = img_t.unsqueeze(0)
    with torch.no_grad():
        logits = model(img_t)
    pp = cfg["postprocess"]
    mask = full_postprocess(logits,
                            do_keep_largest=pp["keep_largest_component"],
                            do_fill_holes=pp["fill_holes"],
                            closing_radius=pp["morph_closing_radius"])
    original = _read_image(image_path)
    return cv2.resize(mask.astype(np.uint8),
                     (original.shape[1], original.shape[0]),
                     interpolation=cv2.INTER_NEAREST).astype(np.int32)


def _split_components(binary: np.ndarray) -> List[np.ndarray]:
    num, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary.astype(np.uint8), connectivity=8)
    comps = []
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] < 30:
            continue
        comps.append((labels == i).astype(np.uint8))
    def _cx(m):
        ys, xs = np.where(m > 0)
        return float(xs.mean()) if xs.size else 0.0
    comps.sort(key=_cx)
    return comps


def measure_one(image_path: str,
                head_binary: np.ndarray,
                calibration,
                cfg: dict,
                args,
                out_dir: Path,
                original: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Compute morphometry for a single femoral-head binary mask.

    Returns the result dict (without writing the file).
    """
    morph_cfg = cfg["morphometry"]
    fitter = args.fitter or morph_cfg["fitter"]
    result: Dict[str, Any] = {
        "image": image_path,
        "image_id": Path(image_path).stem,
        "mm_per_pixel": calibration.mm_per_pixel,
        "calibration_source": calibration.source,
    }
    comps = _split_components(head_binary)
    if not comps:
        result["error"] = "No femoral-head pixels found"
        return result
    result["sides"] = {}
    # Try to enrich with GT laterality labels if present.
    gt_sides = _gt_side_infos(image_path)
    side_keys = list(gt_sides.keys()) if gt_sides else \
        [f"region_{i}" for i in range(len(comps))]
    for idx, comp_mask in enumerate(comps):
        side_key = side_keys[idx] if idx < len(side_keys) else f"region_{idx}"
        try:
            morph = compute_morphometry(
                comp_mask, calibration,
                fitter=fitter,
                exclude_neck_fraction=morph_cfg["exclude_neck_fraction"],
                min_contour_points=morph_cfg["min_contour_points"],
                ransac_kwargs=morph_cfg.get("ransac", {}),
                circularity_warning_threshold=morph_cfg[
                    "circularity_warning_threshold"],
            )
        except GeometryError as exc:
            result["sides"][side_key] = {"error": str(exc)}
            continue
        md = morph.to_dict()
        md["side"] = side_key
        if gt_sides and side_key in gt_sides:
            md["gt_head_center"] = gt_sides[side_key].get("head_center")
            md["gt_head_radius_px"] = gt_sides[side_key].get("head_radius_eq_px")
        result["sides"][side_key] = md

        if not args.no_overlay and original is not None:
            try:
                fit = CircleFit(
                    center=morph.center_px,
                    radius=morph.radius_px,
                    rms_residual=morph.rms_residual_px,
                    n_inliers=morph.n_contour_points,
                    method=morph.fit_method,
                )
                vis_mask = np.zeros(original.shape[:2], dtype=np.int32)
                vis_mask[comp_mask > 0] = 1
                fig = render_final_figure(
                    original, vis_mask, fit, morph,
                    side=side_key,
                    mm_per_pixel=calibration.mm_per_pixel,
                )
                save_image(fig, out_dir / f"{result['image_id']}_"
                            f"{side_key}_overlay.png")
            except Exception as exc:
                logger.warning("Visualisation failed for %s/%s: %s",
                               result["image_id"], side_key, exc)
    return result


def _gt_side_infos(image_path: str) -> Dict[str, Any]:
    p = Path(image_path)
    gt_json = p.with_name(p.stem + "_gt.json")
    if not gt_json.exists():
        return {}
    try:
        return json.loads(gt_json.read_text()).get("sides", {})
    except Exception:
        return {}


def _write_outputs(results: List[Dict[str, Any]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2,
                                                     default=str))
    # Flat CSV
    rows = []
    for r in results:
        base = {"image_id": r.get("image_id"), "image": r.get("image"),
                "mm_per_pixel": r.get("mm_per_pixel"),
                "calibration_source": r.get("calibration_source")}
        for side, md in r.get("sides", {}).items():
            row = dict(base)
            row["side"] = side
            for k, v in md.items():
                row[k] = v
            rows.append(row)
    if rows:
        keys = list({k for row in rows for k in row.keys()})
        preferred = [
            "image_id", "side", "image", "mm_per_pixel",
            "calibration_source", "center_x_px", "center_y_px",
            "radius_px", "diameter_px", "radius_mm", "diameter_mm",
            "area_px2", "area_mm2", "perimeter_px", "perimeter_mm",
            "circularity", "rms_residual_px", "n_contour_points",
            "fit_method", "circularity_warning",
            "gt_head_center", "gt_head_radius_px",
        ]
        keys = [k for k in preferred if k in keys] + \
               [k for k in keys if k not in preferred]
        with open(out_dir / "results.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            for row in rows:
                w.writerow({k: row.get(k, "") for k in keys})
    logger.info("Wrote results.json + results.csv to %s", out_dir)


def main(args: argparse.Namespace) -> None:
    setup_logging(getattr(logging, args.log_level.upper(), logging.INFO))
    cfg = load_config(args.config)
    seed_everything(cfg["project"]["seed"])
    device = torch.device(args.device) if args.device else get_device()

    out_dir = Path(args.output) if args.output else \
        Path(cfg["paths"]["output_dir"]) / "measurements"

    model = None
    if args.checkpoint:
        model = build_model(cfg, device=device)
        load_checkpoint(model, args.checkpoint, device)
        model.eval()

    # Collect inputs.
    in_path = Path(args.input)
    if in_path.is_dir():
        items = []
        for p in sorted(in_path.iterdir()):
            if p.suffix.lower() not in (".png", ".jpg", ".jpeg", ".tif",
                                         ".tiff", ".bmp", ".dcm", ".dicom"):
                continue
            if p.name.endswith("_gtmask.png") or p.name.endswith("_gtmask4.png") \
                    or p.name.endswith("_mask.png"):
                continue
            items.append(p)
    else:
        items = [in_path]

    results = []
    for ip in items:
        logger.info("Measuring %s", ip.name)
        cal = calibration_for(
            str(ip),
            default_mm_per_pixel=cfg["calibration"]["default_mm_per_pixel"],
            allow_default_fallback=cfg["calibration"]["allow_default_fallback"],
            non_square_policy=cfg["calibration"]["non_square_policy"],
            user_mm_per_pixel=args.mm_per_pixel,
        )
        original = _read_image(str(ip))
        # Mask resolution: explicit --mask (single-image), sibling GT mask
        # (directory mode without checkpoint), or model inference.
        mask_path = None
        if args.mask and not in_path.is_dir():
            mask_path = args.mask
        elif in_path.is_dir() and model is None:
            # Auto-discover sibling GT mask.
            for cand in (ip.with_name(f"{ip.stem}_gtmask4.png"),
                         ip.with_name(f"{ip.stem}_gtmask.png"),
                         ip.with_name(f"{ip.stem}_mask.png")):
                if cand.exists():
                    mask_path = str(cand)
                    break
        if mask_path is not None:
            raw_mask = _read_mask(mask_path)
            if raw_mask.shape != original.shape:
                raw_mask = cv2.resize(raw_mask, (original.shape[1],
                                                  original.shape[0]),
                                       interpolation=cv2.INTER_NEAREST)
            head = _mask_to_head(raw_mask)
        elif model is not None:
            multi = _segment_with_model(str(ip), model, device, cfg)
            head = _mask_to_head(multi)
        else:
            logger.error("Need either --mask or --checkpoint for %s", ip)
            continue
        res = measure_one(str(ip), head, cal, cfg, args, out_dir, original)
        results.append(res)
    _write_outputs(results, out_dir)


if __name__ == "__main__":
    main(parse_args())
