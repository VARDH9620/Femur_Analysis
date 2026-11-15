"""
End-to-end executed demonstration on the synthetic phantom dataset.

This script is the executable evidence behind Chapter 7 of the report:
it generates the phantom dataset, runs the COMPLETE pipeline (Modules 1-6)
on every image, evaluates against ground truth, runs the CLAHE ablation
and writes all figures, CSV tables and the evaluation summary JSON.

Usage:
    python run_demo.py            # 12 phantoms, full evaluation
    python run_demo.py --quick    # 4 phantoms, smoke test
"""

import argparse
import json
import os
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from classical import settings
from classical import localization, roi_extraction, segmentation, \
    structural_analysis, visualization
from classical.pipeline import analyse_image
from classical.preprocessing import preprocess_array
from training import evaluate as ev
from training.synthetic_phantom import build_femur, generate_dataset

settings.ensure_output_dirs()
FIG = settings.FIGURES_DIR


def gt_femur_mask(gt_side, shape):
    """Rebuild the exact GT mask for one side from the phantom params."""
    mask, _ = build_femur(shape, gt_side["head_center"], gt_side["rh_px"],
                          gt_side["neck_width_px"],
                          gt_side["neck_shaft_angle_deg"], gt_side["side"])
    return mask


def xywh_to_xyxy(box):
    x, y, w, h = box
    return [float(x), float(y), float(x + w), float(y + h)]


def texture_panel(crop, decomposition, path):
    """Trabecular ROI visual panel: ROI crop, LBP map, skeleton overlay."""
    from skimage.feature import local_binary_pattern
    from skimage.morphology import skeletonize
    from classical.structural_analysis import _trabecular_binary

    trab = decomposition["trabecular_mask"]
    lbp = local_binary_pattern(crop, settings.LBP_P, settings.LBP_R,
                               method=settings.LBP_METHOD)
    bone = _trabecular_binary(crop, trab)
    skel = skeletonize(bone > 0).astype(np.uint8) * 255 if bone is not None \
        else np.zeros_like(crop)
    visualization.save_panel(
        [crop, lbp, skel],
        ["Trabecular ROI (CLAHE crop)", "LBP P=8 R=1", "Trabecular skeleton"],
        path, ncols=3, figsize=(9.6, 3.6))


def annotate_anatomy(image, gt, path):
    """Label the proximal-femur anatomical structures on a phantom
    (patient-anatomical sides; standard radiological display)."""
    vis = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, th = 0.62, 1

    def put_label(text, org, color):
        cv2.putText(vis, text, org, font, scale, (255, 255, 255),
                    th + 3, cv2.LINE_AA)
        cv2.putText(vis, text, org, font, scale, color, th, cv2.LINE_AA)

    for side in ("Right", "Left"):
        p = gt["sides"][side]
        hx, hy = p["head_center"]
        u = np.array(p["neck_axis_unit"])
        jx, jy = p["junction"]
        w = p["neck_width_px"]
        sign = -1 if side == "Right" else +1     # lateral direction
        color = (70, 170, 255) if side == "Right" else (60, 200, 120)

        # anatomical overlays
        cv2.circle(vis, (int(hx), int(hy)), int(p["head_radius_eq_px"]),
                   color, 2)
        cv2.line(vis, (int(hx), int(hy)), (int(jx), int(jy)), color, 2)
        cv2.line(vis, (int(jx), int(jy)),
                 (int(jx), int(jy) + 190), color, 2)

        neck_mid = (hx + 0.55 * (jx - hx), hy + 0.55 * (jy - hy))
        lesser = (jx - sign * 0.55 * w * (-u[0]) - sign * 0.5 * w,
                  jy + 0.65 * w)
        anchors = [
            ((hx, hy - 0.35 * p["head_radius_eq_px"]), "Femoral head",
             hy - 30),
            (neck_mid, "Femoral neck", int(neck_mid[1])),
            ((jx + sign * 0.9 * w, jy - 0.2 * w), "Greater trochanter",
             int(jy - 0.2 * w) - 24),
            (lesser, "Lesser trochanter", int(lesser[1]) + 6),
            ((jx, jy + 150), "Proximal shaft", int(jy + 150)),
        ]
        # keep labels on the lateral side, vertically de-collided
        ys = [int(y) for _, _, y in anchors]
        for i in range(1, len(ys)):
            if ys[i] - ys[i - 1] < 34:
                ys[i] = ys[i - 1] + 34
        for (anchor, text, _), ly in zip(anchors, ys):
            text_w = int(cv2.getTextSize(text, font, scale, th)[0][0])
            lx = (int(hx) - 40 - text_w) if side == "Right" else \
                (int(hx) + 40)
            lx = max(8, min(lx, 1010 - text_w))
            put_label(text, (lx, ly), color)
            cv2.line(vis, (lx + text_w + 6 if side == "Right"
                           else lx - 6, ly - 5),
                     (int(anchor[0]), int(anchor[1])), color, 1)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, vis)
    return path


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    n_images = 4 if args.quick else 12

    t_all = time.time()

    # ---------------- 1. dataset -----------------------------------------
    manifest = generate_dataset(settings.RAW_DIR, n_images=n_images, seed=42)
    print("Generated %d synthetic phantoms" % len(manifest))

    # ---------------- 2. full pipeline per image --------------------------
    records, loc_recs, seg_recs, meas_recs = [], [], [], []
    side_measurements = {"Left": [], "Right": []}
    timings = {"preprocess": 0.0, "localize": 0.0, "segment": 0.0,
               "roi": 0.0, "texture": 0.0}
    sample_results = None

    for stem in manifest:
        img_path = os.path.join(settings.RAW_DIR, stem + ".png")
        with open(os.path.join(settings.RAW_DIR, stem + "_gt.json")) as fh:
            gt = json.load(fh)
        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        H, W = image.shape

        t0 = time.time()
        preprocessed, pre_info = preprocess_array(image, use_clahe=True)
        timings["preprocess"] += time.time() - t0

        result = analyse_image(image, image_id=stem, run_exports=(stem ==
                                                                  manifest[0]))
        if sample_results is None:
            sample_results = result

        loc_rec, seg_rec, meas_rec = {}, [], {"Left": [], "Right": []}
        for side in ("Left", "Right"):
            gt_side = gt["sides"][side]
            gt_bbox = xywh_to_xyxy(gt_side["bbox_xywh"])
            det = result["detections"].get(side)
            loc_rec[side] = {"gt_bbox": gt_bbox,
                             "det_bbox": det["bbox_xyxy"] if det else None,
                             "status": "ok" if det else "missed"}
            sres = result["sides"].get(side, {})
            if sres.get("status") != "OK":
                continue
            # segmentation: map predicted crop mask into full-image frame
            x1, y1, x2, y2 = sres["crop_bbox"]
            full_pred = np.zeros((H, W), np.uint8)
            full_pred[y1:y2, x1:x2] = sres["mask"]
            gt_mask = gt_femur_mask(gt_side, (H, W))
            seg_rec.append({
                "iou": ev.iou_masks(full_pred, gt_mask),
                "dice": ev.dice_masks(full_pred, gt_mask)})
            meas_rec[side].append({
                "measured": sres["measurements"], "gt": gt_side})
            side_measurements[side].append(sres["measurements"])

        loc_recs.append(loc_rec)
        seg_recs.append(seg_rec)
        meas_recs.append(meas_rec)
        records.append({"image": stem, "quality":
                        result["quality"]["quality_status"],
                        "warnings": result["warnings"]})

    # ---------------- 3. CLAHE ablation (paired) --------------------------
    print("Running CLAHE ablation...")
    ablation = {"with_clahe": [], "without_clahe": []}
    for stem in manifest:
        img_path = os.path.join(settings.RAW_DIR, stem + ".png")
        with open(os.path.join(settings.RAW_DIR, stem + "_gt.json")) as fh:
            gt = json.load(fh)
        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        H, W = image.shape
        detector = localization.get_backend()
        seg_backend = segmentation.get_backend()
        for tag, use_clahe in (("with_clahe", True), ("without_clahe", False)):
            pre, _ = preprocess_array(image, use_clahe=use_clahe)
            detections, _ = detector.detect(pre)
            for side in ("Left", "Right"):
                det = detections.get(side)
                if det is None:
                    continue
                crop, bbox = localization.crop_detection(pre,
                                                         det["bbox_xyxy"])
                mask, _ = seg_backend.predict_mask(crop)
                x1, y1, x2, y2 = bbox
                full_pred = np.zeros((H, W), np.uint8)
                full_pred[y1:y2, x1:x2] = mask
                gt_mask = gt_femur_mask(gt["sides"][side], (H, W))
                ablation[tag].append(ev.iou_masks(full_pred, gt_mask))

    # ---------------- 4. figures for the report ---------------------------
    print("Rendering report figures...")
    stem0 = manifest[0]
    image0 = cv2.imread(os.path.join(settings.RAW_DIR, stem0 + ".png"),
                        cv2.IMREAD_GRAYSCALE)
    with open(os.path.join(settings.RAW_DIR, stem0 + "_gt.json")) as fh:
        gt0 = json.load(fh)
    annotate_anatomy(image0, gt0, os.path.join(FIG, "fig_anatomy.png"))
    pre0, _ = preprocess_array(image0, use_clahe=True)
    pre_no, _ = preprocess_array(image0, use_clahe=False)
    visualization.save_panel([image0, pre0], ["Original (synthetic phantom)",
                                              "CLAHE-enhanced"],
                             os.path.join(FIG, "fig_preprocess_pair.png"),
                             ncols=2, figsize=(8.4, 4.6))
    visualization.save_panel([pre0, pre_no],
                             ["With CLAHE", "Without CLAHE"],
                             os.path.join(FIG, "fig_clahe_ablation.png"),
                             ncols=2, figsize=(8.4, 4.6))

    for side in ("Left", "Right"):
        sres = sample_results["sides"].get(side, {})
        if sres.get("status") == "OK" and \
                sres["decomposition"].get("trabecular_mask") is not None:
            texture_panel(sres["crop"], sres["decomposition"],
                          os.path.join(FIG, "fig_texture_%s.png" % side))

    # grouped comparison chart for the sample image
    sL = sample_results["sides"].get("Left", {})
    sR = sample_results["sides"].get("Right", {})
    mL = sL.get("measurements", {})
    mR = sR.get("measurements", {})
    visualization.bar_compare(
        mL, mR,
        ["femoral_head_radius_px", "femoral_neck_width_px",
         "neck_shaft_angle_deg"],
        ["Head radius (px)", "Neck width (px)", "NSA (deg)"],
        "Geometric measurements, patient left vs right (sample image)",
        os.path.join(FIG, "fig_measure_compare.png"))

    # ---------------- 5. summary + tables ---------------------------------
    loc = ev.localisation_metrics(loc_recs)
    seg = ev.segmentation_metrics([s for r in seg_recs for s in r])
    meas_errors = {}
    for side in ("Left", "Right"):
        pairs = [p for r in meas_recs for p in r[side]]
        meas_errors[side] = ev.measurement_errors(pairs)

    def describe(values):
        vals = [v for v in values if v is not None]
        if not vals:
            return None
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals)),
                "n": len(vals)}

    side_table = {}
    all_keys = [k for k, _, _ in structural_analysis.MEASUREMENT_ROWS]
    for side in ("Left", "Right"):
        side_table[side] = {k: describe([m.get(k) for m in
                                         side_measurements[side]])
                            for k in all_keys}

    summary = {
        "n_images": len(manifest),
        "detection": loc,
        "segmentation": seg,
        "clahe_ablation": {
            "with_clahe": {"mean_iou": float(np.mean(ablation["with_clahe"])),
                           "n": len(ablation["with_clahe"])},
            "without_clahe": {"mean_iou": float(np.mean(
                ablation["without_clahe"])),
                "n": len(ablation["without_clahe"])},
        },
        "measurement_errors": meas_errors,
        "side_measurements_dataset": side_table,
        "quality": {"acceptable": sum(1 for r in records
                                      if r["quality"] == "Acceptable"),
                    "total": len(records)},
        "runtime_seconds_total": round(time.time() - t_all, 2),
        "software_version": settings.SOFTWARE_VERSION,
    }
    with open(os.path.join(settings.MEASUREMENTS_DIR,
                           "evaluation_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)

    # per-image measurement CSV (long format)
    import csv as _csv
    csv_path = os.path.join(settings.MEASUREMENTS_DIR,
                            "all_measurements.csv")
    with open(csv_path, "w", newline="") as fh:
        writer = _csv.writer(fh)
        writer.writerow(["image", "side"] + all_keys)
        for stem, per_img in zip(manifest, meas_recs):
            for side in ("Left", "Right"):
                for p in per_img[side]:
                    m = p["measured"]
                    writer.writerow([stem, side] +
                                    [("%.4f" % m[k]) if m.get(k)
                                     is not None else "" for k in all_keys])

    print(json.dumps({k: v for k, v in summary.items()
                      if k != "side_measurements_dataset"}, indent=2))
    print("\nDemo complete in %.1fs." % (time.time() - t_all))
    print("Figures:", FIG)
    print("Summary:", os.path.join(settings.MEASUREMENTS_DIR,
                                   "evaluation_summary.json"))
    return summary


if __name__ == "__main__":
    run()
