"""
End-to-end analysis pipeline (Modules 1-6) for one AP hip radiograph.

Used by run_demo.py (batch evaluation) and app.py (Streamlit dashboard).
Backend selection is automatic:
  localisation  -> trained YOLO weights if present, else classical baseline
  segmentation  -> trained U-Net weights if present, else classical baseline
"""

import os
import uuid

import cv2
import numpy as np

from classical import settings
from classical import localization, quality_assessment, report_generation, \
    roi_extraction, segmentation, structural_analysis, visualization
from classical.preprocessing import preprocess_array


def analyse_image(image, image_id=None, run_exports=True, out_dirs=None):
    """Run the full pipeline on an 8-bit grayscale (or BGR) image array.

    Returns a result dict containing every intermediate artefact and the
    per-side measurement tables.
    """
    settings.ensure_output_dirs()
    out_dirs = out_dirs or {
        "pre": settings.PREPROCESSED_DIR,
        "det": settings.DETECTIONS_DIR,
        "mask": settings.MASKS_OUT_DIR,
        "roi": settings.ROIS_DIR,
        "fig": settings.FIGURES_DIR,
        "rep": settings.REPORTS_DIR,
        "mea": settings.MEASUREMENTS_DIR,
    }
    image_id = image_id or ("img-" + uuid.uuid4().hex[:8])
    warnings = []

    # -- Module 1: preprocessing ------------------------------------------
    preprocessed, pre_info = preprocess_array(image, use_clahe=True)
    quality = quality_assessment.assess_quality(preprocessed)
    if quality["quality_status"] != "Acceptable":
        warnings.append("Quality assessment: %s" % quality["quality_status"])
    for box in pre_info["artifact_boxes"]:
        warnings.append("Candidate artefact/marker recorded at %s "
                        "(not modified)." % box)

    # -- Module 2: localisation -------------------------------------------
    detector = localization.get_backend()
    detections, det_warnings = detector.detect(preprocessed)
    warnings += det_warnings
    vis_det = visualization.overlay_detection(
        preprocessed, detections,
        os.path.join(out_dirs["det"], "%s_detection.png" % image_id))

    # -- Modules 3-5 per side ----------------------------------------------
    seg_backend = segmentation.get_backend()
    results = {
        "image_id": image_id, "preprocessed": preprocessed,
        "pre_info": pre_info, "quality": quality,
        "detections": detections, "detector_source": getattr(
            detector, "source", detector.__class__.__name__),
        "sides": {}, "warnings": warnings,
        "figures": {"detection": vis_det},
    }

    for side in ("Left", "Right"):
        det = detections.get(side)
        if det is None:
            results["sides"][side] = {"status": "NOT DETECTED"}
            continue
        crop, crop_bbox = localization.crop_detection(preprocessed,
                                                      det["bbox_xyxy"])
        mask, seg_conf = seg_backend.predict_mask(crop)
        if mask is None or cv2.countNonZero(mask) == 0:
            results["sides"][side] = {"status": "SEGMENTATION EMPTY"}
            warnings.append("%s side: segmentation produced an empty mask."
                            % side)
            continue

        decomposition = roi_extraction.extract_side_rois(crop, mask)
        measurements = structural_analysis.measure_side(crop, decomposition)
        mask_area = int(cv2.countNonZero(mask))

        # figures
        p_side = os.path.join(out_dirs["fig"], "%s_%s" % (image_id, side))
        fig_mask = visualization.overlay_mask(
            crop, mask, p_side + "_mask.png")
        fig_cont = visualization.overlay_contours(
            crop, mask, p_side + "_contours.png")
        fig_roi = visualization.overlay_rois(
            crop, decomposition, p_side + "_rois.png")
        fig_nsa = visualization.draw_nsa(
            crop, decomposition, p_side + "_nsa.png")

        results["sides"][side] = {
            "status": "OK",
            "crop": crop, "crop_bbox": crop_bbox,
            "mask": mask, "mask_area_pixels": mask_area,
            "seg_confidence": seg_conf,
            "decomposition": decomposition,
            "measurements": measurements,
            "figures": {"mask": fig_mask, "contours": fig_cont,
                        "rois": fig_roi, "nsa": fig_nsa},
        }
        measurements["_mask_area_pixels"] = mask_area
        measurements["_detection_confidence"] = det["confidence"]
        measurements["_bbox_xywh"] = [
            int(crop_bbox[0]), int(crop_bbox[1]),
            int(crop_bbox[2] - crop_bbox[0]), int(crop_bbox[3] - crop_bbox[1])]

    # -- Module 6: exports --------------------------------------------------
    results["exports"] = {}
    if run_exports:
        meas = {s: (r.get("measurements") if r.get("status") == "OK" else {})
                for s, r in results["sides"].items()}
        csv_path = os.path.join(out_dirs["mea"],
                                "Femur_Measurements_%s.csv" % image_id)
        report_id, csv_path = report_generation.export_csv(
            meas, quality, csv_path, image_id)
        seg_stats = {s: {"mask_area_pixels": r.get("mask_area_pixels"),
                         "area_fraction": (r.get("mask_area_pixels") /
                                           float(preprocessed.size)) if
                         r.get("mask_area_pixels") else None}
                     for s, r in results["sides"].items()}
        figures = {s: (r["figures"]["rois"] if r.get("status") == "OK"
                       else None) for s, r in results["sides"].items()}
        pdf_path = os.path.join(out_dirs["rep"],
                                "Femur_Analysis_Report_%s.pdf" % image_id)
        report_id, pdf_path = report_generation.generate_pdf_report(
            pdf_path, image_id, quality, detections, seg_stats, meas,
            figures, warnings)
        results["exports"] = {"report_id": report_id, "csv": csv_path,
                              "pdf": pdf_path}
    return results
