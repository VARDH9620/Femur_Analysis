#!/usr/bin/env python3
"""
End-to-End Case Orchestrator, Batch Folder Processor, CSV Export Builder,
and Reviewer Decision Persistence for Objectives 1-4.
"""

from __future__ import annotations

import csv
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import pandas as pd
import torch

from src.classes import CLASS_NAMES
from src.config import MAX_INFER_IMAGE_SIDE
from src.localisation import localise_proximal_femora
from medical_engine import evaluate_ai_qa_supervisor
from src.preprocessing import (
    load_radiograph_input,
    normalize_intensity,
    preprocess_pipeline,
    strip_color_annotations,
)
from src.roi import extract_side_rois_and_measurements
from src.segmentation import (
    exclude_implanted_femora,
    extract_femur_side_masks,
    identify_implanted_femur_sides,
    segment_pelvis_with_confidence,
)


SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".dcm"}


def _prepare_inference_gray(
    raw: np.ndarray,
    photometric_interpretation: Optional[str] = None,
    max_side: int = MAX_INFER_IMAGE_SIDE,
) -> np.ndarray:
    """
    Convert any raw array (RGB/RGBA/16-bit/DICOM/MONOCHROME1) to uint8 grayscale
    (stripping thin pre-drawn RGB color annotations if present) without double-CLAHE,
    downscaling oversized uploads above ``max_side``.
    """
    is_mono1 = (photometric_interpretation or "").upper() == "MONOCHROME1"
    gray, _, _ = strip_color_annotations(raw, is_monochrome1=is_mono1)
    if gray.dtype != np.uint8:
        gray = normalize_intensity(gray, low_pct=0.5, high_pct=99.5)
    h, w = gray.shape[:2]
    if max_side > 0 and max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        gray = cv2.resize(
            gray,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    return gray


def run_full_case_analysis(
    img_source: Union[np.ndarray, str, Path],
    case_id: str,
    bin_model: Optional[torch.nn.Module],
    pelvis_model: Optional[torch.nn.Module],
    device: torch.device,
    confidence_th: float = 0.45,
    enable_ultra: bool = True,
    use_tta: bool = True,
    pixel_spacing_mm: Union[float, str] = 0.175,
    clahe_clip_limit: float = 2.0,
    clahe_tile_grid: Tuple[int, int] = (8, 8),
    use_bilateral: bool = True,
    symmetry_tolerance: Tuple[float, float] = (0.85, 1.15),
    save_roi_dir: Optional[Union[str, Path]] = None,
    photometric_interpretation: Optional[str] = None,
    auto_exclude_implants: bool = True,
) -> Dict[str, Any]:
    """
    Run Objectives 1 -> 3 + AI QA on a single radiograph and record stage timings.
    """
    timings_ms: Dict[str, float] = {}
    t_total_start = time.perf_counter()

    # Load raw array if path was given
    if isinstance(img_source, (str, Path)):
        raw_arr, load_meta = load_radiograph_input(
            img_source, photometric_interpretation=photometric_interpretation
        )
        pi = load_meta.get("photometric_interpretation")
        dicom_sp = load_meta.get("pixel_spacing_mm")
    else:
        raw_arr = img_source
        pi = photometric_interpretation
        dicom_sp = None

    eff_spacing_input = dicom_sp if (dicom_sp is not None and pixel_spacing_mm == 0.175) else pixel_spacing_mm

    # Stage 1: Objective 1 Preprocessing
    t0 = time.perf_counter()
    prep = preprocess_pipeline(
        raw_arr,
        clip_limit=clahe_clip_limit,
        tile_grid_size=clahe_tile_grid,
        use_bilateral=use_bilateral,
        photometric_interpretation=pi,
    )
    timings_ms["preprocessing_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # Inference grayscale (single normalization, avoids double-CLAHE)
    img_gray = _prepare_inference_gray(raw_arr, photometric_interpretation=pi)
    h, w = img_gray.shape[:2]
    orig_bgr = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)

    # Stage 2: Objective 3 Learned Segmentation + Softmax Confidence
    t1 = time.perf_counter()
    seg = segment_pelvis_with_confidence(
        bin_model=bin_model,
        pelvis_model=pelvis_model,
        img_gray=img_gray,
        device=device,
        confidence_th=confidence_th,
        enable_ultra=enable_ultra,
        use_bilateral_tta=use_tta,
    )
    timings_ms["segmentation_ms"] = round((time.perf_counter() - t1) * 1000.0, 2)

    multi_mask = seg["multi_mask"]
    bone_mask = seg["bone_mask"]
    side_masks = extract_femur_side_masks(multi_mask)

    implanted_sides: List[str] = []
    if auto_exclude_implants:
        implanted_sides, inf_imp_mask = identify_implanted_femur_sides(
            prep["artefact_report"], multi_mask, img_gray=img_gray
        )
        if implanted_sides:
            multi_mask, bone_mask, side_masks = exclude_implanted_femora(
                multi_mask, bone_mask, side_masks, implanted_sides, implant_mask_inf=inf_imp_mask
            )
            seg["multi_mask"] = multi_mask
            seg["bone_mask"] = bone_mask
            if not prep["artefact_report"].get("implant_suspected"):
                prep["artefact_report"]["implant_suspected"] = True
                prep["artefact_report"]["implant_area_pct"] = round(
                    float(np.count_nonzero(inf_imp_mask)) / max(1.0, float(np.count_nonzero(bone_mask) + np.count_nonzero(inf_imp_mask))) * 100.0,
                    3,
                )
            for imp_s in implanted_sides:
                seg["confidence"][imp_s] = {
                    "side": imp_s,
                    "present": False,
                    "pixel_count": 0,
                    "mean_prob": 0.0,
                    "low_conf_fraction": 1.0,
                    "confidence": 0.0,
                    "excluded_reason": "metallic_implant",
                }
        elif prep["artefact_report"].get("implant_suspected") and prep["artefact_report"].get("implant_area_pct", 0.0) < 1.25:
            # Clear borderline spine-only false-positive triggers when neither hip side shows metal
            prep["artefact_report"]["implant_suspected"] = False
    prep["artefact_report"]["implanted_sides"] = list(implanted_sides)

    # Stage 3: Objective 2 Side-Specific Localisation
    t2 = time.perf_counter()
    loc = localise_proximal_femora(
        img_gray=img_gray,
        multi_mask=multi_mask,
        artefact_report=prep["artefact_report"],
        excluded_sides=implanted_sides,
    )
    timings_ms["localisation_ms"] = round((time.perf_counter() - t2) * 1000.0, 2)

    # Stage 4: Objective 3 ROIs + Basic & Advanced Measurements
    t3 = time.perf_counter()
    rois = extract_side_rois_and_measurements(
        img_bgr=orig_bgr,
        multi_mask=multi_mask,
        pixel_spacing_mm=eff_spacing_input,
        save_dir=save_roi_dir,
        case_id=case_id,
        symmetry_tolerance=symmetry_tolerance,
        excluded_sides=implanted_sides,
    )
    timings_ms["roi_measurements_ms"] = round((time.perf_counter() - t3) * 1000.0, 2)

    # Structure stats (18 classes)
    bone_pixels = int(np.count_nonzero(bone_mask))
    bone_pct = (bone_pixels / float(h * w)) * 100.0 if (h * w) > 0 else 0.0
    stats: Dict[str, dict] = {}
    for c in range(1, 19):
        cname = CLASS_NAMES[c]
        c_idx = multi_mask == c
        area = int(np.count_nonzero(c_idx))
        if area > 0:
            x, y, bw, bh = cv2.boundingRect(c_idx.astype(np.uint8))
            stats[cname] = {
                "present": True,
                "area": area,
                "pct_of_bone": (area / bone_pixels) * 100.0 if bone_pixels > 0 else 0.0,
                "bbox": f"[{x}, {y}, {bw}, {bh}]",
            }
        else:
            stats[cname] = {"present": False, "area": 0, "pct_of_bone": 0.0, "bbox": "-"}

    # Stage 5: 5-Check AI QA Supervisor
    t4 = time.perf_counter()
    qa = evaluate_ai_qa_supervisor(stats, (h, w), multi_mask, bone_pct)
    timings_ms["qa_supervisor_ms"] = round((time.perf_counter() - t4) * 1000.0, 2)
    timings_ms["total_ms"] = round((time.perf_counter() - t_total_start) * 1000.0, 2)

    # Collect all warnings cleanly
    all_warnings: List[str] = []
    all_warnings.extend(prep["artefact_report"]["quality"]["warnings"])
    if prep["artefact_report"]["implant_suspected"]:
        imp_sides = prep["artefact_report"].get("implanted_sides") or []
        imp_note = (
            f" Auto-eliminated implanted femur side(s): {', '.join(imp_sides)}."
            if imp_sides
            else ""
        )
        all_warnings.append(
            f"Suspected metallic implant ({prep['artefact_report']['implant_area_pct']:.2f}% of bone area >99.8th pct saturated).{imp_note}"
        )
    all_warnings.extend(loc["warnings"])
    all_warnings.extend(rois["warnings"])

    return {
        "case_id": case_id,
        "img_gray": img_gray,
        "orig_bgr": orig_bgr,
        "bone_pct": bone_pct,
        "preprocess": prep,
        "segmentation": seg,
        "side_masks": side_masks,
        "localisation": loc,
        "rois": rois,
        "stats": stats,
        "qa": qa,
        "warnings": all_warnings,
        "stage_timings_ms": timings_ms,
    }


def build_case_csv_rows(
    case_id: str,
    analysis: Dict[str, Any],
    reviewer_record: Optional[Dict[str, str]] = None,
    include_owner_features: bool = False,
    validation_summary: Optional[Dict[str, Any]] = None,
    single_case_gt_metrics: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Build one CSV row per side (Right, Left) containing measurements, confidences,
    warnings, and reviewer decision for ``case_id``.
    When ``include_owner_features`` is False, NSA/CCD and DEXA fields are omitted.
    """
    prep_rep = analysis["preprocess"]["artefact_report"]
    qual = prep_rep["quality"]
    loc = analysis["localisation"]
    seg_conf = analysis["segmentation"]["confidence"]
    rois = analysis["rois"]
    sym = rois["symmetry"]
    qa = analysis["qa"]
    rev = reviewer_record or {}
    warnings_str = " | ".join(analysis.get("warnings", []))

    rows: List[Dict[str, Any]] = []
    for side in ("Right", "Left"):
        s_roi = rois.get(side, {})
        s_loc = loc.get(side, {})
        s_conf = seg_conf.get(side, {})
        present = bool(s_roi.get("present", False))
        centroid = s_loc.get("centroid")

        row: Dict[str, Any] = {
            "case_id": case_id,
            "side": side,
            "present": present,
            "localisation_method": s_loc.get("method", "none"),
            "localisation_confidence": s_loc.get("confidence", 0.0),
            "centroid_x_px": centroid[0] if centroid else None,
            "centroid_y_px": centroid[1] if centroid else None,
            "bbox_xyxy": str(s_loc.get("bbox")) if s_loc.get("bbox") else "",
            "seg_confidence": s_conf.get("confidence", 0.0),
            "seg_mean_prob": s_conf.get("mean_prob", 0.0),
            "seg_low_conf_fraction": s_conf.get("low_conf_fraction", 1.0),
            "pixel_spacing_mm": s_roi.get("pixel_spacing_mm"),
            "head_diameter_px": s_roi.get("head_diameter_px") if present else None,
            "head_diameter_mm": s_roi.get("head_diameter_mm") if present else None,
            "neck_width_px": s_roi.get("neck_width_px") if present else None,
            "neck_width_mm": s_roi.get("neck_width_mm") if present else None,
            "femoral_area_px": s_roi.get("femoral_area_px") if present else 0,
            "femoral_area_cm2": s_roi.get("femoral_area_cm2") if present else 0.0,
            "femoral_perimeter_px": s_roi.get("femoral_perimeter_px") if present else 0.0,
            "femoral_perimeter_mm": s_roi.get("femoral_perimeter_mm") if present else 0.0,
            "sym_area_ratio": sym["area"]["ratio"],
            "sym_area_status": sym["area"]["status"],
            "sym_head_diam_ratio": sym["head_diameter"]["ratio"],
            "sym_head_diam_status": sym["head_diameter"]["status"],
            "sym_neck_width_ratio": sym["neck_width"]["ratio"],
            "sym_neck_width_status": sym["neck_width"]["status"],
            "sym_perimeter_ratio": sym["perimeter"]["ratio"],
            "sym_perimeter_status": sym["perimeter"]["status"],
            "quality_status": qual.get("overall_status"),
            "sharpness_laplacian_var": qual.get("sharpness_laplacian_var"),
            "contrast_std": qual.get("contrast_std"),
            "implant_suspected": prep_rep.get("implant_suspected"),
            "implant_area_pct": prep_rep.get("implant_area_pct"),
            "implant_excluded_sides": ",".join(prep_rep.get("implanted_sides") or []),
            "qa_status": qa.get("status"),
            "qa_passed_checks": f"{qa.get('passed_count', 0)}/{qa.get('total_checks', 5)}",
            "warnings": warnings_str,
            "reviewer_decision": rev.get("decision", "Needs review"),
            "reviewer_code": rev.get("reviewer", ""),
            "reviewer_comment": rev.get("comment", ""),
            "review_timestamp_utc": rev.get("timestamp_utc", ""),
        }
        if include_owner_features:
            row.update({
                "nsa_deg": s_roi.get("nsa_deg") if present else None,
                "nsa_status": s_roi.get("nsa_status") if present else None,
                "dexa_box_w_mm": s_roi.get("dexa_box_w_mm") if present else None,
                "dexa_box_h_mm": s_roi.get("dexa_box_h_mm") if present else None,
                "cortical_ratio": s_roi.get("cortical_ratio") if present else None,
            })
        if single_case_gt_metrics is not None:
            row.update({
                "gt_image_binary_dice": single_case_gt_metrics.get("binary_dice"),
                "gt_image_binary_iou": single_case_gt_metrics.get("binary_iou"),
                "gt_image_solid_bone_dice": single_case_gt_metrics.get("solid_bone_dice"),
                "gt_image_solid_bone_iou": single_case_gt_metrics.get("solid_bone_iou"),
                "gt_image_multi_mean_dice": single_case_gt_metrics.get("multi_mean_dice"),
            })
        if validation_summary is not None and validation_summary.get("aggregates"):
            aggs = validation_summary["aggregates"]
            row.update({
                "heldout_test_unet_binary_dice": (aggs.get("unet_binary_dice") or {}).get("mean"),
                "heldout_test_unet_solid_dice": (aggs.get("unet_solid_bone_dice") or {}).get("mean"),
                "heldout_test_multi_mean_dice": (aggs.get("multi_mean_dice") or {}).get("mean"),
                "heldout_test_baseline_dice": (aggs.get("baseline_dice") or {}).get("mean"),
            })
        rows.append(row)
    return rows


def save_reviewer_decision(
    log_path: Path,
    case_id: str,
    decision: str,
    comment: str = "",
    reviewer: str = "",
) -> Dict[str, str]:
    """
    Append/persist a reviewer decision (Accept / Reject / Needs review + comment) to CSV.
    """
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "case_id": case_id,
        "decision": decision,
        "reviewer": reviewer.strip(),
        "comment": comment.strip(),
    }

    existing: Dict[str, Dict[str, str]] = load_reviewer_decisions(log_path)
    existing[case_id] = record

    fieldnames = ["timestamp_utc", "case_id", "decision", "reviewer", "comment"]
    with log_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in existing.values():
            writer.writerow({k: row.get(k, "") for k in fieldnames})
    return record


def load_reviewer_decisions(log_path: Path) -> Dict[str, Dict[str, str]]:
    """Load saved per-case reviewer decisions from ``review_log.csv``."""
    log_path = Path(log_path)
    if not log_path.exists():
        return {}
    out: Dict[str, Dict[str, str]] = {}
    with log_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cid = row.get("case_id", "")
            if cid:
                out[cid] = dict(row)
    return out


def process_batch_folder(
    folder_path: Union[str, Path],
    bin_model: Optional[torch.nn.Module],
    pelvis_model: Optional[torch.nn.Module],
    device: torch.device,
    pixel_spacing_mm: Union[float, str] = 0.175,
    confidence_th: float = 0.45,
    enable_ultra: bool = True,
    use_tta: bool = True,
    symmetry_tolerance: Tuple[float, float] = (0.85, 1.15),
    reviewer_map: Optional[Dict[str, Dict[str, str]]] = None,
    save_roi_dir: Optional[Union[str, Path]] = None,
    max_files: Optional[int] = None,
    include_owner_features: bool = False,
) -> pd.DataFrame:
    """
    Process all radiographs in ``folder_path`` and return one combined DataFrame
    (one row per image and side).
    """
    folder = Path(folder_path)
    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f"Batch folder not found: {folder}")

    files = sorted(
        p for p in folder.iterdir()
        if p.is_file()
        and p.suffix.lower() in SUPPORTED_EXTENSIONS
        and "_gt" not in p.name
        and "_mask" not in p.name
    )
    if max_files is not None:
        files = files[:max_files]

    all_rows: List[Dict[str, Any]] = []
    rev_map = reviewer_map or {}
    for fp in files:
        cid = fp.stem
        roi_dir = Path(save_roi_dir) / cid if save_roi_dir is not None else None
        analysis = run_full_case_analysis(
            img_source=fp,
            case_id=cid,
            bin_model=bin_model,
            pelvis_model=pelvis_model,
            device=device,
            confidence_th=confidence_th,
            enable_ultra=enable_ultra,
            use_tta=use_tta,
            pixel_spacing_mm=pixel_spacing_mm,
            symmetry_tolerance=symmetry_tolerance,
            save_roi_dir=roi_dir,
        )
        all_rows.extend(
            build_case_csv_rows(
                cid, analysis, rev_map.get(cid), include_owner_features=include_owner_features
            )
        )

    return pd.DataFrame(all_rows)
