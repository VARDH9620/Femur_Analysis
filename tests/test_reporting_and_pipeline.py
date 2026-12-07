"""Unit tests for Objective 4: pipeline_runner.py, CSV export, reviewer log, and extended PDF."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from generate_bone_report import generate_pdf_report
from src.pipeline_runner import (
    build_case_csv_rows,
    load_reviewer_decisions,
    process_batch_folder,
    run_full_case_analysis,
    save_reviewer_decision,
)


def _make_test_image(path: Path, h: int = 240, w: int = 300) -> np.ndarray:
    img = np.full((h, w), 30, dtype=np.uint8)
    cv2.rectangle(img, (45, 90), (85, 210), 190, -1)
    cv2.circle(img, (85, 90), 18, 200, -1)
    cv2.rectangle(img, (215, 90), (255, 210), 190, -1)
    cv2.circle(img, (215, 90), 18, 200, -1)
    cv2.imwrite(str(path), img)
    return img


def test_run_full_case_analysis_and_csv_rows(tmp_path):
    img_path = tmp_path / "case_a.png"
    img = _make_test_image(img_path)

    analysis = run_full_case_analysis(
        img_source=img,
        case_id="case_a",
        bin_model=None,
        pelvis_model=None,
        device=torch.device("cpu"),
        save_roi_dir=tmp_path / "rois",
    )
    assert "stage_timings_ms" in analysis
    assert analysis["stage_timings_ms"]["total_ms"] >= 0

    log_path = tmp_path / "review_log.csv"
    rec = save_reviewer_decision(log_path, "case_a", "Accept", "Clean radiograph", "RV1")
    loaded = load_reviewer_decisions(log_path)
    assert loaded["case_a"]["decision"] == "Accept"

    rows = build_case_csv_rows("case_a", analysis, reviewer_record=rec)
    assert len(rows) == 2
    assert {r["side"] for r in rows} == {"Right", "Left"}
    assert rows[0]["reviewer_decision"] == "Accept"
    assert rows[0]["reviewer_comment"] == "Clean radiograph"


def test_batch_folder_processing_exports_combined_rows(tmp_path):
    in_dir = tmp_path / "batch_in"
    in_dir.mkdir()
    _make_test_image(in_dir / "img_01.png")
    _make_test_image(in_dir / "img_02.jpg")
    # gt masks must be ignored
    _make_test_image(in_dir / "img_01_gtmask.png")

    df = process_batch_folder(
        folder_path=in_dir,
        bin_model=None,
        pelvis_model=None,
        device=torch.device("cpu"),
    )
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 4  # 2 images * 2 sides
    assert set(df["case_id"]) == {"img_01", "img_02"}


def test_extended_pdf_report_generation(tmp_path):
    img_path = tmp_path / "case_pdf.png"
    img = _make_test_image(img_path)
    orig_bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    out_pdf = tmp_path / "report.pdf"

    res = generate_pdf_report(
        output_pdf_path=str(out_pdf),
        image_id="case_pdf",
        orig_bgr=orig_bgr,
        color_map_bgr=orig_bgr,
        triptych_bgr=np.hstack([orig_bgr, orig_bgr, orig_bgr]),
        class_stats={},
        total_bone_pct=15.0,
        preprocessing_info={
            "markers_detected": 0,
            "border_cropped": False,
            "implant_suspected": False,
            "implant_area_pct": 0.0,
            "quality": {
                "overall_status": "PASS",
                "sharpness_laplacian_var": 80.0,
                "contrast_std": 45.0,
                "overexposure_pct": 0.0,
                "underexposure_pct": 5.0,
                "warnings": [],
            },
        },
        confidence_info={
            "Right": {"confidence": 0.91, "low_conf_fraction": 0.02},
            "Left": {"confidence": 0.89, "low_conf_fraction": 0.04},
        },
        reviewer_decision={"decision": "Accept", "reviewer": "DR1", "comment": "Verified"},
        include_advanced_nsa=False,
    )
    assert Path(res).exists()
    assert Path(res).stat().st_size > 1000
