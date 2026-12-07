"""Unit tests for Phase 3/4 owner_features.py, leak prevention, and extracted modules."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.baseline import segment_baseline_threshold
from src.calibration import Calibration, resolve_pixel_spacing, taubin_circle_fit
from generate_bone_report import generate_pdf_report
from src.owner_features import (
    extract_owner_metrics,
    is_owner_unlocked,
    lock_owner_session,
    verify_owner_password,
)
from src.pipeline_runner import build_case_csv_rows, run_full_case_analysis
from src.quality import QUALITY_CONFIG, evaluate_quality_gate


def test_owner_password_hmac_and_rate_limiting(monkeypatch):
    monkeypatch.setenv("OWNER_PASSWORD", "secret-owner-key")
    state = {}

    assert is_owner_unlocked(state) is False

    # 4 wrong attempts -> not locked out yet
    for idx in range(4):
        ok, msg = verify_owner_password("wrong", state, now_ts=100.0 + idx)
        assert ok is False
        assert "attempts remaining" in msg

    # 5th failure triggers 30s lockout
    ok, msg = verify_owner_password("wrong", state, now_ts=105.0)
    assert ok is False
    assert "Locked" in msg or "locked" in msg

    # Even the right password is rejected while locked out
    ok, _ = verify_owner_password("secret-owner-key", state, now_ts=110.0)
    assert ok is False

    # After 30s passes, right password succeeds
    ok, _ = verify_owner_password("secret-owner-key", state, now_ts=140.0)
    assert ok is True
    assert is_owner_unlocked(state) is True

    lock_owner_session(state)
    assert is_owner_unlocked(state) is False


def test_locked_vs_unlocked_csv_and_pdf_no_leak(tmp_path):
    img = np.full((240, 300), 30, dtype=np.uint8)
    cv2.rectangle(img, (45, 90), (85, 210), 190, -1)
    cv2.circle(img, (85, 90), 18, 200, -1)
    cv2.rectangle(img, (215, 90), (255, 210), 190, -1)
    cv2.circle(img, (215, 90), 18, 200, -1)

    analysis = run_full_case_analysis(img, "leak_test", None, None, torch.device("cpu"))

    locked_rows = build_case_csv_rows("leak_test", analysis, include_owner_features=False)
    for row in locked_rows:
        assert "nsa_deg" not in row
        assert "dexa_box_w_mm" not in row
        assert "cortical_ratio" not in row

    unlocked_rows = build_case_csv_rows("leak_test", analysis, include_owner_features=True)
    for row in unlocked_rows:
        assert "nsa_deg" in row
        assert "dexa_box_w_mm" in row

    # Check PDF text differences when locked vs unlocked
    orig_bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    pdf_locked = tmp_path / "locked.pdf"
    pdf_unlocked = tmp_path / "unlocked.pdf"
    fake_rois = {
        "Right": {
            "present": True, "width_px": 50, "height_px": 100,
            "overlay_bgr": orig_bgr, "morphometry_overlay_bgr": orig_bgr,
            "nsa_deg": 128.4, "nsa_status": "Normal (120° - 135°)",
            "neck_width_px": 25.0, "neck_width_mm": 4.4,
            "head_radius_px": 18.0, "head_diameter_mm": 6.3,
            "dexa_box_w_mm": 4.9, "dexa_box_h_mm": 2.8,
        },
        "Left": {"present": False},
    }
    generate_pdf_report(str(pdf_locked), "c1", orig_bgr, orig_bgr, None, {}, 12.0,
                        femur_rois=fake_rois, include_advanced_nsa=False)
    generate_pdf_report(str(pdf_unlocked), "c1", orig_bgr, orig_bgr, None, {}, 12.0,
                        femur_rois=fake_rois, include_advanced_nsa=True)

    # Check uncompressed PDF stream / size differs meaningfully when NSA/DEXA row is included
    assert pdf_unlocked.stat().st_size > pdf_locked.stat().st_size


def test_extracted_modules_baseline_quality_calibration():
    img = np.full((120, 120), 40, dtype=np.uint8)
    cv2.circle(img, (60, 60), 25, 200, -1)
    mask = segment_baseline_threshold(img)
    assert mask.dtype == np.uint8 and np.count_nonzero(mask) > 0

    q = evaluate_quality_gate(img)
    assert "thresholds" in q and q["thresholds"]["sharpness_min_laplacian_var"] == QUALITY_CONFIG["sharpness_min_laplacian_var"]

    cal = resolve_pixel_spacing("auto", head_radius_px=50.0)
    assert isinstance(cal, Calibration)
    assert pytest.approx(cal.px_to_mm(100.0), rel=1e-4) == 46.0

    # Taubin circle fit on a synthetic circle of radius 20 centered at (50, 60)
    angles = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    pts = np.column_stack([50.0 + 20.0 * np.cos(angles), 60.0 + 20.0 * np.sin(angles)])
    (cx, cy), r = taubin_circle_fit(pts)
    assert abs(cx - 50.0) < 0.1 and abs(cy - 60.0) < 0.1 and abs(r - 20.0) < 0.1
    assert extract_owner_metrics({"present": False}) == {}
