"""Unit tests for Module 4 (ROI extraction) on a synthetic femur."""

import numpy as np

from classical import settings
from training.synthetic_phantom import build_femur
from classical.roi_extraction import decompose_femur, extract_femur_roi

SHAPE = (420, 360)


def _femur():
    mask, params = build_femur(SHAPE, (200, 90), 44, 32, 130, "Right")
    return mask * 255, params


def test_decompose_finds_head():
    mask, params = _femur()
    res = decompose_femur(mask)
    assert res["head_center"] is not None
    cx, cy = res["head_center"]
    gx, gy = params["head_center"]
    assert abs(cx - gx) < 0.15 * params["rh_px"] + 3
    assert abs(cy - gy) < 0.15 * params["rh_px"] + 3


def test_head_radius_close_to_gt():
    mask, params = _femur()
    res = decompose_femur(mask)
    assert res["head_radius_px"] is not None
    assert abs(res["head_radius_px"] - params["head_radius_eq_px"]) < \
        0.12 * params["head_radius_eq_px"]


def test_neck_width_close_to_gt():
    mask, params = _femur()
    res = decompose_femur(mask)
    assert res["neck_width_px"] is not None
    assert abs(res["neck_width_px"] - params["neck_width_px"]) < \
        0.18 * params["neck_width_px"]


def test_nsa_close_to_gt():
    mask, params = _femur()
    res = decompose_femur(mask)
    assert res["nsa_deg"] is not None
    assert abs(res["nsa_deg"] - params["neck_shaft_angle_deg"]) < 8.0


def test_rois_present_and_nested():
    mask, _ = _femur()
    res = decompose_femur(mask)
    for key in ("head_mask", "neck_mask", "trochanter_mask", "shaft_mask",
                "trabecular_mask"):
        assert res[key] is not None, key
        assert res[key].sum() > 0, key
    # trabecular ROI must be strictly inside the neck mask
    assert np.count_nonzero(res["trabecular_mask"] &
                            (res["neck_mask"] == 0)) == 0


def test_extract_femur_roi_dimensions():
    import cv2
    mask, _ = _femur()
    image = (mask > 0).astype(np.uint8) * 200
    crop, mask_crop, interior, bbox = extract_femur_roi(image, mask)
    assert crop.shape == mask_crop.shape
    assert interior.shape == crop.shape
    assert bbox[2] > 0 and bbox[3] > 0


def test_empty_mask_raises():
    from classical.roi_extraction import decompose_femur as dec
    try:
        dec(np.zeros(SHAPE, np.uint8))
        raised = False
    except ValueError:
        raised = True
    assert raised
