"""Unit tests for Objective 2: localisation.py."""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.localisation import (
    compute_centroid_error,
    derive_gt_centroids_from_mask19,
    localise_independent,
    localise_proximal_femora,
)


def _synthetic_bilateral_case(h: int = 400, w: int = 500, include_left: bool = True):
    img = np.full((h, w), 30, dtype=np.uint8)
    mask19 = np.zeros((h, w), dtype=np.uint8)

    # Patient Right (image left) -> class 4 (FemurR) + 6 (GreaterTrochanterR) + 12 (LesserTrochanterR)
    cv2.rectangle(img, (75, 160), (145, 340), 190, -1)
    cv2.circle(img, (135, 160), 28, 200, -1)
    cv2.rectangle(mask19, (75, 160), (145, 340), 4, -1)
    cv2.circle(mask19, (135, 160), 28, 4, -1)
    cv2.rectangle(mask19, (70, 180), (92, 220), 6, -1)
    cv2.rectangle(mask19, (125, 225), (145, 250), 12, -1)

    if include_left:
        # Patient Left (image right) -> class 3 (FemurL) + 5 + 11
        cv2.rectangle(img, (355, 160), (425, 340), 190, -1)
        cv2.circle(img, (365, 160), 28, 200, -1)
        cv2.rectangle(mask19, (355, 160), (425, 340), 3, -1)
        cv2.circle(mask19, (365, 160), 28, 3, -1)
        cv2.rectangle(mask19, (408, 180), (430, 220), 5, -1)
        cv2.rectangle(mask19, (355, 225), (375, 250), 11, -1)

    return img, mask19


def test_bilateral_localisation_and_ap_convention():
    img, mask19 = _synthetic_bilateral_case(include_left=True)
    res = localise_proximal_femora(img, multi_mask=mask19)

    assert res["Right"]["present"] is True
    assert res["Left"]["present"] is True
    assert res["unilateral"] is False
    assert res["Right"]["centroid"][0] < res["Left"]["centroid"][0]
    assert res["Right"]["side"] == "Right"
    assert res["Left"]["side"] == "Left"
    assert 0.0 < res["Right"]["confidence"] <= 1.0
    assert res["Right"]["bbox"] is not None
    assert "segmentation_unet" in res["Right"]["method"]


def test_independent_fallback_localises_without_yolo():
    img, _ = _synthetic_bilateral_case(include_left=True)
    ind, method = localise_independent(img)
    assert method == "intensity_fallback"
    assert ind["Right"] is not None
    assert ind["Left"] is not None


def test_unilateral_graceful_handling():
    img, mask19 = _synthetic_bilateral_case(include_left=False)
    res = localise_proximal_femora(img, multi_mask=mask19)

    assert res["Right"]["present"] is True
    assert res["Left"]["present"] is False
    assert res["unilateral"] is True
    assert any("Unilateral localisation" in w for w in res["warnings"])


def test_lr_marker_mismatch_warning():
    img, mask19 = _synthetic_bilateral_case(include_left=True)
    artefact_report = {
        "marker_records": [
            {"label": "L", "position": "image_left", "centroid": [30.0, 30.0]}
        ]
    }
    res = localise_proximal_femora(img, multi_mask=mask19, artefact_report=artefact_report)
    assert any("mismatch" in w.lower() for w in res["warnings"])


def test_centroid_error_against_gtmask19():
    img, mask19 = _synthetic_bilateral_case(include_left=True)
    gt_c = derive_gt_centroids_from_mask19(mask19)
    assert gt_c["Right"] is not None and gt_c["Left"] is not None

    res = localise_proximal_femora(img, multi_mask=mask19)
    err = compute_centroid_error(res, mask19, pixel_spacing_mm=0.175)
    assert err["mean_error_px"] == 0.0
    assert err["mean_error_mm"] == 0.0


def test_bbox_covers_adjacent_acetabulum_and_bridged_pelvis_fallback():
    img, mask19 = _synthetic_bilateral_case(include_left=True)
    # Add ipsilateral acetabulum caps extending medially/superiorly beyond Femur head
    cv2.circle(mask19, (152, 138), 22, 2, -1)   # Right acetabulum
    cv2.circle(mask19, (348, 138), 22, 1, -1)   # Left acetabulum
    # Bridge the upper pelvis in intensity image so global Otsu sees one connected pelvis
    cv2.rectangle(img, (120, 90), (380, 165), 185, -1)

    res = localise_proximal_femora(img, multi_mask=mask19)
    rx0, ry0, rx1, _ = res["Right"]["bbox"]
    lx0, ly0, lx1, _ = res["Left"]["bbox"]
    assert rx1 >= 174 and ry0 <= 116
    assert lx0 <= 326 and ly0 <= 116
    assert res["Right"]["cross_check"]["independent_present"] is True
    assert res["Left"]["cross_check"]["independent_present"] is True
