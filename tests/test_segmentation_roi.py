"""Unit tests for Objective 3: segmentation.py and roi.py."""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.roi import complete_femoral_head_mask, extract_side_rois_and_measurements
from src.segmentation import (
    clean_spurious_segmentation_islands,
    compute_side_segmentation_confidence,
    exclude_implanted_femora,
    extract_femur_side_masks,
    identify_implanted_femur_sides,
    segment_baseline_threshold,
)


def _synthetic_pelvis_with_masks(h: int = 400, w: int = 500, include_left: bool = True):
    img = np.full((h, w), 25, dtype=np.uint8)
    multi = np.zeros((h, w), dtype=np.uint8)

    # Patient Right (image left)
    cv2.rectangle(img, (80, 150), (140, 350), 195, -1)
    cv2.circle(img, (145, 145), 30, 210, -1)
    cv2.rectangle(multi, (80, 150), (140, 350), 4, -1)
    cv2.circle(multi, (145, 145), 30, 4, -1)
    cv2.rectangle(multi, (72, 175), (96, 220), 6, -1)
    cv2.rectangle(multi, (125, 225), (145, 255), 12, -1)

    if include_left:
        # Patient Left (image right)
        cv2.rectangle(img, (360, 150), (420, 350), 195, -1)
        cv2.circle(img, (355, 145), 30, 210, -1)
        cv2.rectangle(multi, (360, 150), (420, 350), 3, -1)
        cv2.circle(multi, (355, 145), 30, 3, -1)
        cv2.rectangle(multi, (404, 175), (428, 220), 5, -1)
        cv2.rectangle(multi, (355, 225), (375, 255), 11, -1)

    return img, multi


def test_baseline_threshold_segmentation():
    img, _ = _synthetic_pelvis_with_masks()
    otsu = segment_baseline_threshold(img, method="otsu")
    adap = segment_baseline_threshold(img, method="adaptive")
    assert otsu.dtype == np.uint8 and otsu.shape == img.shape
    assert set(np.unique(otsu)).issubset({0, 255})
    assert np.count_nonzero(otsu) > 0
    assert np.count_nonzero(adap) > 0


def test_segmentation_confidence_range_and_low_prob_fraction():
    _, multi = _synthetic_pelvis_with_masks()
    h, w = multi.shape
    prob_multi = np.zeros((19, h, w), dtype=np.float32)
    # High confidence on Right (0.90), lower confidence on Left (0.50)
    prob_multi[4, multi == 4] = 0.90
    prob_multi[6, multi == 6] = 0.85
    prob_multi[12, multi == 12] = 0.85
    prob_multi[3, multi == 3] = 0.50
    prob_multi[5, multi == 5] = 0.50
    prob_multi[11, multi == 11] = 0.50

    conf_r = compute_side_segmentation_confidence(multi, prob_multi, "Right")
    conf_l = compute_side_segmentation_confidence(multi, prob_multi, "Left")

    assert 0.0 <= conf_r["confidence"] <= 1.0
    assert 0.0 <= conf_l["confidence"] <= 1.0
    assert conf_r["confidence"] > conf_l["confidence"]
    assert conf_r["low_conf_fraction"] == 0.0
    assert conf_l["low_conf_fraction"] == 1.0


def test_roi_extraction_three_sub_rois_and_lossless_png(tmp_path):
    img, multi = _synthetic_pelvis_with_masks()
    img_bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    res = extract_side_rois_and_measurements(
        img_bgr, multi, pixel_spacing_mm=0.175, save_dir=tmp_path, case_id="test01"
    )

    for side in ("Right", "Left"):
        s = res[side]
        assert s["present"] is True
        assert s["head_roi"] is not None
        assert s["neck_roi"] is not None
        assert s["trochanter_roi"] is not None
        assert s["femoral_perimeter_px"] > 0
        assert s["femoral_perimeter_mm"] > 0
        assert s["femoral_area_cm2"] > 0
        assert s["head_diameter_mm"] > 0
        assert s["neck_width_mm"] > 0

        for k in ("combined_png_path",):
            assert Path(s[k]).exists()
        for roi_k in ("head_roi", "neck_roi", "trochanter_roi"):
            png_p = Path(s[roi_k]["png_path"])
            assert png_p.exists()
            loaded = cv2.imread(str(png_p), cv2.IMREAD_UNCHANGED)
            assert loaded.shape == s[roi_k]["crop_bgr"].shape

    sym = res["symmetry"]
    for key in ("area", "head_diameter", "neck_width", "perimeter"):
        assert sym[key]["ratio"] is not None
        assert sym[key]["status"] in ("Balanced", "Asymmetric")


def test_roi_edge_cases_empty_and_border_touching():
    img, multi = _synthetic_pelvis_with_masks(include_left=False)
    # Force Right femur to touch left & bottom image border
    multi[350:400, 0:40] = 4
    img_bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    res = extract_side_rois_and_measurements(img_bgr, multi)
    assert res["Left"]["present"] is False
    assert res["Right"]["present"] is True
    assert res["Right"]["touches_border"] is True
    assert "bottom" in res["Right"]["border_edges"] or "left" in res["Right"]["border_edges"]
    assert res["symmetry"]["area"]["status"] == "Unilateral / N/A"

    # Extract side masks helper
    side_masks = extract_femur_side_masks(multi)
    assert np.count_nonzero(side_masks["Right"]) > 0
    assert np.count_nonzero(side_masks["Left"]) == 0


def test_complete_femoral_head_mask_recovers_only_head_sphere():
    crop_bin = np.zeros((200, 200), dtype=np.uint8)
    acet = np.zeros((200, 200), dtype=np.uint8)
    # Partial femoral head missing upper-right wedge + neck
    cv2.circle(crop_bin, (100, 80), 35, 1, -1)
    crop_bin[40:80, 100:145] = 0
    # Acetabulum covers upper-right wedge AND extends further up-right outside the head sphere
    cv2.circle(acet, (115, 65), 40, 1, -1)

    completed = complete_femoral_head_mask(crop_bin, acet, head_center=(100, 80), head_radius_px=35.0)
    # Missing wedge inside head circle (e.g. (115, 60)) is recovered
    assert completed[60, 115] == 1
    # Distant acetabular roof outside head circle (e.g. (145, 35)) is not merged
    assert completed[35, 145] == 0


def test_identify_and_exclude_implanted_femur_side():
    from src.localisation import localise_proximal_femora

    img, multi = _synthetic_pelvis_with_masks(400, 500, include_left=True)
    bone_mask = (np.isin(multi, [3, 4, 5, 6, 11, 12])).astype(np.uint8) * 255
    side_masks = extract_femur_side_masks(multi)

    # Place a metallic implant mask inside Patient Left femur (image right: x=350..420, y=140..330)
    imp_mask = np.zeros_like(img)
    cv2.rectangle(imp_mask, (355, 145), (415, 320), 255, -1)
    artefact_report = {
        "implant_suspected": True,
        "implant_mask": imp_mask,
        "crop_box": (0, 0, 500, 400),
        "geometry": {"orig_shape": (400, 500)},
    }

    implanted, inf_imp = identify_implanted_femur_sides(artefact_report, multi)
    assert implanted == ["Left"]
    assert np.any(inf_imp > 0)

    clean_multi, clean_bone, clean_sides = exclude_implanted_femora(
        multi, bone_mask, side_masks, implanted, implant_mask_inf=inf_imp
    )
    assert np.count_nonzero(clean_sides["Left"]) == 0
    assert np.count_nonzero(clean_sides["Right"]) > 0
    assert not np.any(np.isin(clean_multi, [3, 5, 11]))
    assert np.any(np.isin(clean_multi, [4, 6, 12]))
    assert np.count_nonzero(clean_bone[:, 290:]) == 0

    loc = localise_proximal_femora(img, multi_mask=clean_multi, excluded_sides=implanted)
    assert loc["Left"]["present"] is False
    assert loc["Left"]["excluded_reason"] == "metallic_implant"
    assert loc["Right"]["present"] is True

    rois = extract_side_rois_and_measurements(img, clean_multi, excluded_sides=implanted)
    assert rois["Left"]["present"] is False
    assert rois["Left"]["excluded_reason"] == "metallic_implant"
    assert rois["Right"]["present"] is True
    assert rois["symmetry"]["area"]["status"] == "Unilateral / N/A"


def test_clean_spurious_segmentation_islands_removes_lower_soft_tissue_blobs():
    _, multi = _synthetic_pelvis_with_masks(400, 500, include_left=True)
    bone_mask = (multi > 0).astype(np.uint8) * 255
    # Add two disconnected false-positive blobs in lower soft tissue (between thighs & lateral)
    cv2.circle(multi, (250, 340), 12, 9, -1)
    cv2.circle(multi, (20, 320), 10, 6, -1)
    cv2.circle(bone_mask, (250, 340), 12, 255, -1)
    cv2.circle(bone_mask, (20, 320), 10, 255, -1)

    cleaned_multi, cleaned_bone = clean_spurious_segmentation_islands(multi, bone_mask)
    assert cleaned_multi[340, 250] == 0
    assert cleaned_multi[320, 20] == 0
    assert cleaned_bone[340, 250] == 0
    assert np.any(cleaned_multi == 4) and np.any(cleaned_multi == 3)
