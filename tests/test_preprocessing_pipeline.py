"""Unit tests for Objective 1: preprocessing.py."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocessing import (
    apply_controlled_clahe,
    convert_to_grayscale,
    crop_uniform_borders,
    detect_metal_implant,
    evaluate_quality_gate,
    map_mask_to_original,
    mask_border_markers,
    normalize_intensity,
    preprocess_pipeline,
    render_preprocessing_comparison,
    strip_color_annotations,
)


def _make_synthetic_pelvis(h: int = 320, w: int = 400) -> np.ndarray:
    rng = np.random.default_rng(7)
    img = np.full((h, w), 35.0, dtype=np.float32)
    # Simulated bilateral femurs (radiopaque bright bone)
    cv2.ellipse(img, (110, 180), (35, 85), 10, 0, 360, 175, -1)
    cv2.ellipse(img, (290, 180), (35, 85), -10, 0, 360, 175, -1)
    # Pelvis ring
    cv2.ellipse(img, (200, 120), (110, 45), 0, 0, 360, 145, -1)
    img += rng.normal(0, 6.0, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def test_preprocess_pipeline_output_keys_dtype_shape_range():
    img = _make_synthetic_pelvis(300, 420)
    out = preprocess_pipeline(img, target_size=(512, 512), clip_limit=2.5, tile_grid_size=(8, 8))

    for key in ("original", "gray", "normalized", "resized", "enhanced", "artefact_report"):
        assert key in out

    assert out["gray"].ndim == 2
    assert out["normalized"].dtype == np.uint8
    assert out["resized"].dtype == np.uint8
    assert out["enhanced"].dtype == np.uint8
    assert out["resized"].shape == (512, 512)
    assert out["enhanced"].shape == (512, 512)
    assert 0 <= int(out["normalized"].min()) <= int(out["normalized"].max()) <= 255
    assert 0 <= int(out["enhanced"].min()) <= int(out["enhanced"].max()) <= 255

    geom = out["artefact_report"]["geometry"]
    assert geom["scale"] > 0
    assert geom["orig_shape"] == (300, 420)


def test_grayscale_handles_rgb_rgba_16bit_and_monochrome1():
    base = _make_synthetic_pelvis(120, 160)
    rgb = np.stack([base, base, base], axis=-1)
    rgba = np.dstack([rgb, np.full_like(base, 255)])
    img16 = (base.astype(np.uint16) * 200)

    g_rgb = convert_to_grayscale(rgb)
    g_rgba = convert_to_grayscale(rgba)
    g_16 = convert_to_grayscale(img16)
    g_m1 = convert_to_grayscale(base, is_monochrome1=True)

    assert g_rgb.shape == (120, 160)
    assert g_rgba.shape == (120, 160)
    assert g_16.dtype == np.uint16
    assert g_m1.shape == (120, 160)
    # Inverted MONOCHROME1 turns bright bone dark and dark background bright
    assert g_m1[0, 0] > g_m1[60, 45] or np.mean(255 - base - g_m1) == 0


def test_artefact_masking_changes_only_flagged_pixels():
    img = _make_synthetic_pelvis(280, 360)
    # Paint an explicit bright 'L' marker near top-right border
    cv2.rectangle(img, (330, 18), (344, 42), 255, -1)

    inpainted, flagged_mask, records = mask_border_markers(img)
    assert np.any(flagged_mask > 0)
    assert len(records) >= 1

    # Unflagged pixels must remain byte-for-byte identical
    unflagged = flagged_mask == 0
    assert np.array_equal(inpainted[unflagged], img[unflagged])
    # Flagged pixels should be modified (inpainted down from 255)
    assert np.mean(inpainted[flagged_mask > 0]) < 255.0


def test_border_cropping_and_mask_roundtrip():
    core = _make_synthetic_pelvis(240, 300)
    padded = np.pad(core, ((30, 30), (40, 40)), mode="constant", constant_values=0)

    out = preprocess_pipeline(padded, target_size=(512, 512))
    rep = out["artefact_report"]
    assert rep["border_cropped"] is True

    # Map a full resized mask back to original coordinates
    resized_mask = np.zeros((512, 512), dtype=np.uint8)
    geom = rep["geometry"]
    px, py = geom["pad_x"], geom["pad_y"]
    cw, ch = geom["content_w"], geom["content_h"]
    resized_mask[py + 10:py + ch - 10, px + 10:px + cw - 10] = 255

    restored = map_mask_to_original(resized_mask, geom)
    assert restored.shape == padded.shape
    assert np.count_nonzero(restored) > 0


def test_implant_detection_flags_saturated_metal_region():
    clean = _make_synthetic_pelvis(300, 360)
    res_clean = detect_metal_implant(clean)
    assert res_clean["implant_suspected"] is False

    with_implant = clean.copy()
    # Large saturated prosthetic stem inside left-side femur
    cv2.rectangle(with_implant, (95, 130), (130, 240), 255, -1)
    res_imp = detect_metal_implant(with_implant)
    assert res_imp["implant_suspected"] is True
    assert res_imp["implant_area_pct"] > 0.0
    assert np.any(res_imp["implant_mask"] > 0)


def test_clahe_parameter_validation_and_quality_gate():
    img = _make_synthetic_pelvis(200, 240)
    with pytest.raises(ValueError):
        apply_controlled_clahe(img, clip_limit=6.0)

    blurry = cv2.GaussianBlur(img, (21, 21), 8.0)
    q = evaluate_quality_gate(blurry)
    assert q["checks"]["sharpness"] == "WARN"
    assert q["overall_status"] == "WARN"

    comp = render_preprocessing_comparison(img, apply_controlled_clahe(img))
    assert comp.ndim == 3 and comp.shape[2] == 3


def test_strip_color_annotations_removes_only_thin_chroma_overlays():
    base = _make_synthetic_pelvis(240, 300)
    bgr = np.stack([base, base, base], axis=-1)
    # Draw thin green/blue annotation box and contour line
    cv2.rectangle(bgr, (20, 20), (110, 140), (255, 0, 0), 2)
    cv2.circle(bgr, (75, 75), 18, (0, 255, 0), 2)

    cleaned, mask, stripped = strip_color_annotations(bgr)
    assert stripped is True
    assert cleaned.shape == base.shape
    assert np.any(mask > 0)
    # Pixels outside the dilated chroma mask remain identical to grayscale base
    assert np.array_equal(cleaned[mask == 0], base[mask == 0])
