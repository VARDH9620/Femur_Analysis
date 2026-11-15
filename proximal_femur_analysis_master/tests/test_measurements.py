"""Unit tests for Module 5 (measurements) on a synthetic femur."""

import cv2
import numpy as np

from training.synthetic_phantom import build_femur
from classical.roi_extraction import decompose_femur
from classical.structural_analysis import (compute_cortical_width_ratio,
                                         edge_density, orientation_coherence,
                                         skeleton_metrics)
from classical.texture_analysis import (lbp_features, masked_glcm_features,
                                      porosity_proxy, shannon_entropy)

SHAPE = (420, 360)


def _rendered_femur():
    """Render a small femur phantom with trabecular texture and return
    (crop, decomposition, params)."""
    import numpy as np
    rng = np.random.default_rng(11)
    H, W = SHAPE
    mask, params = build_femur((H, W), (190, 100), 46, 34, 128, "Left")
    bone = mask
    img = np.full((H, W), 60.0)
    cortex = cv2.erode(bone, np.ones((3, 3), np.uint8))
    inner = cv2.erode(cortex, np.ones((5, 5), np.uint8))
    img[bone > 0] = 205.0
    img[inner > 0] = 176.0
    img[(cortex > 0) & (inner == 0)] = 215.0
    u = np.array(params["neck_axis_unit"])
    yy, xx = np.nonzero(inner)
    proj = (xx - params["head_center"][0]) * u[0] + \
        (yy - params["head_center"][1]) * u[1]
    tex = np.zeros((H, W))
    tex[yy, xx] = 22.0 * np.sin(2 * np.pi * proj / 6.0) + \
        6.0 * rng.standard_normal(proj.shape)
    img += tex
    img = cv2.GaussianBlur(img, (3, 3), 1.0)
    img = np.clip(img + rng.normal(0, 5, img.shape), 0, 255).astype(np.uint8)
    deco = decompose_femur(bone * 255)
    return img, deco, params


def test_glcm_features_in_range():
    img, deco, _ = _rendered_femur()
    feats = masked_glcm_features(img, deco["trabecular_mask"])
    assert feats is not None
    assert feats["contrast"] >= 0
    assert -1.0 - 1e-6 <= feats["correlation"] <= 1.0 + 1e-6
    assert 0 < feats["energy"] <= 1
    assert 0 < feats["homogeneity"] <= 1


def test_glcm_masked_pairs_constant_when_flat():
    flat = np.full(SHAPE, 100, np.uint8)
    mask = np.zeros(SHAPE, np.uint8)
    mask[50:150, 50:150] = 1
    feats = masked_glcm_features(flat, mask)
    assert feats["contrast"] == 0.0
    assert feats["energy"] > 0


def test_lbp_and_entropy():
    img, deco, _ = _rendered_femur()
    lbp = lbp_features(img, deco["trabecular_mask"])
    assert lbp is not None and 0 <= lbp["uniform_ratio"] <= 1
    ent = shannon_entropy(img, deco["trabecular_mask"])
    assert ent is not None and 0 <= ent <= 6.1  # 64 levels -> <= 6 bits


def test_porosity_proxy_otsu_rule():
    img, deco, _ = _rendered_femur()
    porosity, thr = porosity_proxy(img, deco["trabecular_mask"])
    assert porosity is not None and 0 <= porosity <= 100
    assert thr > 0


def test_structural_metrics_present():
    img, deco, _ = _rendered_femur()
    ed = edge_density(img, deco["trabecular_mask"])
    sd, j_d, e_d, sp = skeleton_metrics(img, deco["trabecular_mask"])
    oc = orientation_coherence(img, deco["trabecular_mask"])
    assert ed is not None and 0 <= ed <= 1
    assert sd is not None and 0 < sd < 1
    assert j_d >= 0 and e_d >= 0
    assert sp is not None and sp > 0
    assert oc is not None and -1e-6 <= oc <= 1 + 1e-6


def test_cortical_ratio_bounded():
    img, deco, _ = _rendered_femur()
    cwr = compute_cortical_width_ratio(img, deco)
    assert cwr is not None
    assert 0 <= cwr <= 1.2


def test_missing_roi_returns_none_not_zero():
    empty = np.zeros((32, 32), np.uint8)
    deco = {"trabecular_mask": empty, "neck_center": None,
            "neck_axis": None, "neck_width_px": None}
    from classical.structural_analysis import measure_side
    out = measure_side(np.zeros((32, 32), np.uint8), deco)
    assert all(v is None for v in out.values())
