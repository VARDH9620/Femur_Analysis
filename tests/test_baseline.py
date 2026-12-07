"""Unit tests for baseline.py (classical bone & bilateral femur baselines)."""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.baseline import baseline_bone_mask, baseline_femur_masks, segment_baseline_threshold


def _synthetic_ap_pelvis(h: int = 240, w: int = 320) -> np.ndarray:
    img = np.full((h, w), 25, dtype=np.uint8)
    # Right femur (image left)
    cv2.rectangle(img, (45, 95), (90, 220), 205, -1)
    cv2.circle(img, (90, 95), 20, 210, -1)
    # Left femur (image right)
    cv2.rectangle(img, (230, 95), (275, 220), 205, -1)
    cv2.circle(img, (230, 95), 20, 210, -1)
    # Small dark pocket inside right femur to test hole filling
    cv2.circle(img, (68, 150), 4, 30, -1)
    return img


def test_baseline_bone_mask_fills_holes_and_is_binary():
    img = _synthetic_ap_pelvis()
    mask = baseline_bone_mask(img)
    assert mask.dtype == np.uint8
    assert mask.shape == img.shape
    assert set(np.unique(mask)).issubset({0, 255})
    assert np.count_nonzero(mask) > 0
    # Internal pocket at (68, 150) should be filled
    assert mask[150, 68] == 255


def test_baseline_bone_mask_adaptive_fallback_on_extreme_coverage():
    # Almost uniform bright image with small darker border -> Otsu may exceed 80% coverage
    bright = np.full((128, 128), 210, dtype=np.uint8)
    bright[:, :8] = 20
    bright[:, -8:] = 20
    mask = baseline_bone_mask(bright)
    assert mask.dtype == np.uint8
    assert set(np.unique(mask)).issubset({0, 255})


def test_baseline_femur_masks_ap_coordinates():
    img = _synthetic_ap_pelvis()
    femurs = baseline_femur_masks(img)
    assert set(femurs.keys()) == {"Right", "Left"}
    assert np.count_nonzero(femurs["Right"]) > 0
    assert np.count_nonzero(femurs["Left"]) > 0
    # Patient Right must stay on image left (x < 0.55 W)
    _, rx = np.nonzero(femurs["Right"])
    _, lx = np.nonzero(femurs["Left"])
    assert rx.max() < int(round(img.shape[1] * 0.55))
    assert lx.min() >= int(round(img.shape[1] * 0.45))

    # Backwards-compatible wrapper check
    compat = segment_baseline_threshold(img, method="adaptive")
    assert compat.dtype == np.uint8
