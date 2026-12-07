"""Unit tests for metrics.py (exact Dice/IoU, edge cases, HD95, validation)."""

import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.metrics import (
    binary_classification_and_hd95,
    dice_iou,
    mean_metrics_excluding_nan,
    per_class_metrics,
)


def test_identical_and_disjoint_masks():
    m = np.zeros((32, 32), dtype=np.uint8)
    m[8:20, 8:20] = 255

    d_same, i_same = dice_iou(m, (m > 0).astype(np.uint8))
    assert d_same == pytest.approx(1.0, abs=1e-9)
    assert i_same == pytest.approx(1.0, abs=1e-9)

    disjoint = np.zeros((32, 32), dtype=np.uint8)
    disjoint[22:30, 22:30] = 1
    d_disj, i_disj = dice_iou(m, disjoint)
    assert d_disj == 0.0
    assert i_disj == 0.0


def test_known_shifted_10x10_square_exact_values():
    gt = np.zeros((40, 40), dtype=np.uint8)
    pred = np.zeros((40, 40), dtype=np.uint8)
    gt[10:20, 10:20] = 1      # area = 100
    pred[10:20, 15:25] = 1    # shifted 5 px -> intersection = 10 * 5 = 50, union = 150

    dice, iou = dice_iou(pred, gt)
    assert dice == pytest.approx(2 * 50 / 200, abs=1e-9)  # 0.5
    assert iou == pytest.approx(50 / 150, abs=1e-9)       # 1/3


def test_dice_iou_algebraic_identities_on_random_masks():
    rng = np.random.default_rng(123)
    for _ in range(10):
        pred = rng.integers(0, 2, size=(64, 64), dtype=np.uint8)
        gt = rng.integers(0, 2, size=(64, 64), dtype=np.uint8)
        dice, iou = dice_iou(pred, gt)
        assert iou == pytest.approx(dice / (2.0 - dice), abs=1e-9)
        assert dice == pytest.approx((2.0 * iou) / (1.0 + iou), abs=1e-9)


def test_empty_edge_cases_and_per_class_nan_exclusion():
    empty = np.zeros((20, 20), dtype=np.uint8)
    non_empty = np.zeros((20, 20), dtype=np.uint8)
    non_empty[2:6, 2:6] = 1

    # Both empty -> NaN (never 1.0)
    d_ee, i_ee = dice_iou(empty, empty)
    assert math.isnan(d_ee) and math.isnan(i_ee)

    # Empty pred vs non-empty gt -> 0.0
    d_en, i_en = dice_iou(empty, non_empty)
    assert d_en == 0.0 and i_en == 0.0

    # Non-empty pred vs empty gt -> 0.0
    d_ne, i_ne = dice_iou(non_empty, empty)
    assert d_ne == 0.0 and i_ne == 0.0

    # Multi-class: class 1 identical (1.0), class 2 FP-only (0.0), classes 3..18 absent in both (NaN)
    gt_m = np.zeros((20, 20), dtype=np.uint8)
    pred_m = np.zeros((20, 20), dtype=np.uint8)
    gt_m[1:5, 1:5] = 1
    pred_m[1:5, 1:5] = 1
    pred_m[10:12, 10:12] = 2

    df = per_class_metrics(pred_m, gt_m, num_classes=19)
    assert len(df) == 18  # background 0 excluded
    assert df.loc[df["class_id"] == 1, "dice"].iloc[0] == pytest.approx(1.0)
    assert df.loc[df["class_id"] == 2, "dice"].iloc[0] == 0.0
    assert bool(df.loc[df["class_id"] == 2, "false_positive_only"].iloc[0]) is True
    assert math.isnan(df.loc[df["class_id"] == 3, "dice"].iloc[0])

    # Mean across non-NaN classes (classes 1 and 2 -> (1.0 + 0.0)/2 = 0.5)
    mean_d, mean_i = mean_metrics_excluding_nan(df)
    assert mean_d == pytest.approx(0.5, abs=1e-9)
    assert mean_i == pytest.approx(0.5, abs=1e-9)


def test_hd95_and_validation_errors():
    gt = np.zeros((30, 30), dtype=np.uint8)
    pred = np.zeros((30, 30), dtype=np.uint8)
    gt[5:15, 5:15] = 1
    pred[5:15, 5:15] = 1

    res = binary_classification_and_hd95(pred, gt, pixel_spacing_mm=0.2)
    assert res["precision"] == pytest.approx(1.0)
    assert res["recall"] == pytest.approx(1.0)
    assert res["hd95_px"] == pytest.approx(0.0)
    assert res["hd95_mm"] == pytest.approx(0.0)

    # Shape mismatch
    with pytest.raises(ValueError):
        dice_iou(np.zeros((10, 10), dtype=np.uint8), np.zeros((10, 12), dtype=np.uint8))

    # Non-integer dtype
    with pytest.raises(TypeError):
        dice_iou(np.zeros((10, 10), dtype=np.float32), np.zeros((10, 10), dtype=np.uint8))

    # Out-of-range binary values
    bad = np.zeros((10, 10), dtype=np.uint8)
    bad[0, 0] = 3
    with pytest.raises(ValueError):
        dice_iou(bad, np.zeros((10, 10), dtype=np.uint8))


def test_nearest_neighbour_resize_preserves_labels():
    label_map = np.zeros((64, 64), dtype=np.uint8)
    label_map[10:30, 10:30] = 4
    label_map[30:50, 35:55] = 16
    resized = cv2.resize(label_map, (111, 97), interpolation=cv2.INTER_NEAREST)
    assert set(np.unique(resized)).issubset({0, 4, 16})
