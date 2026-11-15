"""Unit tests for circle fitting and metric conversion.

Run with::

    pytest tests/test_geometry.py -v
"""
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

# Make project importable.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.geometry import (taubin_circle_fit, pratt_circle_fit,
                                centroid_circle_fit, ransac_circle_fit,
                                fit_circle, largest_contour,
                                compute_morphometry, fill_holes,
                                morphological_closing, exclude_neck_arc,
                                CircleFit, GeometryError)
from analysis.calibration import Calibration, _merge_spacing


def _circle_points(cx, cy, r, n=200, noise=0.0, rng=None):
    rng = rng or np.random.default_rng(0)
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x = cx + r * np.cos(theta) + rng.normal(0, noise, n)
    y = cy + r * np.sin(theta) + rng.normal(0, noise, n)
    return np.column_stack([x, y])


@pytest.mark.parametrize("cx,cy,r", [(0.0, 0.0, 10.0),
                                      (50.0, 30.0, 25.0),
                                      (-100.0, 200.0, 1.0)])
def test_taubin_perfect_circle(cx, cy, r):
    pts = _circle_points(cx, cy, r, n=400, noise=0.0)
    fit = taubin_circle_fit(pts)
    assert fit.center == pytest.approx((cx, cy), abs=1e-6)
    assert fit.radius == pytest.approx(r, abs=1e-6)
    assert fit.method == "taubin"
    assert fit.n_inliers == 400


def test_taubin_noisy_circle():
    rng = np.random.default_rng(42)
    pts = _circle_points(100.0, 100.0, 50.0, n=300, noise=0.5, rng=rng)
    fit = taubin_circle_fit(pts)
    assert fit.center[0] == pytest.approx(100.0, abs=0.5)
    assert fit.center[1] == pytest.approx(100.0, abs=0.5)
    assert fit.radius == pytest.approx(50.0, abs=0.5)


def test_pratt_perfect_circle():
    pts = _circle_points(0.0, 0.0, 7.5, n=200, noise=0.0)
    fit = pratt_circle_fit(pts)
    assert fit.center == pytest.approx((0.0, 0.0), abs=1e-3)
    assert fit.radius == pytest.approx(7.5, abs=1e-3)


def test_centroid_fit_circle():
    pts = _circle_points(20.0, -10.0, 13.0, n=120, noise=0.0)
    fit = centroid_circle_fit(pts)
    assert fit.center[0] == pytest.approx(20.0, abs=1e-6)
    assert fit.radius == pytest.approx(13.0, abs=1e-6)


def test_ransac_with_outliers():
    rng = np.random.default_rng(7)
    pts = _circle_points(0.0, 0.0, 20.0, n=200, noise=0.2, rng=rng)
    # Inject 20 gross outliers (an osteophyte-like cluster).
    out = np.column_stack([rng.uniform(-50, 50, 20),
                           rng.uniform(-50, 50, 20)])
    all_pts = np.vstack([pts, out])
    fit = ransac_circle_fit(all_pts, min_samples=0.3,
                            residual_threshold_px=1.0,
                            max_trials=200, rng=rng)
    assert fit.center[0] == pytest.approx(0.0, abs=1.0)
    assert fit.center[1] == pytest.approx(0.0, abs=1.0)
    assert fit.radius == pytest.approx(20.0, abs=1.0)
    assert fit.method == "ransac"


def test_fit_circle_dispatch():
    pts = _circle_points(0, 0, 5, n=100, noise=0.0)
    for m in ("taubin", "pratt", "centroid"):
        fit = fit_circle(pts, method=m)
        assert fit.radius == pytest.approx(5.0, abs=1e-3)
    fit = fit_circle(pts, method="ransac")
    assert fit.radius == pytest.approx(5.0, abs=1e-3)


def test_fit_circle_unknown_method():
    pts = _circle_points(0, 0, 5, n=100)
    with pytest.raises(ValueError):
        fit_circle(pts, method="bogus")


def test_too_few_points_raises():
    with pytest.raises(GeometryError):
        taubin_circle_fit(np.array([[0, 0], [1, 1]]))


def test_largest_contour():
    img = np.zeros((200, 200), dtype=np.uint8)
    cv2.circle(img, (100, 100), 30, 255, -1)
    cv2.circle(img, (10, 10), 3, 255, -1)  # tiny speck
    pts = largest_contour(img)
    assert pts.shape[0] > 50
    # Center should be near (100,100).
    assert abs(pts[:, 0].mean() - 100) < 5
    assert abs(pts[:, 1].mean() - 100) < 5


def test_fill_holes():
    img = np.zeros((50, 50), dtype=np.uint8)
    cv2.circle(img, (25, 25), 15, 1, -1)
    cv2.circle(img, (25, 25), 5, 0, -1)  # punch a hole
    assert img.sum() < (50 * 50)
    filled = fill_holes(img)
    # After fill, no zeros inside the disk.
    ys, xs = np.where(filled)
    assert filled[ys, xs].all()


def test_morphological_closing():
    img = np.zeros((50, 50), dtype=np.uint8)
    cv2.circle(img, (25, 25), 15, 1, -1)
    # Cut a small notch.
    img[20:30, 25] = 0
    out = morphological_closing(img, radius=3)
    # The notch should be mostly closed.
    assert out[20:30, 25].mean() > 0.5


def test_exclude_neck_arc():
    pts = _circle_points(100, 100, 50, n=200, noise=0.0)
    keep = exclude_neck_arc(pts, (100, 100), fraction=0.25)
    assert keep.dtype == bool
    assert 0 < keep.sum() < pts.shape[0]
    # Excluding ~25% should leave ~50% (a half-arc each side).
    assert 0.45 <= keep.mean() <= 0.75


def test_calibration_conversion():
    cal = Calibration(mm_per_pixel=0.5, source="test")
    assert cal.px_to_mm(10) == 5.0
    assert cal.px2_to_mm2(10) == 2.5
    assert cal.mm_to_px(5.0) == 10.0


def test_merge_spacing_mean():
    assert _merge_spacing((0.1, 0.1), "mean") == pytest.approx(0.1)
    assert _merge_spacing((0.1, 0.2), "mean") == pytest.approx(0.15)
    assert _merge_spacing((0.1, 0.2), "row") == 0.1
    assert _merge_spacing((0.1, 0.2), "col") == 0.2
    with pytest.raises(Exception):
        _merge_spacing((0.1, 0.2), "raise")


def test_compute_morphometry_circle_mask():
    """A perfect circular mask should produce circularity ~1 and correct mm."""
    img = np.zeros((300, 300), dtype=np.uint8)
    cv2.circle(img, (150, 150), 50, 1, -1)
    cal = Calibration(mm_per_pixel=0.2, source="test")
    m = compute_morphometry(img, cal, fitter="taubin",
                            exclude_neck_fraction=0.0,
                            min_contour_points=10)
    assert m.radius_px == pytest.approx(50.0, abs=1.5)
    assert m.diameter_mm == pytest.approx(20.0, abs=1.0)  # 50*0.2*2
    assert m.area_mm2 == pytest.approx(math.pi * 10 ** 2, abs=30.0)
    # Rasterised circles lose a few % of circularity at small radii.
    assert m.circularity > 0.9
    assert not m.circularity_warning


def test_compute_morphometry_deformed_warns():
    """An ellipse mask should drop sphericity below the warning threshold."""
    img = np.zeros((300, 400), dtype=np.uint8)
    cv2.ellipse(img, (200, 150), (100, 30), 0, 0, 360, 1, -1)
    cal = Calibration(mm_per_pixel=0.2, source="test")
    m = compute_morphometry(img, cal, fitter="taubin",
                            exclude_neck_fraction=0.0,
                            min_contour_points=10,
                            circularity_warning_threshold=0.85)
    assert m.circularity < 0.85
    assert m.circularity_warning


if __name__ == "__main__":
    import cv2
    pytest.main([__file__, "-v"])
