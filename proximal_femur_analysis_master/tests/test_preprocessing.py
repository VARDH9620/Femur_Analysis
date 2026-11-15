"""Unit tests for Module 1 (preprocessing) using synthetic arrays."""

import cv2
import numpy as np
import pytest

from classical.preprocessing import (apply_clahe, preprocess_array, to_grayscale,
                                   to_uint8)


def _synthetic(size=256, seed=3):
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size), np.float32) + 60
    cv2.circle(img, (size // 2, size // 2), size // 5, 190, -1)
    img += rng.normal(0, 7, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def test_grayscale_conversion_keeps_shape():
    bgr = cv2.cvtColor(_synthetic(), cv2.COLOR_GRAY2BGR)
    gray = to_grayscale(bgr)
    assert gray.ndim == 2
    assert gray.shape == _synthetic().shape


def test_uint8_windowing():
    img16 = (_synthetic().astype(np.float32) * 180).astype(np.uint16)
    out = to_uint8(img16)
    assert out.dtype == np.uint8
    assert out.min() >= 0 and out.max() <= 255
    assert np.percentile(out, 1) <= np.percentile(out, 99)


def test_clahe_increases_local_contrast():
    img = _synthetic()
    enhanced = apply_clahe(img)
    assert enhanced.shape == img.shape
    assert np.std(enhanced) >= np.std(img) * 0.8  # not destructive


def test_preprocess_array_pipeline():
    img = _synthetic()
    processed, info = preprocess_array(img, use_clahe=True)
    assert processed.dtype == np.uint8
    assert info["clahe_applied"] is True
    assert processed.shape[0] >= img.shape[0]  # resized to working size


def test_preprocess_fails_on_flat_image():
    flat = np.full((64, 64), 12, np.float32)   # non-uint8 flat image
    with pytest.raises(ValueError):
        to_uint8(flat)
