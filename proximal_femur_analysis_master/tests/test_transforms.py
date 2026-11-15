"""Smoke tests for MONAI transforms and post-processing.

Verifies that the configured train/val transforms produce tensors of the
expected shape and that the post-processing pipeline converts logits into
a refined integer mask of the expected class set.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")  # whole module skips if torch is absent.

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.config import load_config
from data.transforms import (train_transforms, val_transforms, infer_transforms,
                              IMAGE_KEY, LABEL_KEY, NUM_CLASSES)
from models.postprocess import (logits_to_argmax, keep_largest_per_class,
                                 refine_mask, full_postprocess, onehot_to_mask)


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture
def sample_pair(tmp_path):
    """Write a tiny image+label pair to disk for MONAI loaders."""
    import cv2
    img = (np.random.rand(64, 64) * 200 + 20).astype(np.uint8)
    lbl = np.zeros((64, 64), dtype=np.uint8)
    cv2.circle(lbl, (32, 32), 12, 1, -1)  # class 1
    cv2.circle(lbl, (10, 10), 4, 2, -1)   # class 2
    cv2.circle(lbl, (54, 54), 4, 3, -1)  # class 3
    img_p = tmp_path / "s.png"
    lbl_p = tmp_path / "s_gtmask.png"
    cv2.imwrite(str(img_p), img)
    cv2.imwrite(str(lbl_p), lbl)
    return {"image": str(img_p), "label": str(lbl_p)}


def test_val_transforms_shape(cfg, sample_pair):
    tfm = val_transforms(cfg)
    out = tfm(sample_pair)
    sp = cfg["preprocess"]["spatial_size"]
    assert out[IMAGE_KEY].shape == (1, sp[0], sp[1])
    assert out[LABEL_KEY].shape == (1, sp[0], sp[1])
    assert set(torch.unique(out[LABEL_KEY]).tolist()).issubset({0, 1, 2, 3})


def test_train_transforms_shape(cfg, sample_pair):
    tfm = train_transforms(cfg)
    out = tfm(sample_pair)
    sp = cfg["preprocess"]["spatial_size"]
    assert out[IMAGE_KEY].shape == (1, sp[0], sp[1])
    assert out[IMAGE_KEY].dtype.is_floating_point
    # Train transforms include Gaussian noise and contrast adjustment, so
    # values may slightly exceed the nominal [0, 1] range.
    assert -0.5 <= float(out[IMAGE_KEY].min()) <= 1.5
    assert -0.5 <= float(out[IMAGE_KEY].max()) <= 1.5


def test_infer_transforms_shape(cfg, sample_pair):
    tfm = infer_transforms(cfg)
    out = tfm({IMAGE_KEY: sample_pair["image"]})
    sp = cfg["preprocess"]["spatial_size"]
    assert out[IMAGE_KEY].shape == (1, sp[0], sp[1])


def test_logits_to_argmax():
    logits = torch.zeros(1, NUM_CLASSES, 8, 8)
    logits[0, 1, 4, 4] = 5.0  # class 1 wins at (4,4)
    out = logits_to_argmax(logits)
    assert out.shape == (1, 1, 8, 8)
    assert int(out[0, 0, 4, 4]) == 1


def test_keep_largest_per_class():
    mask = np.zeros((20, 20), dtype=np.int32)
    mask[2:6, 2:6] = 1       # big blob
    mask[15:17, 15:17] = 1   # tiny spurious blob
    out = keep_largest_per_class(mask)
    # Tiny blob should be removed.
    assert out[15, 15] == 0
    # Big blob kept.
    assert (out[2:6, 2:6] == 1).all()


def test_refine_mask_fills_holes():
    mask = np.zeros((30, 30), dtype=np.int32)
    yy, xx = np.ogrid[:30, :30]
    disk = (xx - 15) ** 2 + (yy - 15) ** 2 <= 100
    mask[disk] = 1
    mask[12:18, 12:18] = 0  # punch a hole
    out = refine_mask(mask, do_keep_largest=True, do_fill_holes=True,
                      closing_radius=1)
    assert (out[12:18, 12:18] == 1).all()


def test_full_postprocess_from_logits():
    # Logits that obviously prefer class 1 inside a disk.
    logits = torch.zeros(1, NUM_CLASSES, 32, 32)
    yy, xx = np.ogrid[:32, :32]
    disk = (xx - 16) ** 2 + (yy - 16) ** 2 <= 64
    logits[0, 1][disk] = 10.0
    mask = full_postprocess(logits)
    assert mask.shape == (32, 32)
    assert mask[16, 16] == 1
    assert set(np.unique(mask).tolist()).issubset({0, 1})


def test_onehot_to_mask():
    oh = torch.zeros(NUM_CLASSES, 8, 8)
    oh[1, 4, 4] = 1.0
    oh[2, 1, 1] = 1.0
    m = onehot_to_mask(oh)
    assert m[4, 4] == 1 and m[1, 1] == 2
