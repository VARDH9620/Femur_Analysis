"""Post-processing of network logits into clean anatomical masks.

Implements the full pipeline described in the spec:
  1. ``AsDiscrete(argmax=True)`` to take the per-pixel class.
  2. ``KeepLargestConnectedComponent`` per anatomical class to remove spurious
     false positives.
  3. Binary morphological closing + ``scipy.ndimage.binary_fill_holes`` to
     produce smooth, solid boundaries for measurement.
"""
from __future__ import annotations

import logging
from typing import Dict

import numpy as np
import torch
from monai.transforms import AsDiscrete, KeepLargestConnectedComponent

from analysis.geometry import fill_holes, morphological_closing
from data.transforms import NUM_CLASSES

logger = logging.getLogger(__name__)


def logits_to_argmax(logits: torch.Tensor) -> torch.Tensor:
    """(B, C, H, W) logits -> (B, 1, H, W) integer class map.

    Uses plain ``torch.argmax`` for predictable behaviour across MONAI
    versions (``AsDiscrete(argmax=True)`` semantics changed in 1.4+).
    """
    if logits.dim() == 3:
        logits = logits.unsqueeze(0)
    return logits.argmax(dim=1, keepdim=True).long()


def keep_largest_per_class(mask: np.ndarray,
                            classes=None) -> np.ndarray:
    """Apply KeepLargestConnectedComponent per non-background class.

    Args:
        mask: (H, W) integer class map.
        classes: Iterable of class indices to clean (default 1..NUM_CLASSES-1).

    Returns:
        Cleaned (H, W) integer class map.
    """
    if classes is None:
        classes = list(range(1, NUM_CLASSES))
    out = np.zeros_like(mask)
    for cls in classes:
        binary = (mask == cls).astype(np.uint8)
        if binary.sum() == 0:
            continue
        t = torch.from_numpy(binary).unsqueeze(0).unsqueeze(0).float()
        klc = KeepLargestConnectedComponent(applied_labels=[1])
        cleaned = klc(t).squeeze().numpy().astype(bool)
        out[cleaned] = cls
    return out


def refine_mask(mask: np.ndarray,
                do_keep_largest: bool = True,
                do_fill_holes: bool = True,
                closing_radius: int = 2,
                classes=None) -> np.ndarray:
    """Full anatomical mask refinement.

    Args:
        mask: (H, W) integer class map (from argmax).
        do_keep_largest: Apply KeepLargestConnectedComponent per class.
        do_fill_holes: Fill interior holes per class.
        closing_radius: Binary morphological closing kernel radius.
        classes: Classes to refine (default 1..N-1).

    Returns:
        Refined (H, W) integer class map.
    """
    if mask.ndim != 2:
        raise ValueError(f"mask must be 2D, got {mask.shape}")
    if classes is None:
        classes = list(range(1, NUM_CLASSES))
    cleaned = keep_largest_per_class(mask, classes) if do_keep_largest else mask
    out = np.zeros_like(cleaned)
    for cls in classes:
        binary = (cleaned == cls)
        if binary.sum() == 0:
            continue
        if closing_radius > 0:
            binary = morphological_closing(binary, radius=closing_radius)
        if do_fill_holes:
            binary = fill_holes(binary)
        out[binary] = cls
    return out


def onehot_to_mask(onehot: torch.Tensor) -> np.ndarray:
    """(C, H, W) one-hot -> (H, W) integer class map."""
    return onehot.argmax(dim=0).cpu().numpy().astype(np.int32)


def full_postprocess(logits: torch.Tensor,
                    do_keep_largest: bool = True,
                    do_fill_holes: bool = True,
                    closing_radius: int = 2) -> np.ndarray:
    """Convenience: logits -> refined (H, W) integer mask."""
    pred = logits_to_argmax(logits)
    mask = pred.squeeze().cpu().numpy().astype(np.int32)
    return refine_mask(mask,
                      do_keep_largest=do_keep_largest,
                      do_fill_holes=do_fill_holes,
                      closing_radius=closing_radius)
