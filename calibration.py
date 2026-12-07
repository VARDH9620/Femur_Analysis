#!/usr/bin/env python3
"""
DICOM Spatial Calibration and Algebraic Circle Fitting Helpers.

Extracted from:
``proximal_femur_analysis_master/analysis/calibration.py`` and
``proximal_femur_analysis_master/analysis/geometry.py`` (``taubin_circle_fit``)
archived under ``_archive/proximal_femur_analysis_master/analysis/``.
"""

from dataclasses import dataclass
from typing import Optional, Tuple, Union

import numpy as np


@dataclass(frozen=True)
class Calibration:
    """Pixel-to-millimetre calibration descriptor."""

    mm_per_pixel: float
    source: str = "default"

    def px_to_mm(self, px: float) -> float:
        """Convert linear pixels to millimetres."""
        return float(px) * self.mm_per_pixel

    def px2_to_cm2(self, px2: float) -> float:
        """Convert pixel area to square centimetres."""
        return float(px2) * (self.mm_per_pixel / 10.0) ** 2


def resolve_pixel_spacing(
    pixel_spacing_mm: Union[float, str] = 0.175,
    head_radius_px: Optional[float] = None,
) -> Calibration:
    """
    Resolve physical pixel spacing (mm/px), supporting ``'auto'`` femoral head
    diameter scaling (46.0 mm reference) or explicit numeric spacing.
    """
    if isinstance(pixel_spacing_mm, str) and pixel_spacing_mm.lower() == "auto":
        if head_radius_px is not None and head_radius_px > 0:
            sp = 46.0 / (2.0 * max(10.0, float(head_radius_px)))
            return Calibration(mm_per_pixel=float(sp), source="anatomical_auto_46mm")
        return Calibration(mm_per_pixel=0.175, source="default")
    try:
        val = float(pixel_spacing_mm)
        if val > 0:
            return Calibration(mm_per_pixel=val, source="explicit")
    except (TypeError, ValueError):
        pass
    return Calibration(mm_per_pixel=0.175, source="default")


def taubin_circle_fit(points: np.ndarray) -> Tuple[Tuple[float, float], float]:
    """
    Taubin's algebraic circle fit on an ``(N, 2)`` array of ``(x, y)`` contour points.

    Returns ``((center_x, center_y), radius_px)``.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 3:
        raise ValueError("taubin_circle_fit requires (N >= 3, 2) array")

    x_mean = float(pts[:, 0].mean())
    y_mean = float(pts[:, 1].mean())
    x = pts[:, 0] - x_mean
    y = pts[:, 1] - y_mean
    z = x * x + y * y

    mzz = float(np.mean((z - z.mean()) ** 2))
    mxx = float(np.mean((x - x.mean()) ** 2))
    myy = float(np.mean((y - y.mean()) ** 2))
    mxz = float(np.mean((z - z.mean()) * (x - x.mean())))
    myz = float(np.mean((z - z.mean()) * (y - y.mean())))
    mxy = float(np.mean((x - x.mean()) * (y - y.mean())))

    m_mat = np.array([[mzz, mxz, myz], [mxz, mxx, mxy], [myz, mxy, myy]])
    n_mat = np.array([[4.0 * float(np.mean(z)), 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])

    eigvals, eigvecs = np.linalg.eig(np.linalg.pinv(n_mat) @ m_mat)
    eigvals = np.real(eigvals)
    pos_idx = np.where(eigvals > 0)[0]
    idx = int(pos_idx[np.argmin(eigvals[pos_idx])]) if pos_idx.size > 0 else int(np.argmin(np.abs(eigvals)))
    v = np.real(eigvecs[:, idx])

    a, b, c = float(v[0]), float(v[1]), float(v[2])
    if abs(a) < 1e-12:
        raise ValueError("Degenerate circle fit (collinear points)")
    d = -a * float(np.mean(z))
    cx = -b / (2.0 * a) + x_mean
    cy = -c / (2.0 * a) + y_mean
    rad_sq = (b * b + c * c - 4.0 * a * d) / (4.0 * a * a)
    radius = float(np.sqrt(max(1e-6, rad_sq)))
    return (float(cx), float(cy)), radius
