"""Femoral head morphometry: contour extraction, circle fitting, size.

Implements robust algebraic and geometric circle fitters (Taubin, Pratt),
a RANSAC fitter, contour extraction via OpenCV, and the full quantitative
morphometry that turns a binary femoral-head mask into calibrated physical
metrics (radius, diameter, area, perimeter, circularity/sphericity).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np
from scipy import ndimage as _ndi

from .calibration import Calibration

logger = logging.getLogger(__name__)

ArrayLike = np.ndarray
Point2D = Tuple[float, float]


class GeometryError(RuntimeError):
    """Raised when geometry operations cannot produce a valid result."""


# ---------------------------------------------------------------------------
# Circle fitting
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CircleFit:
    """Result of a circle fit.

    Attributes:
        center: (x, y) circle centre in pixel coordinates.
        radius: radius in pixels.
        rms_residual: Root-mean-square radial residual (px) over the inliers.
        n_inliers: Number of contour points considered inliers.
        method: Fitter name (``"taubin"``, ``"pratt"``, ``"ransac"`` ...).
        inlier_mask: Boolean mask over the input contour points (True=inlier).
    """
    center: Point2D
    radius: float
    rms_residual: float
    n_inliers: int
    method: str
    inlier_mask: Optional[np.ndarray] = None

    def to_dict(self) -> dict:
        return {
            "center_x_px": float(self.center[0]),
            "center_y_px": float(self.center[1]),
            "radius_px": float(self.radius),
            "diameter_px": float(self.radius * 2.0),
            "rms_residual_px": float(self.rms_residual),
            "n_inliers": int(self.n_inliers),
            "method": self.method,
        }


def _solve_geometric(circle: Tuple[float, float, float],
                     pts: np.ndarray) -> Tuple[float, Point2D]:
    """Convert (a, b, c, ...) tuple to (radius, (x,y))."""
    raise NotImplementedError  # placeholder kept for API stability


def taubin_circle_fit(points: np.ndarray) -> CircleFit:
    """Taubin's algebraic circle fit (gradient-normalised, closed-form).

    Reference: G. Taubin, "Estimation Of Planar Curves, Surfaces And
    Nonplanar Space Curves Defined By Implicit Equations, With Applications
    In Computer Vision", IEEE Trans. PAMI, 1991.

    Solves the generalised eigenproblem ``M v = lambda N v`` built from the
    data moments. The circle equation is
    ``a(x²+y²) + bx + cy + d = 0`` with ``a != 0``; the solution eigenvector
    minimises the algebraic residual subject to Taubin's gradient
    normalisation. For numerical stability the points are first translated to
    their centroid (this is exact: a translated circle is still a circle)
    and the result shifted back.

    Args:
        points: (N, 2) array of (x, y) contour points.

    Returns:
        :class:`CircleFit`.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise GeometryError("points must be (N,2)")
    n = pts.shape[0]
    if n < 3:
        raise GeometryError(f"Need >=3 points, got {n}")
    # Translate to centroid for numerical conditioning.
    x_mean = float(pts[:, 0].mean())
    y_mean = float(pts[:, 1].mean())
    x = pts[:, 0] - x_mean
    y = pts[:, 1] - y_mean
    z = x * x + y * y
    Mzz = float(np.mean((z - z.mean()) ** 2))
    Mxx = float(np.mean((x - x.mean()) ** 2))
    Myy = float(np.mean((y - y.mean()) ** 2))
    Mxz = float(np.mean((z - z.mean()) * (x - x.mean())))
    Myz = float(np.mean((z - z.mean()) * (y - y.mean())))
    Mxy = float(np.mean((x - x.mean()) * (y - y.mean())))
    # After centering, x̄ = ȳ = z̄ - (x̄²+ȳ²) reduce to the 3x3 system on
    # (a, b, c); the constant d is recovered from the mean-residual.
    M = np.array([
        [Mzz, Mxz, Myz],
        [Mxz, Mxx, Mxy],
        [Myz, Mxy, Myy],
    ])
    N = np.array([
        [4.0 * float(np.mean(z)), 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    try:
        eigvals, eigvecs = np.linalg.eigh(np.linalg.solve(N, M))
    except np.linalg.LinAlgError as exc:
        raise GeometryError("Singular Taubin system") from exc
    abc = eigvecs[:, 0]  # smallest generalised eigenvalue
    a, b, c = abc[0], abc[1], abc[2]
    if abs(a) < 1e-12:
        raise GeometryError("Degenerate Taubin solution (a ~ 0)")
    # In the centered frame: cx' = -b/(2a), cy' = -c/(2a).
    cx_c = -b / (2.0 * a)
    cy_c = -c / (2.0 * a)
    # Recover d from <residual> = 0: d = -<a z + b x + c y> (centered).
    d = -(a * float(np.mean(z)) + b * float(np.mean(x))
          + c * float(np.mean(y)))
    radius_sq = (b * b + c * c) / (4.0 * a * a) - d / a
    if radius_sq <= 0:
        raise GeometryError(f"Non-positive radius^2 = {radius_sq}")
    radius = float(np.sqrt(radius_sq))
    # Shift back to original coordinates.
    cx = cx_c + x_mean
    cy = cy_c + y_mean
    radial = np.sqrt((pts[:, 0] - cx) ** 2 + (pts[:, 1] - cy) ** 2)
    resid = radial - radius
    rms = float(np.sqrt(np.mean(resid ** 2)))
    return CircleFit(
        center=(float(cx), float(cy)),
        radius=radius,
        rms_residual=rms,
        n_inliers=n,
        method="taubin",
        inlier_mask=np.ones(n, dtype=bool),
    )


def pratt_circle_fit(points: np.ndarray) -> CircleFit:
    """Pratt's algebraic circle fit (normalised, ``4ac-b²=1`` constraint).

    Solves the constrained minimisation of ``||D p||²`` subject to
    ``pᵀ B p = 1`` where ``B = diag(1, 1/4, 1/4, 0)``. The constraint
    ``4ac-b²=1`` removes the scale ambiguity and the bias of the naive
    algebraic fit. The solution is the eigenvector with the **smallest**
    generalised eigenvalue of ``DᵀD p = λ B p``.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise GeometryError("points must be (N,2)")
    n = pts.shape[0]
    if n < 3:
        raise GeometryError(f"Need >=3 points, got {n}")
    x = pts[:, 0]
    y = pts[:, 1]
    D = np.column_stack([x * x + y * y, x, y, np.ones(n)])
    # Pratt constraint matrix; the constant term is unconstrained (0).
    B = np.diag([1.0, 0.25, 0.25, 1e-12])  # tiny reg so Cholesky works
    try:
        L = np.linalg.cholesky(B)
    except np.linalg.LinAlgError as exc:
        raise GeometryError("Pratt B not positive-definite") from exc
    DT = D.T @ D
    Linv = np.linalg.inv(L)
    M = Linv.T @ DT @ Linv
    try:
        evals, evecs = np.linalg.eigh(M)
    except np.linalg.LinAlgError as exc:
        raise GeometryError("Singular Pratt eigenproblem") from exc
    p = Linv @ evecs[:, 0]  # smallest eigenvalue
    a, b, c, d = p
    if abs(a) < 1e-12:
        raise GeometryError("Degenerate Pratt solution (a ~ 0)")
    cx = -b / (2.0 * a)
    cy = -c / (2.0 * a)
    radius_sq = (b * b + c * c) / (4.0 * a * a) - d / a
    if radius_sq <= 0:
        raise GeometryError(f"Non-positive Pratt radius^2 = {radius_sq}")
    radius = float(np.sqrt(radius_sq))
    radial = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    resid = radial - radius
    rms = float(np.sqrt(np.mean(resid ** 2)))
    return CircleFit(
        center=(float(cx), float(cy)),
        radius=radius,
        rms_residual=rms,
        n_inliers=n,
        method="pratt",
        inlier_mask=np.ones(n, dtype=bool),
    )


def centroid_circle_fit(points: np.ndarray) -> CircleFit:
    """Simple centroid-based circle fit (mean distance to centroid = radius).

    Used as a robust fallback when algebraic fits fail or are unstable.
    """
    pts = np.asarray(points, dtype=np.float64)
    n = pts.shape[0]
    if n < 3:
        raise GeometryError(f"Need >=3 points, got {n}")
    cx, cy = pts.mean(axis=0)
    radial = np.sqrt((pts[:, 0] - cx) ** 2 + (pts[:, 1] - cy) ** 2)
    radius = float(radial.mean())
    resid = radial - radius
    rms = float(np.sqrt(np.mean(resid ** 2)))
    return CircleFit(
        center=(float(cx), float(cy)),
        radius=radius,
        rms_residual=rms,
        n_inliers=n,
        method="centroid",
        inlier_mask=np.ones(n, dtype=bool),
    )


def ransac_circle_fit(
    points: np.ndarray,
    min_samples: float = 0.4,
    residual_threshold_px: float = 3.0,
    max_trials: int = 500,
    rng: Optional[np.random.Generator] = None,
) -> CircleFit:
    """RANSAC circle fitting using the algebraic fit on random subsets.

    Robust to outliers (e.g. osteophytes, segmentation artefacts) that
    dominate the femoral-neck junction.

    Args:
        points: (N, 2) contour points.
        min_samples: Fraction of points used per RANSAC trial (or absolute
            count if > 1).
        residual_threshold_px: Max radial residual for an inlier (px).
        max_trials: Max RANSAC iterations.
        rng: Optional numpy Generator for reproducibility.
    """
    pts = np.asarray(points, dtype=np.float64)
    n = pts.shape[0]
    if n < 3:
        raise GeometryError(f"Need >=3 points, got {n}")
    rng = rng or np.random.default_rng()
    k = int(min_samples * n) if 0 < min_samples <= 1.0 else int(min_samples)
    k = max(3, min(k, n))
    best_inliers: Optional[np.ndarray] = None
    best_fit: Optional[CircleFit] = None
    best_count = -1
    for _ in range(max_trials):
        idx = rng.choice(n, size=k, replace=False)
        try:
            fit = taubin_circle_fit(pts[idx])
        except GeometryError:
            continue
        radial = np.sqrt((pts[:, 0] - fit.center[0]) ** 2
                         + (pts[:, 1] - fit.center[1]) ** 2)
        inliers = np.abs(radial - fit.radius) <= residual_threshold_px
        cnt = int(inliers.sum())
        if cnt > best_count:
            best_count = cnt
            best_inliers = inliers
            best_fit = fit
    if best_fit is None or best_inliers is None or best_count < 3:
        # Fall back to all-point Taubin.
        return taubin_circle_fit(pts)
    # Refit on the consensus inlier set for accuracy.
    try:
        refined = taubin_circle_fit(pts[best_inliers])
        refined = CircleFit(
            center=refined.center,
            radius=refined.radius,
            rms_residual=refined.rms_residual,
            n_inliers=int(best_inliers.sum()),
            method="ransac",
            inlier_mask=best_inliers,
        )
        return refined
    except GeometryError:
        return best_fit


# Dispatch -------------------------------------------------------------------
def fit_circle(points: np.ndarray, method: str = "taubin", **kwargs) -> CircleFit:
    """Dispatch to the requested circle-fitter.

    Args:
        points: (N, 2) array.
        method: ``"taubin"`` | ``"pratt"`` | ``"ransac"`` | ``"centroid"``.
        **kwargs: Fitter-specific arguments.
    """
    method = method.lower()
    if method == "taubin":
        return taubin_circle_fit(points)
    if method == "pratt":
        return pratt_circle_fit(points)
    if method == "ransac":
        return ransac_circle_fit(points, **kwargs)
    if method == "centroid":
        return centroid_circle_fit(points)
    raise ValueError(f"Unknown circle fitter: {method}")


# ---------------------------------------------------------------------------
# Contour extraction & mask refinement
# ---------------------------------------------------------------------------
def largest_contour(mask: np.ndarray) -> np.ndarray:
    """Return the largest external contour of a binary mask as (N, 2).

    Args:
        mask: 2D uint8/bool mask (nonzero == foreground).

    Returns:
        (N, 2) array of (x, y) contour points.
    """
    if mask.ndim != 2:
        raise GeometryError(f"mask must be 2D, got {mask.shape}")
    u8 = (mask > 0).astype(np.uint8) * 255
    if u8.sum() == 0:
        raise GeometryError("Empty mask")
    contours, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise GeometryError("No contours found")
    contour = max(contours, key=cv2.contourArea)
    pts = contour.squeeze(1).astype(np.float64)  # (N, 2) in (x, y)
    if pts.ndim == 1:
        pts = pts.reshape(1, 2)
    return pts


def mask_area_perimeter(mask: np.ndarray) -> Tuple[int, float, float]:
    """Return (area_px, perimeter_px, equivalent_diameter_px) of a mask."""
    u8 = (mask > 0).astype(np.uint8) * 255
    area = int(cv2.countNonZero(u8))
    contours, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return area, 0.0, 0.0
    perim = float(cv2.arcLength(max(contours, key=cv2.contourArea), True))
    eq_diam = float(np.sqrt(4.0 * area / np.pi)) if area > 0 else 0.0
    return area, perim, eq_diam


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill interior holes in a binary mask (returns bool array)."""
    return _ndi.binary_fill_holes(mask > 0)


def morphological_closing(mask: np.ndarray, radius: int = 2) -> np.ndarray:
    """Binary morphological closing with a circular kernel."""
    if radius <= 0:
        return mask > 0
    ksize = 2 * radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    u8 = (mask > 0).astype(np.uint8) * 255
    out = cv2.morphologyEx(u8, cv2.MORPH_CLOSE, kernel)
    return out > 0


def exclude_neck_arc(points: np.ndarray, center: Point2D,
                     fraction: float) -> np.ndarray:
    """Return the subset of *points* excluding a fraction of the arc.

    The excluded arc is centred on the direction from the centroid to the
    contour's mean of the bottom-most 20% of points (the femoral-neck
    junction). This isolates the articular sphere for circle fitting.

    Args:
        points: (N, 2) contour points (x, y).
        center: (x, y) approximate centre of the head.
        fraction: Fraction (0..0.5) of the arc to exclude.

    Returns:
        Boolean mask (True = keep).
    """
    n = points.shape[0]
    if n < 8 or fraction <= 0:
        return np.ones(n, dtype=bool)
    cx, cy = center
    # Direction from centre to the inferior-most cluster (neck side).
    ang = np.arctan2(points[:, 1] - cy, points[:, 0] - cx)
    # The neck sits inferiorly (largest y in image coordinates). Use the
    # mean angle of the bottom 20% of points as the neck direction.
    order = np.argsort(points[:, 1])  # ascending y; last are bottom
    bot_idx = order[-max(1, n // 5):]
    neck_ang = np.arctan2(points[bot_idx, 1].mean() - cy,
                          points[bot_idx, 0].mean() - cx)
    half_arc = np.pi * fraction
    d_ang = np.angle(np.exp(1j * (ang - neck_ang)))  # wrap to [-pi, pi]
    keep = np.abs(d_ang) > half_arc
    if keep.sum() < 5:
        # Exclusion too aggressive -> keep everything.
        return np.ones(n, dtype=bool)
    return keep


# ---------------------------------------------------------------------------
# Full morphometry
# ---------------------------------------------------------------------------
@dataclass
class Morphometry:
    """Full quantitative description of a femoral-head mask.

    All pixel-space values come straight from the segmentation mask and the
    best-fit circle; the ``*_mm`` and ``*_mm2`` fields are calibrated via
    :class:`~analysis.calibration.Calibration`.
    """
    # Geometry (pixel space)
    center_px: Point2D
    radius_px: float
    diameter_px: float
    area_px2: float
    perimeter_px: float
    equivalent_diameter_px: float
    circularity: float
    rms_residual_px: float
    n_contour_points: int
    fit_method: str
    # Calibrated (physical)
    radius_mm: float
    diameter_mm: float
    area_mm2: float
    perimeter_mm: float
    # Calibration provenance
    mm_per_pixel: float
    calibration_source: str
    # Quality flags
    circularity_warning: bool = False
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "center_x_px": float(self.center_px[0]),
            "center_y_px": float(self.center_px[1]),
            "radius_px": float(self.radius_px),
            "diameter_px": float(self.diameter_px),
            "area_px2": float(self.area_px2),
            "perimeter_px": float(self.perimeter_px),
            "equivalent_diameter_px": float(self.equivalent_diameter_px),
            "circularity": float(self.circularity),
            "rms_residual_px": float(self.rms_residual_px),
            "n_contour_points": int(self.n_contour_points),
            "fit_method": self.fit_method,
            "radius_mm": float(self.radius_mm),
            "diameter_mm": float(self.diameter_mm),
            "area_mm2": float(self.area_mm2),
            "perimeter_mm": float(self.perimeter_mm),
            "mm_per_pixel": float(self.mm_per_pixel),
            "calibration_source": self.calibration_source,
            "circularity_warning": bool(self.circularity_warning),
            "notes": list(self.notes),
        }


def compute_morphometry(
    mask: np.ndarray,
    calibration: Calibration,
    fitter: str = "taubin",
    exclude_neck_fraction: float = 0.25,
    min_contour_points: int = 25,
    ransac_kwargs: Optional[dict] = None,
    circularity_warning_threshold: float = 0.85,
) -> Morphometry:
    """Compute full femoral-head morphometry from a binary mask.

    Args:
        mask: 2D binary mask of the femoral head (nonzero == head).
        calibration: :class:`Calibration` for mm conversion.
        fitter: Circle-fit method name.
        exclude_neck_fraction: Fraction of the arc to exclude at the neck.
        min_contour_points: Minimum points to attempt a fit.
        ransac_kwargs: Extra kwargs for the RANSAC fitter.
        circularity_warning_threshold: Below this, flag deformity.

    Returns:
        :class:`Morphometry`.
    """
    if mask.ndim != 2:
        raise GeometryError(f"mask must be 2D, got shape {mask.shape}")
    if mask.sum() == 0:
        raise GeometryError("Empty femoral-head mask")

    # Fill holes and close so the contour is a clean closed curve.
    solid = fill_holes(mask)
    area_px, perim_px, eq_diam_px = mask_area_perimeter(solid)
    if area_px <= 0 or perim_px <= 0:
        raise GeometryError("Degenerate mask (zero area or perimeter)")

    pts = largest_contour(solid)
    if pts.shape[0] < min_contour_points:
        # Try without excluding arc; if still too few, use centroid fit.
        logger.warning("Only %d contour points; using centroid fit",
                       pts.shape[0])
        exclude_neck_fraction = 0.0
        fitter = "centroid"

    # Approximate centre from mask moments for neck exclusion.
    ys, xs = np.where(solid)
    approx_c = (float(xs.mean()), float(ys.mean()))
    keep = exclude_neck_arc(pts, approx_c, exclude_neck_fraction) \
        if exclude_neck_fraction > 0 else np.ones(pts.shape[0], dtype=bool)
    fit_pts = pts[keep]
    notes: List[str] = []
    if exclude_neck_fraction > 0 and keep.sum() < pts.shape[0]:
        notes.append(
            f"Excluded neck arc fraction={exclude_neck_fraction:.2f} "
            f"({int((~keep).sum())}/{pts.shape[0]} pts)")

    rkwargs = dict(ransac_kwargs or {})
    try:
        fit = fit_circle(fit_pts, method=fitter, **rkwargs)
    except GeometryError as exc:
        logger.warning("Primary fit failed (%s); falling back to centroid",
                       exc)
        fit = centroid_circle_fit(fit_pts)
        notes.append(f"Primary fitter failed ({exc}); used centroid")

    # Sphericity / circularity: 4*pi*A / P^2  (1.0 == perfect circle).
    circularity = 4.0 * np.pi * area_px / (perim_px ** 2) if perim_px > 0 else 0.0
    # Clamp to <= 1.2 to absorb minor over-estimation from rasterisation.
    circularity = float(min(circularity, 1.2))

    cal = calibration
    morph = Morphometry(
        center_px=fit.center,
        radius_px=fit.radius,
        diameter_px=fit.radius * 2.0,
        area_px2=float(area_px),
        perimeter_px=float(perim_px),
        equivalent_diameter_px=float(eq_diam_px),
        circularity=circularity,
        rms_residual_px=fit.rms_residual,
        n_contour_points=int(pts.shape[0]),
        fit_method=fit.method,
        radius_mm=cal.px_to_mm(fit.radius),
        diameter_mm=cal.px_to_mm(fit.radius * 2.0),
        area_mm2=cal.px2_to_mm2(float(area_px)),
        perimeter_mm=cal.px_to_mm(float(perim_px)),
        mm_per_pixel=cal.mm_per_pixel,
        calibration_source=cal.source,
        circularity_warning=(circularity < circularity_warning_threshold),
        notes=notes,
    )
    return morph
