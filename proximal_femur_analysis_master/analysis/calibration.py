"""DICOM calibration and physical-unit conversion.

This module reads spatial calibration metadata from DICOM radiographs and
provides robust conversion between pixel-space measurements (radius, diameter,
area, perimeter) and physical millimetres.

Author: Proximal Femur Analysis
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import numpy as np

try:
    import pydicom
    from pydicom import errors as _pydicom_errors
    _HAS_PYDICOM = True
except Exception:  # pragma: no cover - pydicom is a hard dep but be defensive
    _HAS_PYDICOM = False

logger = logging.getLogger(__name__)

PathLike = Union[str, Path]

# DICOM tag numbers of interest for pixel spacing.
_TAG_PIXEL_SPACING = (0x0028, 0x0030)
_TAG_IMAGER_PIXEL_SPACING = (0x0018, 0x1164)
_TAG_NOMINAL_SCATTERED_DOSE = (0x0018, 0x1164)
_TAG_PIXEL_SPACING_CALIBRATION_TYPE = (0x0018, 0x1164)


class CalibrationError(RuntimeError):
    """Raised when calibration cannot be established and no fallback allowed."""


@dataclass(frozen=True)
class Calibration:
    """Pixel-to-millimetre calibration for a single image.

    Attributes:
        mm_per_pixel: Physical size of one pixel in millimetres (isotropic).
        source: How the value was obtained ("dicom.PixelSpacing",
            "dicom.ImagerPixelSpacing", "default", "user", "mean").
        row_mm: Row spacing (y / height) in mm, if anisotropic info available.
        col_mm: Column spacing (x / width) in mm, if anisotropic info available.
        is_anisotropic: True if row and column spacing differ by > 1%.
    """

    mm_per_pixel: float
    source: str
    row_mm: Optional[float] = None
    col_mm: Optional[float] = None
    is_anisotropic: bool = False

    # -- conversion helpers -------------------------------------------------
    def px_to_mm(self, px: float) -> float:
        """Convert a linear pixel distance to millimetres."""
        return float(px) * self.mm_per_pixel

    def px2_to_mm2(self, px2: float) -> float:
        """Convert a pixel-area measurement to square millimetres."""
        return float(px2) * (self.mm_per_pixel ** 2)

    def mm_to_px(self, mm: float) -> float:
        """Convert a physical millimetre distance back to pixels."""
        if self.mm_per_pixel <= 0:
            raise CalibrationError("Non-positive mm_per_pixel")
        return float(mm) / self.mm_per_pixel

    def to_dict(self) -> dict:
        return {
            "mm_per_pixel": self.mm_per_pixel,
            "source": self.source,
            "row_mm": self.row_mm,
            "col_mm": self.col_mm,
            "is_anisotropic": self.is_anisotropic,
        }


def _is_dicom(path: Path) -> bool:
    """Return True if *path* looks like a DICOM file."""
    if path.suffix.lower() in (".dcm", ".dicom"):
        return True
    # DICOM files start with 128 zero-bytes followed by the "DICM" preamble.
    try:
        with open(path, "rb") as fh:
            fh.seek(128)
            return fh.read(4) == b"DICM"
    except OSError:
        return False


def _coerce_spacing(tag_value: object) -> Optional[Tuple[float, float]]:
    """Coerce a pydicom DS_Sequence/list value into a (row, col) float tuple."""
    if tag_value is None:
        return None
    try:
        vals = [float(v) for v in tag_value]
    except (TypeError, ValueError):
        return None
    if len(vals) != 2:
        return None
    if not (np.isfinite(vals[0]) and np.isfinite(vals[1])):
        return None
    if vals[0] <= 0 or vals[1] <= 0:
        return None
    return float(vals[0]), float(vals[1])


def _merge_spacing(
    row_col: Optional[Tuple[float, float]],
    policy: str,
) -> float:
    """Reduce an (row, col) spacing pair to a single isotropic mm/pixel."""
    if row_col is None:
        raise CalibrationError("No spacing values")
    row, col = row_col
    if abs(row - col) / max(row, col) > 0.01:
        logger.warning("Non-square pixel spacing detected: row=%.5f col=%.5f",
                       row, col)
        if policy == "raise":
            raise CalibrationError(
                f"Non-square pixel spacing ({row}, {col}) and policy=raise")
        if policy == "row":
            return row
        if policy == "col":
            return col
        # default mean
        return float((row + col) / 2.0)
    return float((row + col) / 2.0)


def read_dicom_calibration(
    path: PathLike,
    allow_default_fallback: bool = True,
    default_mm_per_pixel: float = 0.143,
    non_square_policy: str = "mean",
) -> Calibration:
    """Read pixel-spacing calibration from a DICOM file.

    Tries ``PixelSpacing`` (0028,0030) first (post-processing/pixel-space
    physical), then ``ImagerPixelSpacing`` (0018,1164). Falls back to
    *default_mm_per_pixel* when both are absent and *allow_default_fallback*
    is True.

    Args:
        path: Path to the DICOM file.
        allow_default_fallback: If True, return default when no tag found.
        default_mm_per_pixel: Fallback value in mm/pixel.
        non_square_policy: How to handle non-square pixels.

    Returns:
        :class:`Calibration`.
    """
    if not _HAS_PYDICOM:
        raise CalibrationError("pydicom is not installed; cannot read DICOM")
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(p)
    try:
        ds = pydicom.dcmread(str(p), stop_before_pixels=False)
    except _pydicom_errors.InvalidDicomError as exc:
        raise CalibrationError(f"Not a valid DICOM file: {p}") from exc

    row_col = _coerce_spacing(ds.get(_TAG_PIXEL_SPACING))
    source = "dicom.PixelSpacing"
    if row_col is None:
        row_col = _coerce_spacing(ds.get(_TAG_IMAGER_PIXEL_SPACING))
        source = "dicom.ImagerPixelSpacing"
    if row_col is None:
        if not allow_default_fallback:
            raise CalibrationError(
                f"DICOM file {p.name} has no PixelSpacing/ImagerPixelSpacing")
        logger.warning("No pixel-spacing tag in %s; using default %.4f mm/px",
                       p.name, default_mm_per_pixel)
        return Calibration(
            mm_per_pixel=float(default_mm_per_pixel),
            source="default",
        )
    mm_per_pixel = _merge_spacing(row_col, non_square_policy)
    is_aniso = abs(row_col[0] - row_col[1]) / max(row_col[0], row_col[1]) > 0.01
    return Calibration(
        mm_per_pixel=mm_per_pixel,
        source=source,
        row_mm=row_col[0],
        col_mm=row_col[1],
        is_anisotropic=is_aniso,
    )


def calibration_for(
    path: PathLike,
    default_mm_per_pixel: float = 0.143,
    allow_default_fallback: bool = True,
    non_square_policy: str = "mean",
    user_mm_per_pixel: Optional[float] = None,
) -> Calibration:
    """Pick the right calibration strategy for an image path.

    Args:
        path: Image path (DICOM or standard format).
        default_mm_per_pixel: Default mm/px for non-DICOM without user input.
        allow_default_fallback: Allow default for DICOM missing tags.
        non_square_policy: Non-square pixel policy.
        user_mm_per_pixel: Explicit user override (highest priority).

    Returns:
        :class:`Calibration`.
    """
    if user_mm_per_pixel is not None:
        if user_mm_per_pixel <= 0 or not np.isfinite(user_mm_per_pixel):
            raise CalibrationError(
                f"Invalid user mm_per_pixel: {user_mm_per_pixel}")
        return Calibration(
            mm_per_pixel=float(user_mm_per_pixel), source="user")
    p = Path(path)
    if _is_dicom(p):
        return read_dicom_calibration(
            p,
            allow_default_fallback=allow_default_fallback,
            default_mm_per_pixel=default_mm_per_pixel,
            non_square_policy=non_square_policy,
        )
    # Non-DICOM, no user override -> default.
    return Calibration(
        mm_per_pixel=float(default_mm_per_pixel), source="default")
