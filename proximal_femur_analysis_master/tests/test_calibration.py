"""Unit tests for the calibration module (DICOM pixel-spacing reader).

Run with::

    pytest tests/test_calibration.py -v
"""
import os
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.calibration import (Calibration, CalibrationError,
                                   _coerce_spacing, _merge_spacing,
                                   _is_dicom, read_dicom_calibration,
                                   calibration_for)

pydicom = pytest.importorskip("pydicom")


def _make_minimal_dicom(path: Path, pixel_spacing=(0.143, 0.143),
                        imager_spacing=None, rows=64, cols=64):
    """Write a minimal valid DICOM file with the requested spacing tags."""
    file_meta = pydicom.dataset.FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = pydicom.uid.SecondaryCaptureImageStorage
    file_meta.MediaStorageSOPInstanceUID = pydicom.uid.generate_uid()
    file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian
    ds = pydicom.dataset.FileDataset(str(path), {}, file_meta=file_meta,
                                      preamble=b"\0" * 128)
    ds.SOPClassUID = file_meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    ds.Modality = "OT"
    ds.PatientName = "TEST^PHANTOM"
    ds.PatientID = "TEST0001"
    ds.Rows = rows
    ds.Columns = cols
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 8
    ds.BitsStored = 8
    ds.HighBit = 7
    ds.PixelRepresentation = 0
    ds.PixelData = (np.random.randint(0, 255, (rows, cols),
                                       dtype=np.uint8)).tobytes()
    ds.PixelSpacing = list(pixel_spacing)
    if imager_spacing is not None:
        ds.ImagerPixelSpacing = list(imager_spacing)
    ds.save_as(str(path), write_like_original=False)


def test_coerce_spacing_valid():
    assert _coerce_spacing([0.1, 0.2]) == (0.1, 0.2)
    assert _coerce_spacing(("0.143", "0.143")) == (0.143, 0.143)
    assert _coerce_spacing(None) is None
    assert _coerce_spacing([0.0, 0.1]) is None
    assert _coerce_spacing([0.1]) is None


def test_merge_spacing_mean_row_col_raise():
    assert _merge_spacing((0.1, 0.1), "mean") == pytest.approx(0.1)
    assert _merge_spacing((0.1, 0.2), "mean") == pytest.approx(0.15)
    assert _merge_spacing((0.1, 0.2), "row") == 0.1
    assert _merge_spacing((0.1, 0.2), "col") == 0.2
    with pytest.raises(CalibrationError):
        _merge_spacing((0.1, 0.2), "raise")


def test_calibration_helpers():
    cal = Calibration(mm_per_pixel=0.5, source="t")
    assert cal.px_to_mm(10) == 5.0
    assert cal.px2_to_mm2(10) == 2.5
    assert cal.mm_to_px(5.0) == 10.0
    d = cal.to_dict()
    assert d["mm_per_pixel"] == 0.5 and d["source"] == "t"


def test_is_dicom_extension_and_preamble(tmp_path):
    p = tmp_path / "img.dcm"
    p.write_bytes(b"\0" * 128 + b"DICM" + b"rest")
    assert _is_dicom(p)
    png = tmp_path / "img.png"
    png.write_bytes(b"\x89PNG\r\n")
    assert not _is_dicom(png)


def test_read_dicom_with_pixel_spacing(tmp_path):
    p = tmp_path / "test.dcm"
    _make_minimal_dicom(p, pixel_spacing=(0.143, 0.143))
    cal = read_dicom_calibration(p)
    assert cal.mm_per_pixel == pytest.approx(0.143)
    assert cal.source == "dicom.PixelSpacing"
    assert not cal.is_anisotropic


def test_read_dicom_falls_back_to_imager(tmp_path):
    p = tmp_path / "test.dcm"
    _make_minimal_dicom(p, pixel_spacing=(0.143, 0.143),
                        imager_spacing=(0.15, 0.15))
    # PixelSpacing should win, but if we delete it ImagerPixelSpacing is used.
    ds = pydicom.dcmread(str(p))
    del ds.PixelSpacing
    ds.save_as(str(p), write_like_original=False)
    cal = read_dicom_calibration(p)
    assert cal.mm_per_pixel == pytest.approx(0.15)
    assert cal.source == "dicom.ImagerPixelSpacing"


def test_read_dicom_missing_tag_uses_default(tmp_path):
    p = tmp_path / "test.dcm"
    _make_minimal_dicom(p, pixel_spacing=(0.143, 0.143))
    ds = pydicom.dcmread(str(p))
    del ds.PixelSpacing
    if "ImagerPixelSpacing" in ds:
        del ds.ImagerPixelSpacing
    ds.save_as(str(p), write_like_original=False)
    cal = read_dicom_calibration(p, allow_default_fallback=True,
                                  default_mm_per_pixel=0.2)
    assert cal.mm_per_pixel == pytest.approx(0.2)
    assert cal.source == "default"


def test_read_dicom_missing_tag_raises(tmp_path):
    p = tmp_path / "test.dcm"
    _make_minimal_dicom(p, pixel_spacing=(0.143, 0.143))
    ds = pydicom.dcmread(str(p))
    del ds.PixelSpacing
    if "ImagerPixelSpacing" in ds:
        del ds.ImagerPixelSpacing
    ds.save_as(str(p), write_like_original=False)
    with pytest.raises(CalibrationError):
        read_dicom_calibration(p, allow_default_fallback=False)


def test_non_square_pixel_spacing(tmp_path):
    p = tmp_path / "test.dcm"
    _make_minimal_dicom(p, pixel_spacing=(0.10, 0.20))
    cal = read_dicom_calibration(p, non_square_policy="mean")
    assert cal.is_anisotropic
    assert cal.mm_per_pixel == pytest.approx(0.15)
    cal_row = read_dicom_calibration(p, non_square_policy="row")
    assert cal_row.mm_per_pixel == pytest.approx(0.10)


def test_calibration_for_user_override(tmp_path):
    p = tmp_path / "img.png"
    p.write_bytes(b"\x89PNG\r\n")
    cal = calibration_for(str(p), user_mm_per_pixel=0.5)
    assert cal.mm_per_pixel == 0.5
    assert cal.source == "user"


def test_calibration_for_invalid_user(tmp_path):
    p = tmp_path / "img.png"
    p.write_bytes(b"\x89PNG\r\n")
    with pytest.raises(CalibrationError):
        calibration_for(str(p), user_mm_per_pixel=-1.0)
    with pytest.raises(CalibrationError):
        calibration_for(str(p), user_mm_per_pixel=float("nan"))


def test_calibration_for_non_dicom_default(tmp_path):
    p = tmp_path / "img.png"
    p.write_bytes(b"\x89PNG\r\n")
    cal = calibration_for(str(p), default_mm_per_pixel=0.1)
    assert cal.mm_per_pixel == 0.1
    assert cal.source == "default"


def test_calibration_for_dicom_path(tmp_path):
    p = tmp_path / "img.dcm"
    _make_minimal_dicom(p, pixel_spacing=(0.143, 0.143))
    cal = calibration_for(str(p))
    assert cal.mm_per_pixel == pytest.approx(0.143)
    assert cal.source == "dicom.PixelSpacing"
