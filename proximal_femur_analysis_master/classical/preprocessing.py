"""
Module 1 - Image preprocessing using OpenCV.

Pipeline: read (PNG/JPG/DICOM) -> grayscale -> 8-bit windowing ->
aspect-preserving resize -> CLAHE contrast enhancement -> Gaussian
denoising -> optional artefact masking record.

Every operation is recorded so that the original image can always be
recovered and every processing step is auditable.
"""

import os

import cv2
import numpy as np

from classical import settings


# --------------------------------------------------------------------------
# Reading / writing
# --------------------------------------------------------------------------
def read_image(image_path):
    """Read a PNG/JPG/BMP/TIFF or DICOM file as a 2-D grayscale array.

    Returns
    -------
    image : np.ndarray (uint8 or uint16, 2-D)
    meta  : dict with source format and (for DICOM) pixel spacing if valid.
    """
    ext = os.path.splitext(image_path)[1].lower()
    meta = {"source_format": ext.lstrip("."), "pixel_spacing_mm": None}

    if ext == ".dcm":
        import pydicom  # lazy import: only needed for DICOM input

        ds = pydicom.dcmread(image_path)
        arr = ds.pixel_array.astype(np.float32)
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        arr = arr * slope + intercept
        if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
            arr = arr.max() - arr
        wc = getattr(ds, "WindowCenter", None)
        ww = getattr(ds, "WindowWidth", None)
        if wc is not None and ww is not None:
            wc = float(np.atleast_1d(wc)[0])
            ww = float(np.atleast_1d(ww)[0])
            lo, hi = wc - ww / 2.0, wc + ww / 2.0
            arr = np.clip(arr, lo, hi)
        try:
            sp = ds.PixelSpacing
            meta["pixel_spacing_mm"] = (float(sp[0]), float(sp[1]))
        except Exception:
            meta["pixel_spacing_mm"] = None
        image = arr
    else:
        image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError("Unable to load input image: %s" % image_path)
    return image, meta


def to_grayscale(image):
    """Convert any input array to 2-D grayscale."""
    if image.ndim == 3:
        if image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    return gray


def to_uint8(gray):
    """Robustly window a grayscale image of any depth to 8 bit using the
    1st-99th percentile range (keeps radiographic dynamic range usable)."""
    if gray.dtype == np.uint8:
        return gray
    low, high = np.percentile(gray.astype(np.float32), [1, 99])
    if high <= low:
        raise ValueError("Image has insufficient intensity range")
    scaled = np.clip((gray.astype(np.float32) - low) * 255.0 / (high - low),
                     0, 255)
    return scaled.astype(np.uint8)


def resize_preserving_aspect(gray, target_size=None):
    """Resize to the standard working size, padding instead of distorting."""
    target_size = target_size or settings.TARGET_SIZE
    tw, th = target_size
    h, w = gray.shape[:2]
    scale = min(tw / w, th / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((th, tw), dtype=resized.dtype)
    x0, y0 = (tw - nw) // 2, (th - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    pad_info = {"scale": float(scale), "offset_x": int(x0), "offset_y": int(y0)}
    return canvas, pad_info


# --------------------------------------------------------------------------
# Enhancement
# --------------------------------------------------------------------------
def apply_clahe(gray):
    """Contrast Limited Adaptive Histogram Equalization."""
    clahe = cv2.createCLAHE(clipLimit=settings.CLAHE_CLIP_LIMIT,
                            tileGridSize=settings.CLAHE_TILE_GRID_SIZE)
    return clahe.apply(gray)


def denoise(gray, method="gaussian"):
    """Reduce noise. 'gaussian' is the demonstration default; 'bilateral'
    (edge preserving) is provided for the comparison experiment required by
    the technical notes."""
    if method == "gaussian":
        return cv2.GaussianBlur(gray, settings.GAUSSIAN_KERNEL, 0)
    if method == "bilateral":
        return cv2.bilateralFilter(gray, 5, 40, 40)
    if method == "median":
        return cv2.medianBlur(gray, 3)
    raise ValueError("Unknown denoise method: %s" % method)


def detect_artifact_candidates(gray):
    """Identify candidate radiopaque artefacts / markers (very bright,
    compact regions). The mask is only RECORDED - artefacts are never
    inpainted automatically, because masking must not erase anatomy."""
    otsu_thr, _ = cv2.threshold(gray, 0, 255,
                                cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = (gray > otsu_thr + 60).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < 20:
            continue
        x, y, w, h = cv2.boundingRect(c)
        aspect = max(w, h) / max(1.0, min(w, h))
        if aspect < 6.0:                      # compact markers, not bone edges
            boxes.append([int(x), int(y), int(w), int(h)])
    return bright, boxes


# --------------------------------------------------------------------------
# Full pipeline
# --------------------------------------------------------------------------
def preprocess_image(image_path, output_path=None, use_clahe=True,
                     denoise_method="gaussian"):
    """Run the full preprocessing chain on one image.

    Returns (preprocessed_uint8, info_dict). If output_path is given the
    result is saved as PNG.
    """
    raw, meta = read_image(image_path)
    gray = to_grayscale(raw)
    gray8 = to_uint8(gray)
    resized, pad_info = resize_preserving_aspect(gray8)
    processed = apply_clahe(resized) if use_clahe else resized.copy()
    processed = denoise(processed, denoise_method)
    artifact_mask, artifact_boxes = detect_artifact_candidates(processed)

    info = {
        "original_shape": tuple(int(v) for v in raw.shape[:2]),
        "processed_shape": tuple(int(v) for v in processed.shape[:2]),
        "grayscale_applied": True,
        "clahe_applied": bool(use_clahe),
        "denoise_method": denoise_method,
        "pad_info": pad_info,
        "artifact_boxes": artifact_boxes,
        "pixel_spacing_mm": meta["pixel_spacing_mm"],
        "source_format": meta["source_format"],
    }
    if output_path is not None:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cv2.imwrite(output_path, processed)
    return processed, info


def preprocess_array(image, use_clahe=True, denoise_method="gaussian"):
    """Same pipeline for in-memory arrays (used by the Streamlit app)."""
    gray = to_grayscale(image)
    gray8 = to_uint8(gray)
    resized, pad_info = resize_preserving_aspect(gray8)
    processed = apply_clahe(resized) if use_clahe else resized.copy()
    processed = denoise(processed, denoise_method)
    info = {
        "original_shape": tuple(int(v) for v in image.shape[:2]),
        "processed_shape": tuple(int(v) for v in processed.shape[:2]),
        "clahe_applied": bool(use_clahe),
        "denoise_method": denoise_method,
        "pad_info": pad_info,
        "artifact_boxes": [],
        "pixel_spacing_mm": None,
        "source_format": "array",
    }
    return processed, info
