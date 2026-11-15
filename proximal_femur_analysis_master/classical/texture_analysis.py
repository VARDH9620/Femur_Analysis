"""
Texture and statistical analysis of trabecular ROIs.

Implements, with the documented parameter choices from config/settings.py:

* Masked GLCM (contrast, correlation, energy, homogeneity) - pairs are
  counted only where BOTH pixels belong to the valid ROI mask, so zero
  background cannot contaminate the co-occurrence statistics.
* Local Binary Pattern histogram (P=8, R=1, 'uniform') + summary stats.
* Shannon entropy on 64-level quantised intensities.
* Porosity-related radiographic proxy using the documented threshold rule
  'otsu_within_trabecular_roi' (fixed-threshold fallback is provided only
  for comparison and must be validated before reporting).
"""

import cv2
import numpy as np

from classical import settings


# --------------------------------------------------------------------------
# Masked GLCM
# --------------------------------------------------------------------------
def _quantize(roi_gray, mask, levels):
    """Quantise ROI intensities to `levels` grey levels (ROI pixels only)."""
    vals = roi_gray[mask > 0].astype(np.float32)
    if vals.size == 0:
        return None, None
    lo, hi = float(vals.min()), float(vals.max())
    if hi <= lo:
        q = np.zeros_like(roi_gray, dtype=np.int32)
    else:
        q = np.floor((roi_gray.astype(np.float32) - lo) /
                     (hi - lo + 1e-9) * (levels - 1)).astype(np.int32)
    q[mask == 0] = -1                       # invalid marker
    return q, (lo, hi)


def masked_glcm_features(roi_gray, mask, levels=None, distances=None,
                         angles=None):
    """Gray-level co-occurrence features computed inside the ROI mask only.

    For each (distance, angle) pair, pairs (p, p+d) are counted only when
    both quantised levels are >= 0 (both pixels valid). The resulting
    co-occurrence matrix is normalised per offset and features are averaged
    over offsets, giving consistent valid-pair counting across ROIs.
    """
    levels = levels or settings.GLCM_LEVELS
    distances = distances or settings.GLCM_DISTANCES
    angles = angles or settings.GLCM_ANGLES

    q, _ = _quantize(roi_gray, mask, levels)
    if q is None:
        return None

    feats = {"contrast": [], "correlation": [], "energy": [], "homogeneity": []}
    h, w = q.shape
    for dist in distances:
        for ang in angles:
            dx, dy = int(round(dist * np.cos(ang))), int(round(dist * np.sin(ang)))
            glcm = np.zeros((levels, levels), dtype=np.float64)
            # valid-pair coordinates
            xs0 = np.arange(h)
            ys0 = np.arange(w)
            g1 = q[:, :]
            if dy >= 0:
                rows1, rows2 = slice(0, h - abs(dy)), slice(abs(dy), h)
            else:
                rows1, rows2 = slice(abs(dy), h), slice(0, h - abs(dy))
            if dx >= 0:
                cols1, cols2 = slice(0, w - abs(dx)), slice(abs(dx), w)
            else:
                cols1, cols2 = slice(abs(dx), w), slice(0, w - abs(dx))
            a = g1[rows1, cols1]
            b = q[rows2, cols2]
            valid = (a >= 0) & (b >= 0)
            if not np.any(valid):
                continue
            np.add.at(glcm, (a[valid], b[valid]), 1.0)
            total = glcm.sum()
            if total <= 0:
                continue
            p = glcm / total
            i = np.arange(levels, dtype=np.float64)
            I, J = np.meshgrid(i, i, indexing="ij")
            feats["contrast"].append(float(np.sum(p * (I - J) ** 2)))
            mu_i, mu_j = float(np.sum(p * I)), float(np.sum(p * J))
            sg_i = float(np.sqrt(np.sum(p * (I - mu_i) ** 2)))
            sg_j = float(np.sqrt(np.sum(p * (J - mu_j) ** 2)))
            if sg_i > 1e-12 and sg_j > 1e-12:
                corr = float(np.sum(p * (I - mu_i) * (J - mu_j)) / (sg_i * sg_j))
            else:
                corr = 1.0
            feats["correlation"].append(corr)
            feats["energy"].append(float(np.sum(p ** 2)))
            feats["homogeneity"].append(
                float(np.sum(p / (1.0 + (I - J) ** 2))))

    if not feats["contrast"]:
        return None
    return {k: float(np.mean(v)) for k, v in feats.items()}


# --------------------------------------------------------------------------
# Local Binary Pattern
# --------------------------------------------------------------------------
def lbp_features(roi_gray, mask):
    """LBP (P=8, R=1, uniform) histogram + summary statistics in the ROI."""
    from skimage.feature import local_binary_pattern

    vals = roi_gray[mask > 0]
    if vals.size < 16:
        return None
    lbp = local_binary_pattern(roi_gray, settings.LBP_P, settings.LBP_R,
                               method=settings.LBP_METHOD)
    n_bins = settings.LBP_P + 2
    hist, _ = np.histogram(lbp[mask > 0], bins=np.arange(n_bins + 1),
                           range=(0, n_bins))
    hist = hist.astype(float)
    total = hist.sum()
    if total <= 0:
        return None
    hist_norm = hist / total
    uniform_ratio = float(hist_norm[-1])          # 'uniform' class bin
    p = hist_norm[hist_norm > 0]
    lbp_entropy = float(-np.sum(p * np.log2(p)))
    return {
        "histogram": hist_norm.tolist(),
        "uniform_ratio": uniform_ratio,
        "entropy_bits": lbp_entropy,
        "n_codes": int(total),
    }


# --------------------------------------------------------------------------
# Entropy
# --------------------------------------------------------------------------
def shannon_entropy(roi_gray, mask, levels=None):
    """Shannon entropy H = -sum p_i log2(p_i) on quantised intensities."""
    levels = levels or settings.ENTROPY_LEVELS
    vals = roi_gray[mask > 0]
    if vals.size == 0:
        return None
    lo, hi = float(vals.min()), float(vals.max())
    if hi <= lo:
        return 0.0
    q = np.floor((vals.astype(np.float32) - lo) / (hi - lo + 1e-9) *
                 (levels - 1)).astype(np.int64)
    histogram = np.bincount(q, minlength=levels).astype(float)
    probabilities = histogram / histogram.sum()
    probabilities = probabilities[probabilities > 0]
    return float(-np.sum(probabilities * np.log2(probabilities)))


# --------------------------------------------------------------------------
# Porosity-related radiographic proxy
# --------------------------------------------------------------------------
def porosity_proxy(roi_gray, mask, rule=None, fixed_threshold=None):
    """Fraction of low-intensity pixels inside the valid bone ROI (percent).

    rule='otsu_within_trabecular_roi' (documented default): the threshold
    is the Otsu threshold computed on the ROI pixels themselves, applied
    consistently to every side and image. A fixed threshold (default 50)
    is provided only as an illustrative fallback from the specification.
    """
    rule = rule or settings.POROSITY_THRESHOLD_RULE
    valid = roi_gray[mask > 0]
    if valid.size < 16:
        return None, None
    if rule == "otsu_within_trabecular_roi":
        thr, _ = cv2.threshold(valid.astype(np.uint8), 0, 255,
                               cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        thr = float(fixed_threshold or settings.POROSITY_FIXED_THRESHOLD)
    low = int(np.count_nonzero(valid < thr))
    return float(low / valid.size * 100.0), float(thr)
