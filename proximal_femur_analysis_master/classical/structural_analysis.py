"""
Module 5 - Structural, geometric and trabecular analysis.

Converts extracted ROIs into the numerical measurements defined in the
specification (Section 9). All measurements are computed independently
for the left and right sides and reported in pixels or dimensionless
ratios unless valid DICOM pixel spacing / a calibration marker exists.

Measurements that cannot be computed (missing ROI / landmark) are
returned as None - never estimated, never zero.
"""

import cv2
import numpy as np

from classical import settings
from classical.texture_analysis import (lbp_features, masked_glcm_features,
                                      porosity_proxy, shannon_entropy)


# --------------------------------------------------------------------------
# Geometric measurements (head radius / neck width / NSA come from the
# ROI decomposition; CWR is computed here on the neck cross-section)
# --------------------------------------------------------------------------
def _cross_section_samples(crop, center, direction, half_length):
    """Intensity samples along the line through `center` perpendicular to
    `direction`, over +/- half_length pixels."""
    u = np.array([-direction[1], direction[0]], dtype=np.float64)
    h, w = crop.shape[:2]
    ts = np.arange(-half_length, half_length + 1)
    pts = center[None, :] + ts[:, None] * u[None, :]
    xs = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
    ys = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
    return crop[ys, xs].astype(np.float64), ts


def compute_cortical_width_ratio(crop, decomposition, delta=None):
    """CWR = (W_c1 + W_c2) / W_b on the femoral-neck cross-section.

    Cortical bone is the radiopaque outer band; a cross-section Otsu
    threshold separates cortex from the trabecular interior. The threshold
    is validated per cross-section rather than assumed global.
    """
    delta = settings.CORTICAL_THRESHOLD_DELTA if delta is None else delta
    center, direction = decomposition.get("neck_center"), None
    if center is None or decomposition.get("neck_axis") is None:
        return None
    (ax, ay), (bx, by) = decomposition["neck_axis"]
    direction = np.array([bx - ax, by - ay], dtype=np.float64)
    n = np.linalg.norm(direction)
    if n < 1e-6:
        return None
    direction /= n
    neck_width = decomposition.get("neck_width_px")
    if not neck_width:
        return None
    center = np.asarray(center, dtype=np.float64)
    half = int(np.ceil(neck_width / 2.0)) + 2
    samples, _ = _cross_section_samples(crop, center, direction, half)

    # Keep only the bone run through the neck centre
    xs = center[0] + np.arange(-half, half + 1) * (-direction[1])
    ys = center[1] + np.arange(-half, half + 1) * direction[0]
    h, w = crop.shape[:2]
    inside = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    samples = samples[inside]

    thr0, _ = cv2.threshold(samples.astype(np.uint8), 0, 255,
                            cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cortical = samples >= max(0.0, thr0 - delta)
    w_b = float(len(samples))
    if w_b < 6:
        return None

    def edge_run(mask_vec):
        run = 0
        for v in mask_vec:
            if v:
                run += 1
            else:
                break
        return float(run)

    w_c1 = edge_run(cortical)
    w_c2 = edge_run(cortical[::-1])
    return float((w_c1 + w_c2) / w_b)


# --------------------------------------------------------------------------
# Trabecular / structural measurements on the trabecular ROI
# --------------------------------------------------------------------------
def _trabecular_binary(crop, roi_mask):
    """Binarise the trabecular pattern inside the ROI (Otsu on ROI pixels).
    Bone (radiopaque) is the bright class."""
    valid = crop[roi_mask > 0]
    if valid.size < 32:
        return None
    thr, _ = cv2.threshold(crop, 0, 255,
                           cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bone = ((crop > thr) & (roi_mask > 0)).astype(np.uint8)
    if bone.sum() < 32:
        return None
    return bone


def edge_density(crop, roi_mask):
    """ED = N_edge / N_ROI (Canny edges inside the valid ROI)."""
    edges = cv2.Canny(crop, settings.CANNY_LOW, settings.CANNY_HIGH)
    n_roi = int(np.count_nonzero(roi_mask))
    if n_roi == 0:
        return None
    n_edge = int(np.count_nonzero((edges > 0) & (roi_mask > 0)))
    return float(n_edge / n_roi)


def skeleton_metrics(crop, roi_mask):
    """Skeleton density, connectivity proxies and spacing proxy.

    Skeleton of the binarised trabecular pattern (Otsu inside the ROI).
    Connectivity uses explicit neighbour analysis: skeleton pixels with
    one 8-neighbour are endpoints; pixels with >=3 neighbours are
    clustered into connected junction NODES (not individual pixels).
    Spacing proxy convention: d_i = 2 x distance-transform radius at the
    skeleton pixel - a width-like proxy, NOT a direct measurement of
    inter-trabecular spacing.
    """
    from skimage.morphology import skeletonize

    bone = _trabecular_binary(crop, roi_mask)
    if bone is None:
        return None, None, None, None
    n_roi = int(np.count_nonzero(roi_mask))
    skeleton = skeletonize(bone > 0).astype(np.uint8)
    n_skel = int(np.count_nonzero(skeleton))
    if n_skel == 0 or n_roi == 0:
        return None, None, None, None

    skeleton_density = n_skel / n_roi

    # neighbour counts (8-connectivity)
    padded = np.pad(skeleton, 1)
    neighbours = np.zeros_like(skeleton, dtype=np.int32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            neighbours += np.roll(np.roll(skeleton, dy, axis=0), dx, axis=1)
    endpoints = (skeleton > 0) & (neighbours == 1)
    junction_pixels = (skeleton > 0) & (neighbours >= 3)
    n_endpoint = int(np.count_nonzero(endpoints))

    # cluster junction pixels into nodes
    n_nodes, _ = cv2.connectedComponents(junction_pixels.astype(np.uint8))
    n_junction = max(0, n_nodes - 1)

    j_d = n_junction / n_skel
    e_d = n_endpoint / n_skel

    # spacing proxy (documented convention: 2 x DT radius at skeleton px)
    dist = cv2.distanceTransform((bone > 0).astype(np.uint8), cv2.DIST_L2, 3)
    d_vals = dist[skeleton > 0]
    spacing_proxy = float(np.mean(2.0 * d_vals)) if d_vals.size else None

    return skeleton_density, j_d, e_d, spacing_proxy


def orientation_coherence(crop, roi_mask, sigma=2.0):
    """Structure-tensor coherence C = (l1 - l2) / (l1 + l2 + eps).

    Computed on the grayscale crop; the mean coherence over valid ROI
    pixels is reported. Higher coherence = more directionally organised
    local gradients (not necessarily healthier bone).
    """
    from skimage.feature import structure_tensor
    from skimage.feature import structure_tensor_eigenvalues

    if np.count_nonzero(roi_mask) < 32:
        return None
    img = crop.astype(np.float64) / 255.0
    a_elems = structure_tensor(img, sigma=sigma, order="rc")
    l1, l2 = structure_tensor_eigenvalues(a_elems)
    coh = (l1 - l2) / (l1 + l2 + 1e-9)
    vals = coh[roi_mask > 0]
    if vals.size == 0:
        return None
    return float(np.mean(vals))


# --------------------------------------------------------------------------
# Full per-side measurement table
# --------------------------------------------------------------------------
MEASUREMENT_ROWS = [
    ("femoral_head_radius_px", "Femoral-head radius", "Pixels"),
    ("femoral_neck_width_px", "Femoral-neck width", "Pixels"),
    ("neck_shaft_angle_deg", "Neck-shaft angle", "Degrees"),
    ("cortical_width_ratio", "Cortical-width ratio", "Ratio"),
    ("edge_density", "Edge density", "Ratio"),
    ("skeleton_density", "Skeleton density", "Ratio"),
    ("orientation_coherence", "Orientation coherence", "Ratio"),
    ("junction_density", "Connectivity proxy (junctions)", "Ratio"),
    ("endpoint_density", "Connectivity proxy (endpoints)", "Ratio"),
    ("spacing_proxy_px", "Trabecular-spacing proxy", "Pixels"),
    ("glcm_contrast", "GLCM contrast", "Dimensionless"),
    ("glcm_correlation", "GLCM correlation", "Dimensionless"),
    ("glcm_energy", "GLCM energy", "Dimensionless"),
    ("glcm_homogeneity", "GLCM homogeneity", "Dimensionless"),
    ("lbp_uniform_ratio", "LBP uniform-pattern ratio", "Ratio"),
    ("entropy_bits", "Entropy", "Bits"),
    ("porosity_proxy_percent", "Porosity-related radiographic proxy", "%"),
]


def measure_side(crop, decomposition):
    """Compute the full measurement table for one proximal-femur side.

    `crop` is the grayscale femur crop; `decomposition` is the dict
    returned by modules.roi_extraction.extract_side_rois.
    """
    trab = decomposition.get("trabecular_mask")
    out = {key: None for key, _, _ in MEASUREMENT_ROWS}
    if crop is None or trab is None or np.count_nonzero(trab) < 32:
        return out

    out["femoral_head_radius_px"] = decomposition.get("head_radius_px")
    out["femoral_neck_width_px"] = decomposition.get("neck_width_px")
    out["neck_shaft_angle_deg"] = decomposition.get("nsa_deg")
    out["cortical_width_ratio"] = compute_cortical_width_ratio(crop,
                                                               decomposition)
    out["edge_density"] = edge_density(crop, trab)
    skel = skeleton_metrics(crop, trab)
    out["skeleton_density"] = skel[0]
    out["junction_density"] = skel[1]
    out["endpoint_density"] = skel[2]
    out["spacing_proxy_px"] = skel[3]
    out["orientation_coherence"] = orientation_coherence(crop, trab)

    glcm = masked_glcm_features(crop, trab)
    if glcm:
        out["glcm_contrast"] = glcm["contrast"]
        out["glcm_correlation"] = glcm["correlation"]
        out["glcm_energy"] = glcm["energy"]
        out["glcm_homogeneity"] = glcm["homogeneity"]

    lbp = lbp_features(crop, trab)
    if lbp:
        out["lbp_uniform_ratio"] = lbp["uniform_ratio"]

    out["entropy_bits"] = shannon_entropy(crop, trab)
    porosity, _ = porosity_proxy(crop, trab)
    out["porosity_proxy_percent"] = porosity
    return out


def measurements_to_rows(measurements, side):
    """Convert a measurement dict to (measurement, value, unit) rows."""
    rows = []
    for key, label, unit in MEASUREMENT_ROWS:
        value = measurements.get(key)
        if value is not None:
            value = float(value)
        rows.append((label, side, value, unit))
    return rows
