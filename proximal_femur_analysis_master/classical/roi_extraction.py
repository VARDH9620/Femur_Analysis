"""
Module 4 - Side-specific ROI extraction using OpenCV.

Given one femur crop and its binary mask, this module locates the
anatomical sub-regions required by the specification:

    femoral head -> femoral neck -> trochanteric region ->
    proximal shaft -> trabecular (internal neck) region

Method (documented):
 1. Head centre   : maximum of the distance transform restricted to the
                    upper part of the mask (largest inscribed circle).
 2. Head radius   : ellipse fitted to the head contour arc,
                    r_eq = sqrt(a*b)/2 (spec Eq. for femoral-head radius).
 3. Medial axis   : the skeleton of the mask is computed and the longest
                    8-connected path from the head centre to the distal
                    end (geodesic centre-line of the proximal femur) is
                    extracted by BFS. The width profile along this path
                    is twice the distance-transform value, so it follows
                    the curved femur without assuming any orientation.
 4. Neck          : the narrowest stretch of the path width profile
                    beyond the head; the width is refined with a
                    perpendicular boundary run (spec 9.2: measurement
                    line perpendicular to the neck axis) and the neck
                    axis is the local path tangent.
 5. Shaft axis    : PCA of the pure proximal-shaft region below the
                    neck base (junction).
 6. Trochanter    : band between the junction and ~2.2 neck-widths
                    deeper (covers greater and lesser trochanters).
 7. Proximal shaft: remaining band below the trochanteric region.
 8. Trabecular ROI: erosion of the neck band mask (interior only).

This is a geometric approximation only; for accurate subregion
extraction the spec requires annotated landmarks (head centre, neck
endpoints, shaft-axis points) and these heuristics must be validated
against such annotations.

All outputs are in pixels. Values that cannot be computed are returned
as None (never estimated or zero).
"""

import cv2
import numpy as np

from classical import settings


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _bfs_depth(parent, node):
    """Depth of `node` in the BFS parent tree (path length to root)."""
    depth = 0
    while parent[node] is not None:
        node = parent[node]
        depth += 1
    return depth


def _smooth_median(values, window):
    """Running-median smoother (suppresses narrow dips/spikes)."""
    values = np.asarray(values, dtype=float)
    if window < 3 or len(values) < window:
        return values.copy()
    pad = window // 2
    padded = np.pad(values, pad, mode="edge")
    return np.array([np.median(padded[i:i + window])
                     for i in range(len(values))])


def _pca_axis(points):
    """Return unit principal direction of a point set (Nx2, x=col, y=row)."""
    pts = np.asarray(points, dtype=np.float64)
    mean = pts.mean(axis=0)
    cov = np.cov((pts - mean).T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    direction = eigvecs[:, np.argmax(eigvals)]
    return direction / np.linalg.norm(direction), mean


def _perp(v):
    return np.array([-v[1], v[0]], dtype=np.float64)


def _run_length_and_midpoint(mask_bool, center, direction):
    """Length of the contiguous mask run through `center` along
    `direction`, and the run midpoint. Returns (length, midpoint|None)."""
    u = _perp(direction)  # sampling direction is perpendicular to the axis
    if not mask_bool[int(round(center[1])), int(round(center[0]))]:
        found = False
        for r in (1, 2, 3):
            for offset in (r, -r):
                p = center + offset * u
                x, y = int(round(p[0])), int(round(p[1]))
                if 0 <= y < mask_bool.shape[0] and 0 <= x < mask_bool.shape[1] \
                        and mask_bool[y, x]:
                    center, found = p.astype(float), True
                    break
            if found:
                break
        if not found:
            return 0.0, None
    h, w = mask_bool.shape
    lo = 0
    while True:
        p = center - (lo + 1) * u
        x, y = int(round(p[0])), int(round(p[1]))
        if not (0 <= x < w and 0 <= y < h) or not mask_bool[y, x]:
            break
        lo += 1
    hi = 0
    while True:
        p = center + (hi + 1) * u
        x, y = int(round(p[0])), int(round(p[1]))
        if not (0 <= x < w and 0 <= y < h) or not mask_bool[y, x]:
            break
        hi += 1
    length = float(lo + hi + 1)
    midpoint = center + (hi - lo) / 2.0 * u
    return length, midpoint


def _smooth(values, window):
    if window < 3:
        return np.asarray(values, dtype=float)
    kernel = np.ones(int(window)) / float(window)
    return np.convolve(values, kernel, mode="same")


def extract_femur_roi(image, mask):
    """Whole-femur crop + trabecular candidate (spec Section 8.3)."""
    if image.shape[:2] != mask.shape[:2]:
        raise ValueError("Image and mask dimensions differ")
    binary = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("Femur mask is empty")
    contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(contour)
    femur_crop = image[y:y + h, x:x + w]
    mask_crop = binary[y:y + h, x:x + w]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                       settings.TRABECULAR_EROSION_KERNEL)
    interior = cv2.erode(mask_crop, kernel)
    return femur_crop, mask_crop, interior, (x, y, w, h)


# --------------------------------------------------------------------------
# Main anatomical decomposition
# --------------------------------------------------------------------------
def decompose_femur(mask, head_search_fraction=None):
    """Decompose a proximal-femur mask into anatomical ROIs.

    Returns a result dict; numeric fields are None when not computable.
    Coordinates are (x, y) = (column, row) in mask pixel units.
    """
    head_search_fraction = head_search_fraction or settings.HEAD_SEARCH_FRACTION
    binary = (mask > 0).astype(np.uint8)
    if cv2.countNonZero(binary) == 0:
        raise ValueError("Femur mask is empty")

    result = {
        "head_center": None, "head_radius_px": None, "head_mask": None,
        "neck_mask": None, "neck_center": None, "neck_axis": None,
        "neck_width_px": None, "trochanter_mask": None, "shaft_mask": None,
        "shaft_axis": None, "trabecular_mask": None, "nsa_deg": None,
        "bbox_xywh": None, "profile_t": None, "profile_w": None,
    }

    # --- bounding box -----------------------------------------------------
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea)
    bx, by, bw, bh = cv2.boundingRect(contour)
    result["bbox_xywh"] = [int(bx), int(by), int(bw), int(bh)]

    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 3)

    # --- 1. head centre: topmost large inscribed circle --------------------
    # Regional maxima of the distance transform inside the upper part of
    # the mask are candidate centres; the head is the TOPMOST candidate
    # whose radius is close to the global maximum (the femoral head is the
    # largest and highest inscribed circle of the proximal femur; greater
    # / lesser trochanters sit lower and are less inscribed).
    upper_zone = np.zeros_like(binary)
    head_rows = int(by + head_search_fraction * min(bh, binary.shape[0] - by) * 0.8)
    upper_zone[by:max(by + 1, head_rows), bx:bx + bw] = \
        binary[by:max(by + 1, head_rows), bx:bx + bw]
    zone_dist = np.where(upper_zone > 0, dist, 0.0)
    global_max = float(zone_dist.max())
    if global_max < 3.0:
        return result                     # mask too small / degenerate
    regional_max = (zone_dist >= cv2.dilate(zone_dist, np.ones((15, 15),
                                                             np.uint8)) - 1e-6) \
        & (upper_zone > 0)
    cand_ys, cand_xs = np.nonzero(regional_max &
                                  (zone_dist >= 0.85 * global_max))
    if len(cand_ys) == 0:
        cand_ys, cand_xs = np.nonzero(zone_dist == global_max)
    top = int(np.lexsort((cand_xs, cand_ys))[0])   # topmost candidate
    hy, hx = int(cand_ys[top]), int(cand_xs[top])
    head_radius = float(zone_dist[hy, hx])
    head_center = np.array([float(hx), float(hy)])
    result["head_center"] = (float(hx), float(hy))
    result["head_radius_px"] = head_radius

    # --- 2. head radius by ellipse fit on the head contour arc ------------
    head_arc = contour[(np.linalg.norm(
        contour.reshape(-1, 2).astype(float) - head_center, axis=1)
        <= 1.20 * head_radius)]
    if len(head_arc) >= 5:
        (ecx, ecy), (MA, ma), _ = cv2.fitEllipse(head_arc.reshape(-1, 1, 2))
        result["head_radius_px"] = float(np.sqrt(MA * ma) / 2.0)
        result["head_center"] = (float(ecx), float(ecy))
        head_center = np.array([ecx, ecy])
    head_mask = np.zeros_like(binary)
    cv2.circle(head_mask, (int(round(head_center[0])),
                           int(round(head_center[1]))),
               int(round(1.05 * head_radius)), 1, -1)
    result["head_mask"] = (head_mask & binary).astype(np.uint8)

    # --- 3. medial-axis path from the head to the distal end ---------------
    # The skeleton (medial axis) of the mask is extracted and the longest
    # 8-connected path starting at the head centre is recovered with a
    # BFS. The width profile along this centre-line is twice the distance
    # transform, which follows the curved femur robustly (no assumption
    # that the bone is vertical, no boundary-grazing artefacts).
    from skimage.morphology import skeletonize
    from collections import deque

    mask_bool = binary.astype(bool)
    skel = skeletonize(binary > 0)
    skel_ys, skel_xs = np.nonzero(skel)
    if len(skel_ys) < 8:
        return result
    skel_set = set(zip(skel_ys.tolist(), skel_xs.tolist()))
    d_to_head = np.linalg.norm(np.column_stack((skel_xs, skel_ys)) -
                               head_center, axis=1)
    start = (int(skel_ys[np.argmin(d_to_head)]),
             int(skel_xs[np.argmin(d_to_head)]))
    parent = {start: None}
    order = deque([start])
    while order:
        cur = order.popleft()
        cy, cx = cur
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                nxt = (cy + dy, cx + dx)
                if nxt in skel_set and nxt not in parent:
                    parent[nxt] = cur
                    order.append(nxt)
    if len(parent) < 8:
        return result
    end = max(parent, key=lambda n: _bfs_depth(parent, n))
    path = []
    cur = end
    while cur is not None:
        path.append(cur)
        cur = parent[cur]
    path.reverse()                       # head -> distal
    path = np.array(path, dtype=np.int64)
    path_xy = path[:, ::-1].astype(np.float64)          # (x, y)

    width_path = 2.0 * dist[path[:, 0], path[:, 1]]     # 2 x DT radius
    result["profile_t"] = np.arange(len(path_xy), dtype=float)
    result["profile_w"] = width_path

    dist_from_head = np.linalg.norm(path_xy - head_center, axis=1)
    beyond = np.nonzero(dist_from_head > 1.02 * head_radius)[0]
    if len(beyond) < 4:
        return result
    i0 = int(beyond[0])

    # Median-smoothed width profile: the concave corner where the neck
    # meets the head creates a narrow local DT dip that must not be
    # mistaken for the neck minimum.
    w_smooth = _smooth_median(width_path, 7)
    idx_min = i0 + int(np.argmin(w_smooth[i0:]))
    if width_path[idx_min] < 4.0:
        return result

    # contiguous narrow stretch (<= 1.30 x minimum DT width); its middle
    # is the neck centre, its distal end defines the junction. A cap of
    # 60% of the path length guards against pathological profiles.
    max_stretch = int(0.60 * len(path_xy))
    lo = hi = idx_min
    while (lo - 1 >= i0 and hi - lo + 2 <= max_stretch and
           w_smooth[lo - 1] <= 1.30 * w_smooth[idx_min]):
        lo -= 1
    while (hi + 1 < len(path_xy) and hi - lo + 2 <= max_stretch and
           w_smooth[hi + 1] <= 1.30 * w_smooth[idx_min]):
        hi += 1
    idx_mid = (lo + hi) // 2
    neck_center = path_xy[idx_mid]

    # neck axis = local path tangent, oriented away from the head
    seg = path_xy[max(0, idx_mid - 12):idx_mid + 13]
    neck_axis_dir, _ = _pca_axis(seg)
    if np.dot(neck_axis_dir, neck_center - head_center) < 0:
        neck_axis_dir = -neck_axis_dir

    # refine the width on a line perpendicular to the neck axis (spec 9.2)
    refined_len, refined_mid = _run_length_and_midpoint(
        mask_bool, neck_center, neck_axis_dir)
    neck_width = float(refined_len) if refined_len > 0 else \
        float(np.median(w_smooth[lo:hi + 1]))
    if refined_len > 0:
        neck_center = np.asarray(refined_mid, dtype=np.float64)
    result["neck_center"] = (float(neck_center[0]), float(neck_center[1]))
    result["neck_width_px"] = float(neck_width)
    result["neck_axis"] = (
        (float(head_center[0]), float(head_center[1])),
        (float(neck_center[0] + neck_axis_dir[0] * 40),
         float(neck_center[1] + neck_axis_dir[1] * 40)))

    # --- 4. neck band, junction, trochanteric and shaft regions ------------
    u = neck_axis_dir
    junction = path_xy[hi] + u * (0.35 * neck_width)

    neck_mask = np.zeros_like(binary)
    for k in range(lo, hi + 1):
        p = path_xy[k]
        run, mid = _run_length_and_midpoint(mask_bool, p, u)
        if run <= 0:
            continue
        r_disk = max(2.0, min(run, 1.5 * neck_width) / 2.0)
        cv2.circle(neck_mask, (int(round(mid[0])), int(round(mid[1]))),
                   int(round(r_disk)), 1, -1)
    neck_mask = (neck_mask & binary).astype(np.uint8)
    result["neck_mask"] = neck_mask

    # trochanteric band: below the junction, ~2.2 neck-widths deep
    # proximal shaft: below the trochanteric band (documented geometric
    # approximation; landmark annotation would refine these boundaries)
    band_h = 2.2 * neck_width
    y_j = int(round(junction[1]))
    y_s = int(round(junction[1] + band_h))
    troch_zone = np.zeros_like(binary)
    troch_zone[min(y_j, binary.shape[0] - 1):, :] = 1
    troch_zone[min(y_s, binary.shape[0]):, :] = 0
    shaft_zone = np.zeros_like(binary)
    if y_s < binary.shape[0]:
        shaft_zone[y_s:, :] = 1
    result["trochanter_mask"] = (binary & troch_zone).astype(np.uint8)
    shaft = (binary & shaft_zone).astype(np.uint8)
    result["shaft_mask"] = shaft

    # --- 5. shaft axis = PCA of the pure proximal-shaft region -------------
    ys_s, xs_s = np.nonzero(shaft)
    if len(ys_s) >= 5:
        shaft_dir, _ = _pca_axis(np.column_stack((xs_s, ys_s)))
        if shaft_dir[1] < 0:
            shaft_dir = -shaft_dir
        result["shaft_axis"] = (
            (float(junction[0]), float(junction[1])),
            (float(junction[0] + shaft_dir[0] * 60),
             float(junction[1] + shaft_dir[1] * 60)))

        # --- NSA ----------------------------------------------------------
        # theta = arccos(u.v/(|u||v|)) is the acute angle between the neck
        # direction (head -> shaft base, pointing distally) and the
        # downward shaft direction. The conventional caput-collum-diaphyseal
        # angle (NSA, ~120-140 deg in adults) is the OBTUSE angle between
        # the two axis LINES, i.e. 180 deg - theta when theta < 90 deg.
        cosang = float(np.clip(np.dot(u, shaft_dir) /
                               (np.linalg.norm(u) * np.linalg.norm(shaft_dir)),
                               -1.0, 1.0))
        theta = float(np.degrees(np.arccos(cosang)))
        result["nsa_deg"] = (180.0 - theta) if theta < 90.0 else theta

    # --- 6. trabecular ROI: eroded interior of the neck band ----------------
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                       settings.TRABECULAR_EROSION_KERNEL)
    trab = cv2.erode(neck_mask, kernel)
    result["trabecular_mask"] = trab.astype(np.uint8)
    return result


def extract_side_rois(image, mask):
    """Convenience wrapper: anatomical decomposition + standard crops."""
    decomposition = decompose_femur(mask)
    femur_crop, mask_crop, interior, bbox = extract_femur_roi(image, mask)
    decomposition["femur_crop"] = femur_crop
    decomposition["mask_crop"] = mask_crop
    decomposition["bbox"] = bbox
    decomposition["interior_candidate"] = interior
    return decomposition
