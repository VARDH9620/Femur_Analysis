"""Module 5b - Research figure visualisation helpers.

All functions write PNG files into the outputs/figures directory (or a
caller-supplied path). Chinese-free labels only (English labels), so no
CJK font handling is required inside the project itself.
"""

import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# English-only research figures; DejaVu Sans ships with matplotlib.
plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# ROI overlay colours (BGR)
ROI_COLORS = {
    "head": (40, 116, 255),        # amber
    "neck": (80, 220, 60),         # green
    "trochanter": (200, 120, 0),   # blue-ish
    "shaft": (0, 200, 200),        # yellow
    "trabecular": (255, 80, 80),   # red
}


def _to_bgr(gray):
    if gray.ndim == 2:
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    return gray


def save_panel(images, titles, path, ncols=None, figsize=None, cmap="gray"):
    """Save a grid of grayscale images with titles as one PNG panel."""
    n = len(images)
    ncols = ncols or min(3, n)
    nrows = int(np.ceil(n / ncols))
    figsize = figsize or (3.2 * ncols, 3.4 * nrows)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize,
                             constrained_layout=True)
    axes = np.atleast_1d(axes).reshape(-1)
    for ax in axes[n:]:
        ax.axis("off")
    for ax, img, title in zip(axes, images, titles):
        ax.imshow(img, cmap=cmap)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def overlay_detection(image, detections, path):
    """Draw side-specific localisation boxes with labels/confidence."""
    vis = _to_bgr(image).copy()
    for side, det in detections.items():
        if det is None:
            continue
        x1, y1, x2, y2 = [int(round(v)) for v in det["bbox_xyxy"]]
        color = (60, 60, 255) if side == "Left" else (60, 200, 60)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 3)
        label = "%s_Femur %.2f (%s)" % (side, det.get("confidence", 0.0),
                                        det.get("source", ""))
        y_text = y1 - 10 if y1 - 10 > 12 else y2 + 22
        cv2.putText(vis, label, (x1, y_text), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, color, 2, cv2.LINE_AA)
    return save_panel([cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)],
                      ["Localisation"], path)


def overlay_mask(image, mask, path, alpha=0.45):
    """Overlay a binary mask on the grayscale image."""
    vis = _to_bgr(image).copy()
    color = np.zeros_like(vis)
    color[:, :, 1] = 255
    m = mask > 0
    vis[m] = (alpha * color[m] + (1 - alpha) * vis[m]).astype(np.uint8)
    contours, _ = cv2.findContours((mask > 0).astype(np.uint8),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, contours, -1, (0, 255, 255), 2)
    return save_panel([cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)],
                      ["Segmentation overlay"], path)


def overlay_rois(image, decomposition, path):
    """Overlay the anatomical ROI decomposition with a colour legend."""
    vis = _to_bgr(image).copy()
    mapping = [("head", decomposition.get("head_mask")),
               ("neck", decomposition.get("neck_mask")),
               ("trochanter", decomposition.get("trochanter_mask")),
               ("shaft", decomposition.get("shaft_mask")),
               ("trabecular", decomposition.get("trabecular_mask"))]
    for name, roi in mapping:
        if roi is None:
            continue
        contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, ROI_COLORS[name], 2)
    if decomposition.get("head_center") is not None:
        cx, cy = decomposition["head_center"]
        cv2.drawMarker(vis, (int(cx), int(cy)), (255, 255, 255),
                       cv2.MARKER_CROSS, 14, 2)
    if decomposition.get("neck_axis"):
        (ax, ay), (bx, by) = decomposition["neck_axis"]
        cv2.line(vis, (int(ax), int(ay)), (int(bx), int(by)),
                 ROI_COLORS["neck"], 2)
    if decomposition.get("shaft_axis"):
        (ax, ay), (bx, by) = decomposition["shaft_axis"]
        cv2.line(vis, (int(ax), int(ay)), (int(bx), int(by)),
                 ROI_COLORS["shaft"], 2)
    return save_panel([cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)],
                      ["Anatomical ROI decomposition"], path)


def overlay_contours(image, mask, path):
    vis = _to_bgr(image).copy()
    contours, _ = cv2.findContours((mask > 0).astype(np.uint8),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, contours, -1, (0, 255, 0), 2)
    return save_panel([cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)],
                      ["External contours"], path)


def draw_nsa(image, decomposition, path):
    """Annotate the neck-shaft angle with the two axes."""
    vis = _to_bgr(image).copy()
    if decomposition.get("neck_axis"):
        (ax, ay), (bx, by) = decomposition["neck_axis"]
        cv2.arrowedLine(vis, (int(ax), int(ay)), (int(bx), int(by)),
                        (80, 220, 60), 3, tipLength=0.04)
    if decomposition.get("shaft_axis"):
        (ax, ay), (bx, by) = decomposition["shaft_axis"]
        cv2.arrowedLine(vis, (int(ax), int(ay)), (int(bx), int(by)),
                        (0, 200, 200), 3, tipLength=0.04)
    nsa = decomposition.get("nsa_deg")
    if nsa is not None and decomposition.get("neck_center"):
        cx, cy = decomposition["neck_center"]
        cv2.putText(vis, "NSA = %.1f deg" % nsa, (int(cx) - 60, int(cy) + 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2,
                    cv2.LINE_AA)
    return save_panel([cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)],
                      ["Neck-shaft angle"], path)


def bar_compare(measurements_left, measurements_right, keys, labels,
                title, path):
    """Grouped bar chart comparing left vs right for selected metrics."""
    x = np.arange(len(keys))
    left_vals = [float(measurements_left.get(k) or 0.0) for k in keys]
    right_vals = [float(measurements_right.get(k) or 0.0) for k in keys]
    fig, ax = plt.subplots(figsize=(7.2, 4.2), constrained_layout=True)
    ax.bar(x - 0.18, left_vals, width=0.36, label="Left (patient)", color="#4C72B0")
    ax.bar(x + 0.18, right_vals, width=0.36, label="Right (patient)", color="#DD8452")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path
