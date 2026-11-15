"""Visualization utilities: overlays, scale bars, annotated reports."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import cv2
import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.font_manager as fm
    fm.fontManager.addfont(
        "/usr/share/fonts/truetype/chinese/NotoSansSC-Regular.ttf")
    fm.fontManager.addfont(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Noto Sans SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    _HAS_MPL = True
except Exception:
    _HAS_MPL = False

from analysis.geometry import CircleFit, Morphometry
from data.transforms import CLASS_NAMES, CLASS_COLORS, NUM_CLASSES

logger = logging.getLogger(__name__)

PathLike = Union[str, Path]


def _to_uint8(img: np.ndarray) -> np.ndarray:
    """Normalize a float/uint image to uint8 0..255."""
    if img.dtype == np.uint8:
        return img
    arr = img.astype(np.float32)
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-6:
        return np.zeros(arr.shape, dtype=np.uint8)
    out = (arr - lo) / (hi - lo) * 255.0
    return np.clip(out, 0, 255).astype(np.uint8)


def colorize_mask(mask: np.ndarray,
                  alpha: float = 0.5) -> np.ndarray:
    """Convert a (H,W) integer class map to an RGBA overlay array (H,W,3)."""
    h, w = mask.shape[:2]
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for cls_idx in range(NUM_CLASSES):
        if cls_idx == 0:
            continue
        col = CLASS_COLORS[cls_idx]
        out[mask == cls_idx] = col
    return out


def overlay_segmentation(image: np.ndarray,
                         mask: np.ndarray,
                         alpha: float = 0.45) -> np.ndarray:
    """Blend a class mask over the base image.

    Args:
        image: (H,W) or (H,W,3) base image.
        mask: (H,W) integer class map.
        alpha: Mask blending alpha.

    Returns:
        (H,W,3) uint8 BGR-free RGB image.
    """
    base = _to_uint8(image)
    if base.ndim == 2:
        base = np.stack([base] * 3, axis=-1)
    colored = colorize_mask(mask)
    blended = cv2.addWeighted(base, 1.0, colored, alpha, 0.0)
    return blended


def draw_circle_fit(overlay: np.ndarray,
                    fit: CircleFit,
                    color: Tuple[int, int, int] = (0, 255, 0),
                    thickness: int = 2,
                    centroid_radius: int = 6,
                    fill_alpha: float = 0.0) -> np.ndarray:
    """Draw the best-fit circle + centroid onto *overlay* (in place copy)."""
    out = overlay.copy()
    cx, cy = int(round(fit.center[0])), int(round(fit.center[1]))
    r = int(round(fit.radius))
    if fill_alpha > 0:
        layer = out.copy()
        cv2.circle(layer, (cx, cy), r, color, -1)
        out = cv2.addWeighted(out, 1.0, layer, fill_alpha, 0.0)
    cv2.circle(out, (cx, cy), r, color, thickness)
    cv2.drawMarker(out, (cx, cy), color,
                   markerType=cv2.MARKER_CROSS,
                   markerSize=centroid_radius * 2,
                   thickness=2)
    return out


def draw_scale_bar(image: np.ndarray,
                   mm_per_pixel: float,
                   target_length_mm: float = 20.0,
                   position: str = "bottom_right",
                   color: Tuple[int, int, int] = (255, 255, 255),
                   thickness: int = 4,
                   margin: int = 24,
                   text: Optional[str] = None) -> np.ndarray:
    """Draw a horizontal scale bar of *target_length_mm* on the image."""
    out = image.copy()
    h, w = out.shape[:2]
    length_px = max(10, int(round(target_length_mm / mm_per_pixel)))
    if position == "bottom_right":
        x1 = w - margin - length_px
        y1 = h - margin
        x2 = w - margin
        y2 = h - margin
    elif position == "bottom_left":
        x1 = margin
        y1 = h - margin
        x2 = margin + length_px
        y2 = h - margin
    elif position == "top_right":
        x1 = w - margin - length_px
        y1 = margin
        x2 = w - margin
        y2 = margin
    else:
        x1 = margin
        y1 = margin
        x2 = margin + length_px
        y2 = margin
    # Background bar for contrast.
    cv2.line(out, (x1, y1 - 2), (x2, y2 + 2), (0, 0, 0), thickness + 6)
    cv2.line(out, (x1, y1), (x2, y2), color, thickness)
    # End ticks.
    cv2.line(out, (x1, y1 - 8), (x1, y1 + 8), color, 2)
    cv2.line(out, (x2, y2 - 8), (x2, y2 + 8), color, 2)
    label = text or f"{target_length_mm:.0f} mm"
    cv2.putText(out, label, (x1, y2 - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(out, label, (x1, y2 - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    return out


def draw_metric_panel(image: np.ndarray,
                      morph: Morphometry,
                      side: str = "",
                      position: Tuple[int, int] = (12, 12),
                      bg: Tuple[int, int, int] = (0, 0, 0),
                      fg: Tuple[int, int, int] = (255, 255, 255)) -> np.ndarray:
    """Draw a small text panel with R_mm, D_mm, Sphericity."""
    out = image.copy()
    lines = [
        f"Side: {side}" if side else "Morphometry",
        f"Radius R = {morph.radius_mm:.2f} mm",
        f"Diameter D = {morph.diameter_mm:.2f} mm",
        f"Area = {morph.area_mm2:.1f} mm^2",
        f"Sphericity = {morph.circularity:.3f}",
        f"mm/px = {morph.mm_per_pixel:.4f} ({morph.calibration_source})",
    ]
    if morph.circularity_warning:
        lines.append("WARNING: low sphericity (possible Cam/FAI)")
    x0, y0 = position
    pad = 8
    line_h = 22
    panel_w = 320
    panel_h = pad * 2 + line_h * len(lines)
    overlay = out.copy()
    cv2.rectangle(overlay, (x0, y0),
                  (x0 + panel_w, y0 + panel_h), bg, -1)
    out = cv2.addWeighted(overlay, 0.6, out, 0.4, 0.0)
    for i, ln in enumerate(lines):
        col = (60, 60, 255) if (i == len(lines) - 1
                                and morph.circularity_warning) else fg
        cv2.putText(out, ln, (x0 + pad, y0 + pad + (i + 1) * line_h - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    return out


def make_side_by_side(original: np.ndarray,
                       masked: np.ndarray,
                       title_l: str = "Original",
                       title_r: str = "Segmentation + fit") -> Optional[np.ndarray]:
    """Compose two RGB images side by side with titles (RGB uint8)."""
    if not _HAS_MPL:
        return None
    h = max(original.shape[0], masked.shape[0])
    w = max(original.shape[1], masked.shape[1])
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(_to_uint8(original), cmap="gray")
    axes[0].set_title(title_l)
    axes[0].axis("off")
    axes[1].imshow(_to_uint8(masked))
    axes[1].set_title(title_r)
    axes[1].axis("off")
    fig.tight_layout()
    fig.canvas.draw()
    rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3]
    plt.close(fig)
    return rgb


def save_image(arr: np.ndarray, path: PathLike) -> None:
    """Save an RGB image array as PNG (converts RGB->BGR for cv2)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if arr.ndim == 3 and arr.shape[2] == 3:
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(p), bgr)
    else:
        cv2.imwrite(str(p), arr)


def render_final_figure(original: np.ndarray,
                        mask: np.ndarray,
                        fit: Optional[CircleFit],
                        morph: Optional[Morphometry],
                        side: str = "",
                        mm_per_pixel: float = 0.143,
                        scale_bar_mm: float = 20.0,
                        circle_color: Tuple[int, int, int] = (0, 255, 0),
                        ) -> np.ndarray:
    """Compose the final annotated RGB overlay figure.

    Args:
        original: Base radiograph (H,W) or (H,W,3).
        mask: Multiclass integer mask (H,W).
        fit: Best-fit circle for the femoral head (may be None).
        morph: Full morphometry (for the text panel).
        side: "Left" / "Right" label.
        mm_per_pixel: For the scale bar.
        scale_bar_mm: Length of the scale bar in mm.

    Returns:
        RGB uint8 image.
    """
    overlay = overlay_segmentation(original, mask, alpha=0.45)
    if fit is not None:
        overlay = draw_circle_fit(overlay, fit, color=circle_color)
    overlay = draw_scale_bar(overlay, mm_per_pixel, scale_bar_mm)
    if morph is not None:
        overlay = draw_metric_panel(overlay, morph, side=side)
    return overlay
