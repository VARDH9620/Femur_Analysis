"""
Module 3 - Femur segmentation.

Two interchangeable backends:

1. UNetBackend       - PyTorch U-Net (segmentation-models-pytorch) trained
                       on annotated femur masks. Used automatically when
                       models/best_segmentation.pth exists.
2. ClassicalBaseline - OpenCV adaptive segmentation of the femur crop.
                       Documented baseline used when trained weights are
                       not available (synthetic demo).

Morphological refinement (open -> close -> small-component removal ->
external contour) is applied to BOTH backends, mirroring the spec.
"""

import os

import cv2
import numpy as np

from classical import settings


# --------------------------------------------------------------------------
# Morphological refinement (OpenCV, spec Section 7.5)
# --------------------------------------------------------------------------
def refine_mask(probability_map, threshold=None, min_area=None):
    """Threshold a probability map and refine it with OpenCV morphology.

    Returns (binary_mask_uint8, external_contours).
    """
    threshold = settings.SEG_PROB_THRESHOLD if threshold is None else threshold
    min_area = settings.SEG_MIN_COMPONENT_AREA if min_area is None else min_area
    binary = (probability_map > threshold).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    refined = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    refined = cv2.morphologyEx(refined, cv2.MORPH_CLOSE, kernel)

    # Remove small isolated components. NOTE: components are removed one by
    # one by size only; the largest component is never forced to absorb
    # disconnected anatomical regions.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(refined)
    cleaned = np.zeros_like(refined)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            cleaned[labels == i] = 255
    refined = cleaned

    contours, _ = cv2.findContours(refined, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    return refined, contours


# --------------------------------------------------------------------------
# U-Net backend
# --------------------------------------------------------------------------
class UNetBackend:
    """U-Net inference (PyTorch + segmentation-models-pytorch)."""

    def __init__(self, weights_path=None):
        self.weights_path = weights_path or settings.UNET_WEIGHTS
        self.model = None
        self.device = "cpu"
        if os.path.exists(self.weights_path):
            import torch  # lazy import

            from classical.unet_model import build_unet
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model = build_unet()
            state = torch.load(self.weights_path, map_location=self.device)
            self.model.load_state_dict(state["model_state"])
            self.model.eval()

    @property
    def available(self):
        return self.model is not None

    def predict_mask(self, crop):
        """Predict a full-resolution binary mask for a femur crop."""
        import torch  # lazy import

        h, w = crop.shape[:2]
        resized = cv2.resize(crop, (settings.UNET_INPUT_SIZE,
                                    settings.UNET_INPUT_SIZE))
        norm = (resized.astype(np.float32) / 255.0 - 0.5) / 0.5
        tensor = torch.from_numpy(norm[None, None]).to(self.device)
        with torch.no_grad():
            logits = self.model(tensor)
        # Support both raw-tensor and dict outputs from the builder
        if isinstance(logits, dict) and "out" in logits:
            logits = logits["out"]
        prob = torch.softmax(logits, dim=1)[0, 1].cpu().numpy()
        mask, contours = refine_mask(prob)
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        return mask, float(prob.max())


# --------------------------------------------------------------------------
# Classical OpenCV baseline
# --------------------------------------------------------------------------
class ClassicalBaseline:
    """OpenCV segmentation of a femur crop (documented baseline).

    Strategy: CLAHE crop -> Otsu threshold inside the crop -> keep bone
    components touching the crop centre region -> morphological
    refinement -> largest-structure-based mask. Bone-on-radiograph is
    radiopaque (bright), so bone occupies the high-intensity class.
    """

    def predict_mask(self, crop):
        blurred = cv2.GaussianBlur(crop, (5, 5), 0)
        thr, _ = cv2.threshold(blurred, 0, 255,
                               cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        binary = (blurred > thr).astype(np.uint8) * 255

        h, w = binary.shape
        n, labels, stats, _ = cv2.connectedComponentsWithStats(binary)

        # The detection crop is centred on the proximal femur with its
        # shaft reaching the bottom of the box, so the FEMUR is the bone
        # component containing a bottom-centre seed. Pelvic fragments at
        # the top of the crop are different components and are dropped.
        keep = np.zeros_like(binary)
        seed_label = 0
        for sy in (0.92, 0.85, 0.75):
            sx, sy_pix = int(w * 0.5), int(h * sy)
            if labels[sy_pix, sx] > 0:
                seed_label = int(labels[sy_pix, sx])
                break
        if seed_label > 0 and \
                stats[seed_label, cv2.CC_STAT_AREA] > 0.08 * h * w:
            keep[labels == seed_label] = 255
        else:
            # Fallback: keep components overlapping the central region.
            for i in range(1, n):
                x, y, bw, bh, area = (stats[i, cv2.CC_STAT_LEFT],
                                      stats[i, cv2.CC_STAT_TOP],
                                      stats[i, cv2.CC_STAT_WIDTH],
                                      stats[i, cv2.CC_STAT_HEIGHT],
                                      stats[i, cv2.CC_STAT_AREA])
                if area < 40:
                    continue
                cx, cy = x + bw / 2.0, y + bh / 2.0
                inside = (w * 0.15 < cx < w * 0.85) and \
                    (h * 0.10 < cy < h * 0.95)
                if inside or area > 0.25 * h * w:
                    keep[labels == i] = 255
        binary = keep

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

        n, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
        refined = np.zeros_like(binary)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] >= settings.SEG_MIN_COMPONENT_AREA:
                refined[labels == i] = 255
        contours, _ = cv2.findContours(refined, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        conf = float(np.count_nonzero(refined) / max(1, refined.size))
        return refined, conf


# --------------------------------------------------------------------------
# Facade
# --------------------------------------------------------------------------
def get_backend():
    unet = UNetBackend()
    if unet.available:
        return unet
    return ClassicalBaseline()
