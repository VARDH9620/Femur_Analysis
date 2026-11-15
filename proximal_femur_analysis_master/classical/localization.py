"""
Module 2 - Side-specific proximal-femur localisation.

Two interchangeable backends:

1. YOLOBackend      - Ultralytics YOLO detector trained on annotated
                      Left_Femur / Right_Femur boxes (patient-anatomical
                      convention). Used automatically when the trained
                      weights file models/best_detection.pt exists.
2. ClassicalBaseline - OpenCV heuristic localiser (Otsu threshold ->
                      morphology -> connected components). This is the
                      documented baseline used when trained weights are
                      NOT available (e.g. in the synthetic demo); it is
                      NOT a replacement for a trained detector.

Failure handling: a missing side is reported as NOT DETECTED and a
quality warning is raised. A second detection is never reassigned to a
missing side merely because two boxes are expected.
"""

import os

import cv2
import numpy as np

from classical import settings


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _assign_side(box, marker=None):
    """Assign patient-anatomical side for a bounding box.

    Follows the documented convention in config/settings.py:
    image-left region -> patient RIGHT, image-right region -> patient LEFT.
    An explicit 'L'/'R' side marker (when available from metadata) takes
    precedence over image position.
    """
    if marker is not None:
        return "Left" if str(marker).upper().startswith("L") else "Right"
    x = box[0]
    return settings.IMAGE_RIGHT_IS_PATIENT if x >= 0 else "Right"


# --------------------------------------------------------------------------
# YOLO backend (lazy import; only usable when ultralytics + weights exist)
# --------------------------------------------------------------------------
class YOLOBackend:
    """Localisation with a trained Ultralytics YOLO detector."""

    def __init__(self, weights_path=None, conf_threshold=None):
        self.weights_path = weights_path or settings.YOLO_WEIGHTS
        self.conf = conf_threshold or settings.YOLO_CONF_THRESHOLD
        self.model = None
        if os.path.exists(self.weights_path):
            from ultralytics import YOLO  # lazy import

            self.model = YOLO(self.weights_path)

    @property
    def available(self):
        return self.model is not None

    def detect(self, image, **kwargs):
        """Return {side: detection_dict} plus warnings list."""
        if not self.available:
            raise RuntimeError("YOLO weights not found: %s" % self.weights_path)
        result = self.model.predict(image, conf=self.conf, verbose=False)[0]
        detections = {"Left": None, "Right": None}
        warnings = []
        if result.boxes is None or len(result.boxes) == 0:
            warnings.append("YOLO returned no detections for either side.")
            return detections, warnings
        for xyxy, conf, cls in zip(result.boxes.xyxy.cpu().numpy(),
                                   result.boxes.conf.cpu().numpy(),
                                   result.boxes.cls.cpu().numpy().astype(int)):
            side = "Left" if settings.YOLO_CLASS_NAMES.get(cls) == "Left_Femur" \
                else "Right"
            det = {
                "bbox_xyxy": [float(v) for v in xyxy],
                "confidence": float(conf),
                "source": "yolo",
            }
            # Keep the highest-confidence box per side; extra duplicates raise
            # a warning instead of silently overwriting.
            if detections[side] is None:
                detections[side] = det
            else:
                warnings.append(
                    "Duplicate %s_Femur detection (conf %.2f) ignored."
                    % (side, conf))
                if conf > detections[side]["confidence"]:
                    detections[side] = det
        for side in ("Left", "Right"):
            if detections[side] is None:
                warnings.append("%s_Femur NOT DETECTED - no box assigned; "
                                "side will be skipped downstream." % side)
        return detections, warnings


# --------------------------------------------------------------------------
# Classical OpenCV baseline
# --------------------------------------------------------------------------
class ClassicalBaseline:
    """OpenCV heuristic localiser used when no trained detector exists.

    Strategy: smooth -> Otsu threshold -> close gaps -> keep the largest
    connected components that plausibly contain the proximal femora ->
    take the two most lateral large components as the proximal-femur
    candidates and assign sides by the documented display convention.
    """

    def __init__(self, conf_threshold=None):
        self.conf = conf_threshold or settings.DETECTION_MIN_CONFIDENCE

    def detect(self, image, **kwargs):
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        thr, _ = cv2.threshold(blurred, 0, 255,
                               cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        binary = cv2.morphologyEx((blurred > thr).astype(np.uint8),
                                  cv2.MORPH_CLOSE, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

        n, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
        h, w = gray.shape
        img_area = float(h * w)

        candidates = []
        for i in range(1, n):
            area = float(stats[i, cv2.CC_STAT_AREA])
            if area < settings.CLASSICAL_MIN_BONE_AREA_FRACTION * img_area:
                continue
            x, y, bw, bh = (int(stats[i, cv2.CC_STAT_LEFT]),
                            int(stats[i, cv2.CC_STAT_TOP]),
                            int(stats[i, cv2.CC_STAT_WIDTH]),
                            int(stats[i, cv2.CC_STAT_HEIGHT]))
            cx, cy = x + bw / 2.0, y + bh / 2.0
            # Anatomical constraints for PROXIMAL FEMORA on an upright AP
            # pelvis image (documented heuristic):
            #  - the component must reach the lower half of the image
            #    (pelvic wings/sacrum sit in the upper part);
            #  - its centroid must be in the lateral 42% of the image
            #    (sacrum / central pelvis is medial);
            #  - the component must be reasonably tall (femur with shaft).
            if bh < 0.18 * h:
                continue
            if not (0.28 * h <= cy <= 0.88 * h):
                continue
            if not (cx < 0.42 * w or cx > 0.58 * w):
                continue
            candidates.append({"label": i, "bbox_xyxy": [x, y, x + bw, y + bh],
                               "area": area, "cx": cx, "cy": cy})
        candidates.sort(key=lambda c: -c["area"])
        candidates = candidates[:settings.CLASSICAL_MAX_COMPONENTS]

        # Two most lateral components (one per image half) are the femora.
        left_half = [c for c in candidates if c["cx"] < w * 0.55]
        right_half = [c for c in candidates if c["cx"] >= w * 0.45]
        picked, warnings = {"Left": None, "Right": None}, []
        if left_half:
            c = max(left_half, key=lambda c: c["area"])
            picked["Right"] = {  # image-left = patient RIGHT (documented)
                "bbox_xyxy": c["bbox_xyxy"],
                "confidence": float(min(1.0, 0.6 + c["area"] / img_area)),
                "source": "classical_baseline",
            }
        if right_half:
            c = max(right_half, key=lambda c: c["area"])
            picked["Left"] = {
                "bbox_xyxy": c["bbox_xyxy"],
                "confidence": float(min(1.0, 0.6 + c["area"] / img_area)),
                "source": "classical_baseline",
            }
        if picked["Left"] is None:
            warnings.append("Left_Femur NOT DETECTED by classical baseline.")
        if picked["Right"] is None:
            warnings.append("Right_Femur NOT DETECTED by classical baseline.")
        return picked, warnings


# --------------------------------------------------------------------------
# Facade
# --------------------------------------------------------------------------
def get_backend(weights_path=None):
    """Return the best available localisation backend."""
    yolo = YOLOBackend(weights_path)
    if yolo.available:
        return yolo
    return ClassicalBaseline()


def crop_detection(image, bbox_xyxy, margin=0.05):
    """Crop a detection box with a small relative margin."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in bbox_xyxy]
    mx, my = int(round((x2 - x1) * margin)), int(round((y2 - y1) * margin))
    x1, y1 = max(0, x1 - mx), max(0, y1 - my)
    x2, y2 = min(w, x2 + mx), min(h, y2 + my)
    return image[y1:y2, x1:x2], (x1, y1, x2, y2)
