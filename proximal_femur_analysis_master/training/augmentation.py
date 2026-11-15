"""
Augmentation utilities.

RULE (from the specification): augmentation is applied to TRAINING data
only; validation and test images stay unchanged. Horizontal flipping MUST
be paired with left/right relabelling:
  - detection: class id 0 (Left_Femur) <-> 1 (Right_Femur) swap
  - masks/crops: the mask itself is mirrored; any side tag must be swapped
"""

import cv2
import numpy as np


def hflip_image(image):
    return cv2.flip(image, 1)


def hflip_boxes(boxes, image_width):
    """Mirror YOLO bounding boxes; caller must swap class ids 0<->1."""
    out = []
    for (x1, y1, x2, y2) in boxes:
        out.append((image_width - x2, y1, image_width - x1, y2))
    return out


def swap_class(class_id):
    """0 (Left_Femur) <-> 1 (Right_Femur)."""
    return 1 - int(class_id)


def augment_pair(image, mask, rng, p_flip=0.5, p_gamma=0.3, p_noise=0.3,
                 p_blur=0.2):
    """Train-time augmentation for an image/mask pair."""
    augmented_img, augmented_mask = image, mask
    if rng.random() < p_flip:
        augmented_img = hflip_image(augmented_img)
        augmented_mask = hflip_image(augmented_mask)
    if rng.random() < p_gamma:
        gamma = float(rng.uniform(0.8, 1.25))
        table = (np.power(np.arange(256) / 255.0, 1.0 / gamma) *
                 255).astype(np.uint8)
        augmented_img = cv2.LUT(augmented_img, table)
    if rng.random() < p_noise:
        sigma = float(rng.uniform(2, 8))
        augmented_img = np.clip(augmented_img.astype(np.float32) +
                                rng.normal(0, sigma,
                                           augmented_img.shape),
                                0, 255).astype(np.uint8)
    if rng.random() < p_blur:
        augmented_img = cv2.GaussianBlur(augmented_img, (3, 3), 0)
    return augmented_img, augmented_mask
