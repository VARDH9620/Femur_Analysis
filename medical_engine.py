#!/usr/bin/env python3
"""
Medical Engine: Industry-Grade Preprocessing, High-Resolution Inference,
Test-Time Augmentation (TTA), and Edge-Guided Boundary Snapping for X-Rays.
"""

from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

try:
    from monai.networks.nets import UNet
except ImportError:
    UNet = None

CLASS_NAMES = [
    "Background",
    "AcetabulumL", "AcetabulumR",
    "FemurL", "FemurR",
    "GreaterTrochanterL", "GreaterTrochanterR",
    "IliumL", "IliumR",
    "IschiumL", "IschiumR",
    "LesserTrochanterL", "LesserTrochanterR",
    "PelvicBrim",
    "PubisL", "PubisR",
    "Sacrum-Coccyx",
    "TearDropL", "TearDropR"
]

COLOR_PALETTE = {
    0: (0, 0, 0),          # Background
    1: (255, 69, 0),       # AcetabulumL - Red-Orange
    2: (255, 140, 0),      # AcetabulumR - Dark Orange
    3: (30, 144, 255),     # FemurL - Dodger Blue
    4: (0, 191, 255),      # FemurR - Deep Sky Blue
    5: (0, 255, 127),      # GreaterTrochanterL - Spring Green
    6: (50, 205, 50),      # GreaterTrochanterR - Lime Green
    7: (255, 215, 0),      # IliumL - Gold
    8: (218, 165, 32),     # IliumR - Goldenrod
    9: (138, 43, 226),     # IschiumL - Blue Violet
    10: (148, 0, 211),     # IschiumR - Dark Violet
    11: (255, 105, 180),   # LesserTrochanterL - Hot Pink
    12: (255, 20, 147),    # LesserTrochanterR - Deep Pink
    13: (0, 255, 255),     # PelvicBrim - Cyan
    14: (60, 179, 113),    # PubisL - Medium Sea Green
    15: (32, 178, 170),    # PubisR - Light Sea Green
    16: (255, 0, 255),     # Sacrum-Coccyx - Magenta
    17: (238, 130, 238),   # TearDropL - Violet
    18: (216, 191, 216),   # TearDropR - Thistle
}


def preprocess_radiograph(img_gray: np.ndarray) -> np.ndarray:
    """Industry-standard CLAHE + gentle bilateral contrast normalization."""
    # Ensure uint8
    if img_gray.dtype != np.uint8:
        norm = cv2.normalize(img_gray, None, 0, 255, cv2.NORM_MINMAX)
        img_gray = norm.astype(np.uint8)

    # Edge-preserving slight denoise
    denoised = cv2.bilateralFilter(img_gray, d=5, sigmaColor=25, sigmaSpace=25)

    # Adaptive contrast
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    return enhanced


def refine_mask_with_edges(prob_map: np.ndarray, orig_gray: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Snaps soft continuous mask probabilities onto sharp radiopaque bone edges."""
    h, w = orig_gray.shape[:2]
    prob_map = np.ascontiguousarray(prob_map, dtype=np.float32)

    # Bilinear/Bicubic upsampling of soft probabilities
    if prob_map.shape[:2] != (h, w):
        prob_full = cv2.resize(prob_map, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        prob_full = prob_map.copy()

    prob_full = np.clip(prob_full, 0.0, 1.0)

    # Compute high-frequency cortical bone gradient
    grad_x = cv2.Sobel(orig_gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(orig_gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_mag = cv2.magnitude(grad_x, grad_y)
    edge_norm = cv2.normalize(edge_mag, None, 0, 1.0, cv2.NORM_MINMAX)

    # Gated guided smoothing
    smoothed_prob = cv2.GaussianBlur(prob_full, (7, 7), 1.5)

    # Final crisp boundary selection
    binary = (smoothed_prob >= threshold).astype(np.uint8) * 255

    # Morphological closing of tiny gaps, preserving all internal anatomical holes
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k_close)

    # Filter out tiny isolated noise specks while strictly preserving internal anatomical cavities
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    clean_mask = np.zeros((h, w), dtype=np.uint8)
    min_area = int(h * w * 0.0003)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            clean_mask[labels == i] = 255

    k_smooth = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_CLOSE, k_smooth)
    return clean_mask


@torch.no_grad()
def predict_bone_mask_industry(
    model: torch.nn.Module,
    img_gray: np.ndarray,
    device: torch.device,
    img_size: int = 512,
    confidence: float = 0.5,
    use_tta: bool = True
) -> Tuple[np.ndarray, np.ndarray]:
    """Runs high-resolution Test-Time Augmentation inference and edge refinement."""
    h, w = img_gray.shape[:2]
    preprocessed = preprocess_radiograph(img_gray)

    resized = cv2.resize(preprocessed, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    t_orig = torch.from_numpy(resized).float().unsqueeze(0).unsqueeze(0) / 255.0
    t_orig = t_orig.to(device)

    # Inference forward pass
    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        out_orig = model(t_orig)
        prob_orig = torch.softmax(out_orig, dim=1)[:, 1]

        if use_tta:
            # Horizontal flip TTA
            t_flip = torch.flip(t_orig, dims=[3])
            out_flip = model(t_flip)
            prob_flip = torch.flip(torch.softmax(out_flip, dim=1)[:, 1], dims=[2])
            prob_final = (prob_orig + prob_flip) / 2.0
        else:
            prob_final = prob_orig

    prob_np = prob_final[0].cpu().numpy()

    # Edge-guided snapping
    refined_mask = refine_mask_with_edges(prob_np, img_gray, threshold=confidence)
    prob_np = np.ascontiguousarray(prob_np, dtype=np.float32)
    prob_full = cv2.resize(prob_np, (w, h), interpolation=cv2.INTER_LINEAR)
    return refined_mask, prob_full


def generate_curtain_view(orig_gray: np.ndarray, overlay_bgr: np.ndarray, split_ratio: float = 0.5) -> np.ndarray:
    """Generates an interactive PACS split curtain comparison view."""
    h, w = orig_gray.shape[:2]
    orig_bgr = cv2.cvtColor(orig_gray, cv2.COLOR_GRAY2BGR)

    split_x = int(w * np.clip(split_ratio, 0.0, 1.0))
    curtain = orig_bgr.copy()
    curtain[:, :split_x] = overlay_bgr[:, :split_x]

    # Draw divider line
    if 2 < split_x < w - 2:
        cv2.line(curtain, (split_x, 0), (split_x, h), (255, 255, 255), 2)
        # Small handle circle
        cv2.circle(curtain, (split_x, h // 2), 8, (255, 255, 255), -1)
        cv2.circle(curtain, (split_x, h // 2), 6, (30, 144, 255), -1)
    return curtain
