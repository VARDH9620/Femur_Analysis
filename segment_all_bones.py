#!/usr/bin/env python3
"""Advanced Anatomical Bone Segmentation for Pelvic Radiographs.

Highlights ALL bones in the X-ray:
  - Both Femurs (femoral heads, necks, trochanters, and full shafts)
  - Entire Pelvis (iliac wings, crests, pubis, ischium, acetabulum)
  - Sacrum & Lower Spine
Produces clean, smooth, solid white masks (0/255) and vibrant green overlays
without salt-and-pepper noise or abdominal blobs.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
import cv2
import numpy as np

def segment_bones_radiograph(img: np.ndarray) -> np.ndarray:
    """Segment all bone structures in an AP pelvic radiograph.
    
    Returns binary mask (uint8: 255 for bone, 0 for background).
    """
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()

    h, w = gray.shape

    # 1. Normalize and enhance contrast
    # Remove extreme outlier pixels (e.g. metal markers or black borders)
    p2 = np.percentile(gray, 2)
    p98 = np.percentile(gray, 98)
    clipped = np.clip((gray - p2) / max(1.0, p98 - p2) * 255.0, 0, 255).astype(np.uint8)

    # 2. Body tissue mask (ignore black border and outside air)
    _, body_mask = cv2.threshold(clipped, 20, 255, cv2.THRESH_BINARY)
    # Fill small holes in body mask
    k_body = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    body_mask = cv2.morphologyEx(body_mask, cv2.MORPH_CLOSE, k_body)

    # 3. CLAHE for bone micro-structure enhancement
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(16, 16))
    enhanced = clahe.apply(clipped)

    # 4. Bilateral smoothing to remove high-frequency noise while preserving sharp bone cortices
    denoised = cv2.bilateralFilter(enhanced, d=7, sigmaColor=50, sigmaSpace=50)

    # 5. Dual-threshold Bone Identification:
    # Bone has higher radiopacity than soft tissue.
    # We use local adaptive thresholding + intensity percentile gating.
    thresh_local = cv2.adaptiveThreshold(
        denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 65, -8
    )

    # Bone intensity gate: bones generally reside above the 50th percentile of tissue
    tissue_pixels = denoised[body_mask > 0]
    if len(tissue_pixels) > 0:
        bone_p_thresh = np.percentile(tissue_pixels, 52)
    else:
        bone_p_thresh = 100
        
    dense_mask = (denoised >= bone_p_thresh).astype(np.uint8) * 255

    # Bone candidate is where it is both locally brighter than surroundings AND meets density threshold
    bone_raw = cv2.bitwise_and(thresh_local, dense_mask)
    bone_raw = cv2.bitwise_and(bone_raw, body_mask)

    # 6. Anatomical Morphological Consolidation:
    # Bones are solid structures, but trabecular bone has internal marrow porosity in 2D projection.
    # Use closing with elliptical structuring element to bridge bone interiors.
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    bone_solid = cv2.morphologyEx(bone_raw, cv2.MORPH_CLOSE, k_close)

    # 7. Connected Component Filtering:
    # Discard small isolated speckles / soft tissue noise
    min_area = int(h * w * 0.003)  # at least 0.3% of image
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(bone_solid)
    
    clean_bone = np.zeros((h, w), dtype=np.uint8)
    for i in range(1, n_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= min_area:
            clean_bone[labels == i] = 255

    # 8. Boundary Smoothing (Open-Close)
    k_smooth = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    clean_bone = cv2.morphologyEx(clean_bone, cv2.MORPH_CLOSE, k_smooth)
    clean_bone = cv2.morphologyEx(clean_bone, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

    # 9. Fill internal holes within major bone contours
    contours, _ = cv2.findContours(clean_bone, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled_bone = np.zeros((h, w), dtype=np.uint8)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area >= min_area:
            cv2.drawContours(filled_bone, [cnt], -1, 255, thickness=cv2.FILLED)

    return filled_bone

def create_triptych(img: np.ndarray, mask: np.ndarray, target_w: int = 640) -> np.ndarray:
    """Generate 3-panel presentation: Original | Solid White Mask | Green Overlay."""
    h, w = img.shape[:2]
    target_h = int(h * (target_w / w))

    orig_s = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_AREA)
    if orig_s.ndim == 2:
        orig_s = cv2.cvtColor(orig_s, cv2.COLOR_GRAY2BGR)

    mask_s = cv2.resize(mask, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
    mask_bgr = cv2.cvtColor(mask_s, cv2.COLOR_GRAY2BGR)

    # Vibrant green overlay
    overlay = orig_s.copy()
    overlay[mask_s > 0] = [0, 255, 0]
    blended = cv2.addWeighted(orig_s, 0.65, overlay, 0.35, 0)

    # 3 panels side by side
    return np.hstack([orig_s, mask_bgr, blended])

def test():
    test_files = [
        Path("D:/bone/proximal_femur_analysis_master/data/raw/train/111_jpg.rf.LJBVQzwH6vlthQ0NbDlu.jpg"),
        Path("D:/bone/proximal_femur_analysis_master/data/raw/valid/103_jpg.rf.Vk2Gr9fEs1myq5h0XVpq.jpg"),
    ]
    out_dir = Path("D:/bone/outputs_clean_triptych")
    out_dir.mkdir(parents=True, exist_ok=True)

    for p in test_files:
        if not p.exists():
            continue
        orig = cv2.imread(str(p))
        mask = segment_bones_radiograph(orig)
        triptych = create_triptych(orig, mask)
        out_name = f"{p.stem}_clean_triptych.jpg"
        cv2.imwrite(str(out_dir / out_name), triptych)
        print(f"Saved: {out_dir / out_name}")

if __name__ == "__main__":
    test()
