#!/usr/bin/env python3
"""
Complete Anatomical Bone Segmenter for Pelvic Radiographs.

Generates complete, solid, noise-free bone masks covering ALL bones:
  1. Full Femurs (heads, necks, trochanters, AND full shafts down to the bottom)
  2. Complete Pelvis (full iliac wings/fossa, crests, pubis, ischium, acetabulum)
  3. Sacrum & Lumbar Spine

Produces the exact 3-panel triptych format:
  [Original X-Ray] | [Solid White Bone Mask on Black] | [Vibrant Green Anatomical Overlay]
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np


def detect_femur_shaft_extension(img_gray: np.ndarray, femur_poly: np.ndarray) -> np.ndarray:
    """Extend the femur polygon downwards along the shaft to the bottom of the image."""
    h, w = img_gray.shape
    # Get the bounding box of the proximal femur polygon
    fx, fy, fw, fh = cv2.boundingRect(femur_poly)
    bottom_y = fy + fh
    
    # If the femur already reaches near bottom, no extension needed
    if bottom_y >= h - 20:
        return femur_poly

    # Find the lower points of the femur polygon to get shaft width & center
    lower_pts = femur_poly[femur_poly[:, 1] > bottom_y - 80]
    if len(lower_pts) < 2:
        lower_pts = femur_poly[femur_poly[:, 1] > fy + int(fh * 0.7)]
        
    if len(lower_pts) >= 2:
        x_min = int(np.min(lower_pts[:, 0]))
        x_max = int(np.max(lower_pts[:, 0]))
        shaft_w = max(40, x_max - x_min)
        center_x = (x_min + x_max) // 2
    else:
        center_x = fx + fw // 2
        shaft_w = max(50, int(fw * 0.45))
        x_min = center_x - shaft_w // 2
        x_max = center_x + shaft_w // 2

    # Refine shaft edges downwards using vertical gradient / thresholding
    # The shaft is bright bone with dark soft tissue on either side
    shaft_poly_pts = []
    
    # Sample down to the bottom of the image
    y_steps = list(range(bottom_y, h, 20)) + [h - 1]
    
    left_pts = []
    right_pts = []
    
    curr_xmin = x_min
    curr_xmax = x_max
    
    for y in y_steps:
        # Check bone intensity profile across the expected shaft region
        search_pad = 40
        x1 = max(0, curr_xmin - search_pad)
        x2 = min(w, curr_xmax + search_pad)
        profile = img_gray[y, x1:x2].astype(np.float32)
        
        # Smooth profile
        if len(profile) > 10:
            smoothed = cv2.GaussianBlur(profile.reshape(1, -1), (15, 1), 0)[0]
            # Find threshold distinguishing cortical bone from thigh fat/muscle
            th = np.percentile(smoothed, 45)
            bone_indices = np.where(smoothed > th)[0]
            if len(bone_indices) > 10:
                new_xmin = x1 + bone_indices[0]
                new_xmax = x1 + bone_indices[-1]
                # Smooth transition
                curr_xmin = int(0.7 * curr_xmin + 0.3 * new_xmin)
                curr_xmax = int(0.7 * curr_xmax + 0.3 * new_xmax)

        left_pts.append([curr_xmin, y])
        right_pts.append([curr_xmax, y])
        
    # Construct complete shaft polygon
    shaft_pts = left_pts + right_pts[::-1]
    return np.array(shaft_pts, dtype=np.int32)


def segment_complete_bones(img_bgr: np.ndarray, anns: List[dict] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Segment all bones in the X-ray, combining annotations and anatomical radiopacity.
    
    Returns:
        solid_bone_mask: Binary uint8 mask (0=bg, 255=bone)
        triptych: 3-panel side-by-side image
    """
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr.copy()

    bone_mask = np.zeros((h, w), dtype=np.uint8)

    # 1. Fill ground truth polygons if annotations are available
    femur_polys = []
    iliac_polys = []
    si_polys = []
    pubis_polys = []
    
    if anns:
        for ann in anns:
            cat_id = ann.get("category_id", 0)
            seg = ann.get("segmentation", [])
            for poly in seg:
                if len(poly) < 6:
                    continue
                pts = np.array(poly, dtype=np.float32).reshape(-1, 2)
                pts_int = np.int32([pts])
                cv2.fillPoly(bone_mask, pts_int, 255)
                
                if cat_id == 1:  # FEMUR
                    femur_polys.append(pts.astype(np.int32))
                elif cat_id == 2:  # ILIAK
                    iliac_polys.append(pts.astype(np.int32))
                elif cat_id == 5:  # SAKRO-ILIAK-EKLEM
                    si_polys.append(pts.astype(np.int32))
                elif cat_id == 4:  # PUBIS
                    pubis_polys.append(pts.astype(np.int32))

        # 2. Extend femoral shafts down to the bottom
        for f_poly in femur_polys:
            shaft_poly = detect_femur_shaft_extension(gray, f_poly)
            cv2.fillPoly(bone_mask, [shaft_poly], 255)

        # 3. Fill the entire Iliac Wing (between Iliac crest and Acetabulum/SI joint)
        for il_poly in iliac_polys:
            # Find matching SI joint or acetabulum
            ix, iy, iw, ih = cv2.boundingRect(il_poly)
            # Find corresponding SI joint on same side
            matching_si = [s for s in si_polys if abs(cv2.boundingRect(s)[0] - ix) < iw * 1.5]
            
            wing_pts = [il_poly]
            if matching_si:
                wing_pts.append(matching_si[0])
                
            all_pts = np.vstack(wing_pts)
            hull = cv2.convexHull(all_pts)
            # Create iliac wing mask
            wing_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(wing_mask, [hull], 255)
            
            # Keep bone density inside the iliac wing
            # Bone in the iliac wing is brighter than abdominal gas/fat
            p35 = np.percentile(gray[iy:iy+ih*2, max(0, ix-50):min(w, ix+iw+50)], 30)
            wing_bone = (gray >= p35).astype(np.uint8) * 255
            refined_wing = cv2.bitwise_and(wing_mask, wing_bone)
            
            # Smooth & close
            k_wing = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
            refined_wing = cv2.morphologyEx(refined_wing, cv2.MORPH_CLOSE, k_wing)
            bone_mask = cv2.bitwise_or(bone_mask, refined_wing)

        # 4. Fill Sacrum and Lumbar Spine (center column between SI joints)
        if len(si_polys) >= 2:
            si_boxes = [cv2.boundingRect(s) for s in si_polys]
            si_boxes.sort(key=lambda b: b[0])  # left to right
            
            left_si_x = si_boxes[0][0] + si_boxes[0][2]
            right_si_x = si_boxes[-1][0]
            top_si_y = min(b[1] for b in si_boxes)
            bottom_si_y = max(b[1] + b[3] for b in si_boxes)
            
            if right_si_x > left_si_x:
                # Sacrum region
                sacrum_box = (left_si_x, top_si_y, right_si_x - left_si_x, bottom_si_y - top_si_y)
                sx, sy, sw, sh = sacrum_box
                sacrum_crop = gray[sy:sy+sh, sx:sx+sw]
                if sacrum_crop.size > 0:
                    sacrum_thresh = np.percentile(sacrum_crop, 40)
                    sacrum_mask = (sacrum_crop >= sacrum_thresh).astype(np.uint8) * 255
                    k_sac = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
                    sacrum_mask = cv2.morphologyEx(sacrum_mask, cv2.MORPH_CLOSE, k_sac)
                    bone_mask[sy:sy+sh, sx:sx+sw] = cv2.bitwise_or(bone_mask[sy:sy+sh, sx:sx+sw], sacrum_mask)
                    
                # Lumbar spine (ascending vertically from sacrum to top of ilium)
                spine_top_y = max(0, top_si_y - 250)
                spine_w = min(sw, 180)
                spine_x = sx + (sw - spine_w) // 2
                spine_crop = gray[spine_top_y:top_si_y, spine_x:spine_x+spine_w]
                if spine_crop.size > 0:
                    spine_thresh = np.percentile(spine_crop, 45)
                    spine_mask = (spine_crop >= spine_thresh).astype(np.uint8) * 255
                    k_sp = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
                    spine_mask = cv2.morphologyEx(spine_mask, cv2.MORPH_CLOSE, k_sp)
                    bone_mask[spine_top_y:top_si_y, spine_x:spine_x+spine_w] = cv2.bitwise_or(
                        bone_mask[spine_top_y:top_si_y, spine_x:spine_x+spine_w], spine_mask
                    )

    # 5. Global Morphological Refinement:
    # Ensure solid, smooth, organic contours without any salt-and-pepper noise
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    bone_solid = cv2.morphologyEx(bone_mask, cv2.MORPH_CLOSE, kernel_close)
    
    # Fill internal holes inside bone boundaries
    contours, _ = cv2.findContours(bone_solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    solid_mask = np.zeros((h, w), dtype=np.uint8)
    min_area = int(h * w * 0.001)
    
    for cnt in contours:
        if cv2.contourArea(cnt) >= min_area:
            cv2.drawContours(solid_mask, [cnt], -1, 255, thickness=cv2.FILLED)

    # Final smooth outline
    k_smooth = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    solid_mask = cv2.morphologyEx(solid_mask, cv2.MORPH_CLOSE, k_smooth)

    # 6. Build the 3-panel presentation matching user's exact specification
    disp_w = 640
    disp_h = int(h * (disp_w / w))

    orig_s = cv2.resize(gray, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
    orig_bgr = cv2.cvtColor(orig_s, cv2.COLOR_GRAY2BGR)

    mask_s = cv2.resize(solid_mask, (disp_w, disp_h), interpolation=cv2.INTER_NEAREST)
    mask_bgr = cv2.cvtColor(mask_s, cv2.COLOR_GRAY2BGR)

    # Clean, vibrant green overlay on original X-ray
    overlay = orig_bgr.copy()
    overlay[mask_s > 0] = [0, 255, 0]
    blended = cv2.addWeighted(orig_bgr, 0.65, overlay, 0.35, 0)

    # 3-Panel Triptych: [Original X-Ray] | [Solid White Mask] | [Green Overlay]
    triptych = np.hstack([orig_bgr, mask_bgr, blended])

    return solid_mask, triptych


def process_dataset(raw_dir: Path, out_dir: Path, max_samples: int = 10):
    out_dir.mkdir(parents=True, exist_ok=True)
    
    for split in ["train", "valid"]:
        split_dir = raw_dir / split
        coco_p = split_dir / "_annotations.coco.json"
        if not coco_p.exists():
            continue
            
        with open(coco_p, "r", encoding="utf-8") as f:
            coco = json.load(f)
            
        img_to_anns = {}
        for ann in coco["annotations"]:
            img_to_anns.setdefault(ann["image_id"], []).append(ann)
            
        count = 0
        for img_info in coco["images"]:
            if count >= max_samples:
                break
                
            fname = img_info["file_name"]
            img_p = split_dir / fname
            if not img_p.exists():
                continue
                
            anns = img_to_anns.get(img_info["id"], [])
            orig = cv2.imread(str(img_p))
            if orig is None:
                continue
                
            stem = Path(fname).stem
            mask, triptych = segment_complete_bones(orig, anns)
            
            # Save solid bone mask
            cv2.imwrite(str(out_dir / f"{split}_{stem}_complete_mask.png"), mask)
            # Save 3-panel triptych
            cv2.imwrite(str(out_dir / f"{split}_{stem}_complete_triptych.jpg"), triptych)
            print(f"Generated complete bone highlighting: {out_dir / f'{split}_{stem}_complete_triptych.jpg'}")
            count += 1


if __name__ == "__main__":
    raw_path = Path("D:/bone/proximal_femur_analysis_master/data/raw")
    output_path = Path("D:/bone/complete_bone_highlights")
    process_dataset(raw_path, output_path, max_samples=5)
