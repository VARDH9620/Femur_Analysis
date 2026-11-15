#!/usr/bin/env python3
"""Convert COCO annotations into binary and multiclass segmentation masks.

Produces:
  - <stem>_gtmask.png  : Binary mask (0=background, 255=bone)
  - <stem>_gtmask8.png : Multiclass mask (0=bg, 1=femur, 2=iliak, 3=obturator, 4=pubis, 5=sakro, 6=sourcil, 7=teardrop)
  - <stem>_mask.png    : Symlink/copy of binary mask for standard loaders
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm

def convert_split(split_dir: Path, generate_previews: bool = False, max_previews: int = 5):
    coco_path = split_dir / "_annotations.coco.json"
    if not coco_path.exists():
        print(f"Skipping {split_dir}: no _annotations.coco.json found.")
        return 0, 0

    with open(coco_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    images = {img["id"]: img for img in coco.get("images", [])}
    annotations = coco.get("annotations", [])
    categories = {c["id"]: c["name"] for c in coco.get("categories", [])}

    print(f"\nProcessing {split_dir.name}: {len(images)} images, {len(annotations)} annotations")
    print(f"Categories: {categories}")

    img_to_anns = {}
    for ann in annotations:
        img_to_anns.setdefault(ann["image_id"], []).append(ann)

    processed_count = 0
    preview_count = 0
    preview_dir = split_dir.parent.parent / "outputs" / "previews"
    if generate_previews:
        preview_dir.mkdir(parents=True, exist_ok=True)

    for img_id, img_info in tqdm(images.items(), desc=f"Converting {split_dir.name}"):
        fname = img_info["file_name"]
        w = img_info["width"]
        h = img_info["height"]
        stem = Path(fname).stem
        img_path = split_dir / fname

        if not img_path.exists():
            continue

        anns = img_to_anns.get(img_id, [])

        # Binary mask: 0 or 255
        bin_mask = np.zeros((h, w), dtype=np.uint8)
        # Multiclass mask: 0..7
        multi_mask = np.zeros((h, w), dtype=np.uint8)

        for ann in anns:
            cat_id = ann.get("category_id", 1)
            seg = ann.get("segmentation", [])
            for poly in seg:
                if len(poly) < 6:
                    continue
                pts = np.array(poly, dtype=np.float32).reshape(-1, 2)
                pts_int = np.int32([pts])
                cv2.fillPoly(bin_mask, pts_int, 255)
                cv2.fillPoly(multi_mask, pts_int, cat_id)

        # Save masks
        bin_path = split_dir / f"{stem}_gtmask.png"
        mask_path = split_dir / f"{stem}_mask.png"
        multi_path = split_dir / f"{stem}_gtmask8.png"

        cv2.imwrite(str(bin_path), bin_mask)
        cv2.imwrite(str(mask_path), bin_mask)
        cv2.imwrite(str(multi_path), multi_mask)

        # Generate sample visual previews if requested
        if generate_previews and preview_count < max_previews:
            orig = cv2.imread(str(img_path))
            if orig is not None:
                # Resize for side-by-side display
                disp_w = 640
                disp_h = int(h * (disp_w / w))
                orig_s = cv2.resize(orig, (disp_w, disp_h))
                bin_s = cv2.resize(bin_mask, (disp_w, disp_h))
                bin_color = cv2.cvtColor(bin_s, cv2.COLOR_GRAY2BGR)

                # Overlay green on original
                overlay = orig_s.copy()
                overlay[bin_s > 0] = [0, 255, 0]
                blended = cv2.addWeighted(orig_s, 0.65, overlay, 0.35, 0)

                # Combine: Original | Clean Bone Mask (White on Black) | Green Anatomical Overlay
                side_by_side = np.hstack([orig_s, bin_color, blended])
                out_name = f"{split_dir.name}_{stem}_side_by_side.png"
                cv2.imwrite(str(preview_dir / out_name), side_by_side)
                preview_count += 1

        processed_count += 1

    return processed_count, len(annotations)

def main():
    base_raw = Path(r"D:\bone\proximal_femur_analysis_master\data\raw")
    t0 = time.time()
    total_imgs = 0
    total_anns = 0

    for split in ["train", "valid", "test"]:
        s_dir = base_raw / split
        if s_dir.exists():
            n_imgs, n_anns = convert_split(s_dir, generate_previews=(split == "valid"))
            total_imgs += n_imgs
            total_anns += n_anns

    print(f"\nDone! Converted {total_imgs} images and {total_anns} annotations in {time.time() - t0:.1f}s")

if __name__ == "__main__":
    main()
