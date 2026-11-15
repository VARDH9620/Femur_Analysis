#!/usr/bin/env python3
"""
Convert COCO polygon annotations in pelvis_xray dataset to:
1. Binary Bone Mask (_gtmask.png, 0/255)
2. Multi-class Semantic Mask (_gtmask19.png, 0..18)
3. Color-Coded Ground Truth Overlay (_gtcolor.png)
"""

import json
import os
import sys
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm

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

def convert_split(dataset_dir: Path, split_name: str):
    split_dir = dataset_dir / split_name
    coco_file = split_dir / "_annotations.coco.json"
    if not coco_file.exists():
        print(f"Skipping {split_name}, {coco_file} not found.")
        return {}

    with open(coco_file, "r", encoding="utf-8") as f:
        coco = json.load(f)

    # Categories
    cat_map = {c["id"]: c["name"] for c in coco.get("categories", [])}
    
    # Save categories meta
    meta_path = dataset_dir / "categories.json"
    if not meta_path.exists():
        categories_info = {}
        for cid, name in cat_map.items():
            color = COLOR_PALETTE.get(cid, (200, 200, 200))
            categories_info[cid] = {
                "name": name,
                "color_bgr": [int(c) for c in color],
                "color_rgb": [int(color[2]), int(color[1]), int(color[0])]
            }
        with open(meta_path, "w", encoding="utf-8") as f_meta:
            json.dump(categories_info, f_meta, indent=2)

    images = {img["id"]: img for img in coco.get("images", [])}
    img_anns = {}
    for ann in coco.get("annotations", []):
        img_id = ann["image_id"]
        img_anns.setdefault(img_id, []).append(ann)

    print(f"Converting {split_name}: {len(images)} images, {len(coco.get('annotations', []))} annotations...")
    for img_id, img_info in tqdm(images.items(), desc=f"Split {split_name}"):
        file_name = img_info["file_name"]
        img_path = split_dir / file_name
        if not img_path.exists():
            continue

        h = img_info.get("height", 640)
        w = img_info.get("width", 640)

        # 1. Binary mask (all bones = 255)
        bin_mask = np.zeros((h, w), dtype=np.uint8)

        # 2. Multi-class mask (0 = bg, 1..18 = bone class id)
        multi_mask = np.zeros((h, w), dtype=np.uint8)

        # 3. Color visualization overlay
        color_vis = np.zeros((h, w, 3), dtype=np.uint8)

        anns = img_anns.get(img_id, [])
        for ann in anns:
            cat_id = ann.get("category_id", 0)
            color = COLOR_PALETTE.get(cat_id, (0, 255, 0))
            segs = ann.get("segmentation", [])

            for poly in segs:
                if len(poly) < 6:
                    continue
                pts = np.array(poly, dtype=np.int32).reshape(-1, 2)
                cv2.fillPoly(bin_mask, [pts], 255)
                cv2.fillPoly(multi_mask, [pts], int(cat_id))
                cv2.fillPoly(color_vis, [pts], color)

        # Save masks
        stem = Path(file_name).stem
        bin_path = split_dir / f"{stem}_gtmask.png"
        multi_path = split_dir / f"{stem}_gtmask19.png"
        color_path = split_dir / f"{stem}_gtcolor.png"

        cv2.imwrite(str(bin_path), bin_mask)
        cv2.imwrite(str(multi_path), multi_mask)
        cv2.imwrite(str(color_path), color_vis)

    return cat_map

def main():
    base_dir = Path(r"D:\bone\proximal_femur_analysis_master\data\raw\pelvis_xray.v1i.coco")
    if not base_dir.exists():
        print(f"Dataset path {base_dir} does not exist!")
        return

    print("=== Converting COCO Annotations to Segmentation Masks ===")
    for split in ["train", "valid", "test"]:
        convert_split(base_dir, split)
    print("\nConversion complete! All binary and 19-class masks generated successfully.")

if __name__ == "__main__":
    main()
