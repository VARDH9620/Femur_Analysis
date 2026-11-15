import json
import os
import cv2
import numpy as np

split_dir = r"D:\bone\proximal_femur_analysis_master\data\raw\train"
coco_file = os.path.join(split_dir, "_annotations.coco.json")

with open(coco_file, "r") as f:
    coco = json.load(f)

print(f"Total images: {len(coco['images'])}")
print(f"Total annotations: {len(coco['annotations'])}")
print("Categories:", coco["categories"])

# Build map from image_id to annotations
img_to_anns = {}
for ann in coco["annotations"]:
    img_to_anns.setdefault(ann["image_id"], []).append(ann)

# Inspect first 3 images
for img_info in coco["images"][:3]:
    img_id = img_info["id"]
    file_name = img_info["file_name"]
    width = img_info["width"]
    height = img_info["height"]
    anns = img_to_anns.get(img_id, [])
    print(f"\nImage: {file_name}, ID: {img_id}, Size: {width}x{height}, Num annotations: {len(anns)}")
    
    # Check actual file on disk
    img_path = os.path.join(split_dir, file_name)
    print(f"File exists on disk: {os.path.exists(img_path)}")
    
    for ann in anns[:2]:
        cat_id = ann["category_id"]
        seg = ann.get("segmentation", [])
        print(f"  Ann ID: {ann['id']}, Cat ID: {cat_id}, Seg segments: {len(seg)}, Seg[0] len: {len(seg[0]) if seg else 0}")
