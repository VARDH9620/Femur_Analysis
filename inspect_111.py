import json
import cv2
import numpy as np
from pathlib import Path

# Load coco annotations for train
with open("D:/bone/proximal_femur_analysis_master/data/raw/train/_annotations.coco.json") as f:
    coco = json.load(f)

# Find image 111
img_info = None
for im in coco["images"]:
    if "111_jpg" in im["file_name"]:
        img_info = im
        break

print("Found img_info:", img_info["file_name"], "id:", img_info["id"], "size:", img_info["width"], img_info["height"])

# Find all annotations for this image
anns = [a for a in coco["annotations"] if a["image_id"] == img_info["id"]]
print(f"Found {len(anns)} annotations for image 111")
cat_map = {c["id"]: c["name"] for c in coco["categories"]}
for a in anns:
    print(f"  Category: {cat_map.get(a['category_id'])} (ID {a['category_id']}), bbox: {a['bbox']}")
