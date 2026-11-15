import json
import os

base_dir = r"D:\bone\proximal_femur_analysis_master\data\raw"

for split in ["train", "valid", "test"]:
    p = os.path.join(base_dir, split, "_annotations.coco.json")
    if not os.path.exists(p):
        print(f"Split {split} not found at {p}")
        continue
    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"=== Split: {split} ===")
    print(f"Images count: {len(data.get('images', []))}")
    print(f"Annotations count: {len(data.get('annotations', []))}")
    print(f"Categories: {data.get('categories', [])}")
    if data.get("annotations"):
        ann0 = data["annotations"][0]
        has_seg = "segmentation" in ann0 and bool(ann0["segmentation"])
        print(f"Sample annotation keys: {list(ann0.keys())}")
        print(f"Has segmentation polygon: {has_seg}")
        if has_seg:
            print(f"Seg type: {type(ann0['segmentation'])}, number of contours: {len(ann0['segmentation'])}")
            if len(ann0['segmentation']) > 0 and isinstance(ann0['segmentation'][0], list):
                print(f"First contour points count: {len(ann0['segmentation'][0])}")
        print(f"Category ID of sample: {ann0.get('category_id')}")
        print(f"Bbox of sample: {ann0.get('bbox')}")
    print()
