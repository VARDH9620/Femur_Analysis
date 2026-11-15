import json
import os
from pathlib import Path
import cv2
import numpy as np

def convert_split(split_name, base_dir, out_dir=None):
    split_dir = Path(base_dir) / split_name
    coco_path = split_dir / "_annotations.coco.json"
    if not coco_path.exists():
        print(f"No coco json found at {coco_path}")
        return

    with open(coco_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    # Categories
    cat_map = {c["id"]: c["name"] for c in coco["categories"]}
    print(f"Categories: {cat_map}")

    # Map image_id to image info
    images = {img["id"]: img for img in coco["images"]}

    # Group annotations by image_id
    img_to_anns = {}
    for ann in coco["annotations"]:
        img_to_anns.setdefault(ann["image_id"], []).append(ann)

    print(f"Processing split {split_name}: {len(images)} images, {len(coco['annotations'])} annotations")

    # Let's verify and generate sample masks
    samples_saved = 0
    for img_id, img_info in images.items():
        fname = img_info["file_name"]
        w = img_info["width"]
        h = img_info["height"]
        stem = Path(fname).stem
        img_path = split_dir / fname
        if not img_path.exists():
            continue

        anns = img_to_anns.get(img_id, [])

        # Create binary mask (all bones = 255, background = 0)
        # and multi-class mask (0=bg, 1=femur, 2=iliak, 3=obturator, 4=pubis, etc.)
        binary_mask = np.zeros((h, w), dtype=np.uint8)
        multiclass_mask = np.zeros((h, w), dtype=np.uint8)

        for ann in anns:
            cat_id = ann["category_id"]
            seg = ann.get("segmentation", [])
            for poly in seg:
                if len(poly) < 6:
                    continue
                pts = np.array(poly, dtype=np.float32).reshape(-1, 2)
                pts_int = np.int32([pts])
                # Fill binary mask
                cv2.fillPoly(binary_mask, pts_int, 255)
                # Fill multiclass mask
                cv2.fillPoly(multiclass_mask, pts_int, cat_id)

        # Save masks next to the image
        mask_path = split_dir / f"{stem}_mask.png"
        gtmask_path = split_dir / f"{stem}_gtmask.png"
        multiclass_path = split_dir / f"{stem}_gtmask4.png"

        # Let's save a few samples to inspect
        if samples_saved < 3:
            preview_dir = Path("D:/bone/preview_masks")
            preview_dir.mkdir(parents=True, exist_ok=True)

            # Read original image
            orig = cv2.imread(str(img_path))
            
            # Resize for visual check
            thumb_w = 600
            thumb_h = int(h * (thumb_w / w))
            orig_thumb = cv2.resize(orig, (thumb_w, thumb_h))
            bin_thumb = cv2.resize(binary_mask, (thumb_w, thumb_h))
            
            # Create side-by-side comparison
            bin_3ch = cv2.cvtColor(bin_thumb, cv2.COLOR_GRAY2BGR)
            side_by_side = np.hstack([orig_thumb, bin_3ch])

            # Create green overlay
            overlay = orig_thumb.copy()
            overlay[bin_thumb > 0] = [0, 255, 0]
            blended = cv2.addWeighted(orig_thumb, 0.6, overlay, 0.4, 0)
            
            # Three-panel: Original | Binary Mask | Blended Overlay
            triptych = np.hstack([orig_thumb, bin_3ch, blended])

            cv2.imwrite(str(preview_dir / f"{split_name}_{stem}_triptych.jpg"), triptych)
            cv2.imwrite(str(preview_dir / f"{split_name}_{stem}_mask.png"), bin_thumb)
            print(f"Saved sample preview: {preview_dir / f'{split_name}_{stem}_triptych.jpg'}")
            samples_saved += 1

if __name__ == "__main__":
    convert_split("train", r"D:\bone\proximal_femur_analysis_master\data\raw")
