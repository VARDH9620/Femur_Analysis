#!/usr/bin/env python3
"""Full Bone Segmenter & Highlighter.

Highlights ALL bones in the pelvic/hip radiograph:
- Entire Proximal & Distal Femurs (head, neck, trochanter, and shafts)
- Full Pelvis (iliac wings/fossa, pubic bones, ischium, obturator)
- Sacrum & Lumbar Spine

Produces the exact 3-panel triptych:
  [Original X-Ray] | [Solid White Bone Mask on Black] | [Vibrant Green Anatomical Overlay]
"""
import os
import sys
from pathlib import Path
import cv2
import numpy as np

def extract_all_bones(image_path: Path):
    # 1. Read image
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not read {image_path}")
    
    h, w = img.shape
    
    # 2. Preprocess: CLAHE for bone contrast enhancement
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(16, 16))
    enhanced = clahe.apply(img)
    
    # 3. Bilateral filter to smooth soft tissue while preserving bone edges
    blurred = cv2.bilateralFilter(enhanced, d=9, sigmaColor=75, sigmaSpace=75)
    
    # 4. Multi-scale bone extraction:
    # Bone is characterized by high intensity relative to surrounding soft tissue
    # and strong gradient boundaries.
    
    # Method A: Adaptive Otsu thresholding in regions of bone likelihood
    # Global Otsu threshold on enhanced image
    _, global_otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Method B: Local adaptive thresholding to capture thin structures (iliac crest, SI joint, femoral neck)
    local_thresh = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 51, -5
    )
    
    # Method C: High intensity threshold (cortical bone is the densest structure)
    p70 = np.percentile(blurred, 65)
    dense_bone = (blurred > p70).astype(np.uint8) * 255
    
    # Combine signals: bone must be reasonably dense AND match thresholding
    bone_candidate = cv2.bitwise_and(dense_bone, local_thresh)
    bone_candidate = cv2.bitwise_or(bone_candidate, global_otsu)
    
    # Remove lateral air/background and bottom table edges
    # Find image bounding box where tissue is present
    _, tissue_mask = cv2.threshold(img, 15, 255, cv2.THRESH_BINARY)
    bone_candidate = cv2.bitwise_and(bone_candidate, tissue_mask)
    
    # 5. Morphological closing to make bones SOLID (fill trabecular marrow cavities)
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    solid_bones = cv2.morphologyEx(bone_candidate, cv2.MORPH_CLOSE, kernel_close, iterations=2)
    
    # 6. Connected Component Analysis to remove small salt-and-pepper noise
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(solid_bones)
    
    # Minimum area to be a bone structure: 0.1% of total image area
    min_bone_area = int(h * w * 0.001)
    
    cleaned_mask = np.zeros((h, w), dtype=np.uint8)
    for i in range(1, n_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        # Ignore border artifacts touching very edges (e.g. collimator margins)
        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        bw = stats[i, cv2.CC_STAT_WIDTH]
        bh = stats[i, cv2.CC_STAT_HEIGHT]
        
        # Keep significant bone components
        if area >= min_bone_area:
            # Check if it's not a rectangular border artifact
            extent = area / (bw * bh)
            if extent < 0.95 or min(bw, bh) > 30:
                cleaned_mask[labels == i] = 255
                
    # Smooth boundaries with closing/opening
    kernel_smooth = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    final_bone_mask = cv2.morphologyEx(cleaned_mask, cv2.MORPH_CLOSE, kernel_smooth)
    final_bone_mask = cv2.morphologyEx(final_bone_mask, cv2.MORPH_OPEN, kernel_smooth)

    # 7. Create 3-panel presentation matching user's reference:
    # [Original X-Ray] | [Solid White Bone Mask on Black] | [Vibrant Green Overlay]
    disp_w = 640
    disp_h = int(h * (disp_w / w))
    
    orig_disp = cv2.resize(img, (disp_w, disp_h))
    orig_bgr = cv2.cvtColor(orig_disp, cv2.COLOR_GRAY2BGR)
    
    mask_disp = cv2.resize(final_bone_mask, (disp_w, disp_h), interpolation=cv2.INTER_NEAREST)
    mask_bgr = cv2.cvtColor(mask_disp, cv2.COLOR_GRAY2BGR)
    
    overlay = orig_bgr.copy()
    overlay[mask_disp > 0] = [0, 255, 0]  # Green overlay
    blended = cv2.addWeighted(orig_bgr, 0.65, overlay, 0.35, 0)
    
    triptych = np.hstack([orig_bgr, mask_bgr, blended])
    return final_bone_mask, triptych

if __name__ == "__main__":
    test_img = Path("D:/bone/proximal_femur_analysis_master/data/raw/train/111_jpg.rf.LJBVQzwH6vlthQ0NbDlu.jpg")
    if not test_img.exists():
        # find any jpg
        test_img = list(Path("D:/bone/proximal_femur_analysis_master/data/raw/train").glob("*.jpg"))[0]
        
    mask, triptych = extract_all_bones(test_img)
    out_path = Path("D:/bone/test_all_bones_triptych.jpg")
    cv2.imwrite(str(out_path), triptych)
    print(f"Saved test output to {out_path}")
