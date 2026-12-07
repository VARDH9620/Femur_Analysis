import tempfile
from pathlib import Path

import cv2
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DATA_PELVIS_V5, SAMPLE_IMAGES_DIR
from generate_bone_report import generate_pdf_report
from medical_engine import extract_proximal_femur_rois

# Load a test benchmark radiograph (or fallback to sample_images)
DATA_DIR = DATA_PELVIS_V5 / "test"
if not DATA_DIR.exists():
    DATA_DIR = SAMPLE_IMAGES_DIR

img_files = sorted(p for p in DATA_DIR.glob("*.jpg") if "_gt" not in p.name)
img_path = str(img_files[0])
print(f"Testing with radiograph: {img_path}")

raw_bgr = cv2.imread(img_path)
h, w = raw_bgr.shape[:2]

# Load ground truth mask or mock multi-mask
mask_path = img_path.replace(".jpg", "_gtmask.png")
if Path(mask_path).exists():
    raw_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
else:
    raw_mask = (raw_bgr[:, :, 0] > 80).astype(np.uint8) * 4

multi_mask = np.zeros((h, w), dtype=np.uint8)
# Left hemisphere -> Patient Right Femur (id 4)
multi_mask[:, :int(w*0.5)][raw_mask[:, :int(w*0.5)] > 0] = 4
# Right hemisphere -> Patient Left Femur (id 3)
multi_mask[:, int(w*0.5):][raw_mask[:, int(w*0.5):] > 0] = 3

color_map = cv2.applyColorMap((multi_mask * 40).astype(np.uint8), cv2.COLORMAP_JET)

# Extract ROIs and compute morphometry
rois = extract_proximal_femur_rois(raw_bgr, multi_mask)
print("Extracted ROIs:")
for s in ["Left", "Right"]:
    print(f"  {s}: present={rois[s].get('present')}, NSA={rois[s].get('nsa_deg')}")

class_stats = {
    "FemurR": {"pixel_count": int(np.count_nonzero(multi_mask == 4)), "area_cm2": 45.2, "pct": 12.4},
    "FemurL": {"pixel_count": int(np.count_nonzero(multi_mask == 3)), "area_cm2": 46.1, "pct": 12.6},
}

out_pdf = str(Path(tempfile.gettempdir()) / "test_highres_diagnostic_report.pdf")
res_pdf = generate_pdf_report(
    output_pdf_path=out_pdf,
    image_id="TEST_CASE_01",
    orig_bgr=raw_bgr,
    color_map_bgr=color_map,
    triptych_bgr=cv2.hconcat([raw_bgr, cv2.cvtColor(raw_mask*50, cv2.COLOR_GRAY2BGR), color_map]),
    class_stats=class_stats,
    total_bone_pct=25.0,
    femur_rois=rois
)
print("SUCCESS! Generated high-resolution PDF report at:", res_pdf)
