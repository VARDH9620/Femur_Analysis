"""Generate 4-class ground-truth masks from the phantom dataset.

The phantom dataset ships binary masks (0/255) marking the femur. To train
the multi-class UNet (0=bg, 1=femoral head, 2=femoral neck/shaft,
3=acetabulum) we synthesise class maps from the GT JSON:

  - Class 1 (femoral head): a disk of radius ``head_radius_eq_px`` centred on
    ``head_center`` (from the GT JSON). This is the articular sphere.
  - Class 2 (femoral neck/shaft): the original binary GT mask *minus* the
    femoral-head disk (i.e. the remaining proximal-femur pixels).
  - Class 3 (acetabulum): a crescent-shaped cap above and lateral to the
    femoral head, approximated by an annular sector.

Outputs ``<stem>_gtmask4.png`` next to each input.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _disk(shape, center, radius):
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    return ((xx - center[0]) ** 2 + (yy - center[1]) ** 2) <= radius ** 2


def _acetabulum_cap(shape, head_center, head_radius):
    """A crescent cap superior+lateral to the femoral head.

    Built as the difference of two disks: an outer disk of radius 1.55r
    centred slightly superior to the head, minus the head disk itself,
    restricted to the superior half plane.
    """
    cx, cy = head_center
    r = head_radius
    outer_c = (cx, cy - 0.15 * r)
    outer = _disk(shape, outer_c, 1.55 * r)
    head = _disk(shape, head_center, r)
    cap = outer & ~head
    # Keep only the superior portion (above the head centre).
    yy, _ = np.ogrid[:shape[0], :shape[1]]
    cap = cap & (yy < cy)
    return cap


def build_multiclass(binary_mask: np.ndarray, gt_json: dict) -> np.ndarray:
    """Build a 4-class mask from a binary femur mask + GT JSON."""
    h, w = binary_mask.shape
    out = np.zeros((h, w), dtype=np.uint8)
    # Class 2: proximal femur (neck+shaft) starts as the full binary mask.
    femur = binary_mask > 0
    sides = gt_json.get("sides", {})
    head_combined = np.zeros((h, w), dtype=bool)
    acetab_combined = np.zeros((h, w), dtype=bool)
    for side, info in sides.items():
        c = tuple(info["head_center"])
        r = float(info.get("head_radius_eq_px", info.get("rh_px", 0.0)))
        head = _disk((h, w), c, r) & femur  # only inside femur
        head_combined |= head
        acetab_combined |= _acetabulum_cap((h, w), c, r)
    out[femur & ~head_combined] = 2          # neck/shaft
    out[head_combined] = 1                   # head
    out[acetab_combined & (out == 0)] = 3    # acetabulum
    return out


def main(data_root: str) -> None:
    root = Path(data_root)
    pngs = sorted(root.glob("phantom_*.png"))
    print(f"Found {len(pngs)} phantom images")
    for png in pngs:
        stem = png.stem
        gt_json_p = root / f"{stem}_gt.json"
        gtmask_p = root / f"{stem}_gtmask.png"
        if not gt_json_p.exists() or not gtmask_p.exists():
            print(f"  skip {stem}: missing GT")
            continue
        binary = cv2.imread(str(gtmask_p), cv2.IMREAD_GRAYSCALE)
        gt = json.loads(gt_json_p.read_text())
        multi = build_multiclass(binary, gt)
        out_p = root / f"{stem}_gtmask4.png"
        cv2.imwrite(str(out_p), multi)
        counts = {int(v): int(c) for v, c in zip(*np.unique(multi, return_counts=True))}
        print(f"  {stem}: wrote {out_p.name}  classes={counts}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default=str(ROOT / "data" / "raw"))
    a = p.parse_args()
    main(a.data_root)
