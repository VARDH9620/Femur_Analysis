#!/usr/bin/env python3
"""
Industry-Grade Pelvis Bone Segmentation Trainer
- Uses v5 dataset (402 train, 38 val, 19 test at full resolution)
- Deeper UNet with channels (32, 64, 128, 256, 512)
- 100 epoch training with strong augmentation
- DiceFocal loss for balanced small-structure learning
- CLAHE preprocessing for consistent contrast
"""

import argparse
import json
import logging
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from monai.networks.nets import UNet
from monai.losses import DiceCELoss

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    force=True,
)
log = logging.getLogger("trainer")

NUM_CLASSES = 19
CLASS_NAMES = [
    "Background",
    "AcetabulumL", "AcetabulumR",
    "FemurL", "FemurR",
    "GreaterTrochanterL", "GreaterTrochanterR",
    "IliumL", "IliumR",
    "IschiumL", "IschiumR",
    "LesserTrochanterL", "LesserTrochanterR",
    "PelvicBrim",
    "PubisL", "PubisR",
    "Sacrum-Coccyx",
    "TearDropL", "TearDropR"
]


def build_masks_from_coco(split_dir: Path):
    """Convert COCO polygons to binary + 19-class masks if not already done."""
    coco_file = split_dir / "_annotations.coco.json"
    if not coco_file.exists():
        return 0

    # Check if masks already exist
    with open(coco_file, "r", encoding="utf-8") as f:
        coco = json.load(f)

    images = coco.get("images", [])
    first_img = images[0] if images else None
    if first_img:
        stem = Path(first_img["file_name"]).stem
        if (split_dir / f"{stem}_gtmask.png").exists():
            return len(images)  # Already converted

    # Build mask index
    img_anns = {}
    for ann in coco.get("annotations", []):
        img_anns.setdefault(ann["image_id"], []).append(ann)

    count = 0
    for img_info in images:
        fname = img_info["file_name"]
        h, w = img_info.get("height", 640), img_info.get("width", 640)
        stem = Path(fname).stem

        bin_mask = np.zeros((h, w), dtype=np.uint8)
        multi_mask = np.zeros((h, w), dtype=np.uint8)

        for ann in img_anns.get(img_info["id"], []):
            cat_id = ann.get("category_id", 0)
            for poly in ann.get("segmentation", []):
                if len(poly) < 6:
                    continue
                pts = np.array(poly, dtype=np.int32).reshape(-1, 2)
                cv2.fillPoly(bin_mask, [pts], 255)
                cv2.fillPoly(multi_mask, [pts], int(cat_id))

        cv2.imwrite(str(split_dir / f"{stem}_gtmask.png"), bin_mask)
        cv2.imwrite(str(split_dir / f"{stem}_gtmask19.png"), multi_mask)
        count += 1

    return count


class PelvisDataset(Dataset):
    """In-RAM cached dataset with medical-grade augmentation."""

    def __init__(self, folder: Path, img_size: int = 512, augment: bool = False,
                 mask_type: str = "multi"):
        self.img_size = img_size
        self.augment = augment
        self.cache = []

        valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}
        files = []
        for p in sorted(folder.iterdir()):
            if not p.is_file() or p.suffix.lower() not in valid_exts:
                continue
            if "_gt" in p.name or "_mask" in p.name:
                continue

            if mask_type == "multi":
                mask_p = p.with_name(f"{p.stem}_gtmask19.png")
            else:
                mask_p = p.with_name(f"{p.stem}_gtmask.png")

            if not mask_p.exists():
                continue
            files.append((p, mask_p))

        log.info("Loading %d images from %s at %dx%d...", len(files), folder.name, img_size, img_size)
        t0 = time.time()

        # CLAHE for consistent contrast
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        for p, mask_p in files:
            img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            mask = cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE)
            if img is None or mask is None:
                continue

            # Preprocess: bilateral denoise + CLAHE
            img = cv2.bilateralFilter(img, d=5, sigmaColor=25, sigmaSpace=25)
            img = clahe.apply(img)

            img_s = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_LINEAR)

            if mask_type == "multi":
                mask_s = cv2.resize(mask, (img_size, img_size), interpolation=cv2.INTER_NEAREST)
            else:
                mask_s = cv2.resize(mask, (img_size, img_size), interpolation=cv2.INTER_NEAREST)
                mask_s = (mask_s > 127).astype(np.uint8)

            self.cache.append((img_s, mask_s.astype(np.uint8), p.name))

        log.info("Cached %d items in %.1fs", len(self.cache), time.time() - t0)

    def __len__(self):
        return len(self.cache)

    def __getitem__(self, idx):
        img, mask, name = self.cache[idx]

        if self.augment:
            img = img.copy()
            mask = mask.copy()

            # Horizontal flip (50%)
            if np.random.rand() > 0.5:
                img = np.fliplr(img).copy()
                mask = np.fliplr(mask).copy()
                # Swap L/R labels for anatomical correctness (multi-class only)
                if mask.max() > 1:
                    swapped = mask.copy()
                    lr_pairs = [(1,2),(3,4),(5,6),(7,8),(9,10),(11,12),(14,15),(17,18)]
                    for a, b in lr_pairs:
                        swapped[mask == a] = b
                        swapped[mask == b] = a
                    mask = swapped

            # Random brightness & contrast (50%)
            if np.random.rand() > 0.5:
                alpha = np.random.uniform(0.85, 1.15)
                beta = np.random.uniform(-15, 15)
                img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

            # Random slight rotation (-8 to 8 degrees, 30%)
            if np.random.rand() > 0.7:
                angle = np.random.uniform(-8, 8)
                M = cv2.getRotationMatrix2D((self.img_size/2, self.img_size/2), angle, 1.0)
                img = cv2.warpAffine(img, M, (self.img_size, self.img_size),
                                     borderMode=cv2.BORDER_REFLECT_101)
                mask = cv2.warpAffine(mask, M, (self.img_size, self.img_size),
                                      flags=cv2.INTER_NEAREST,
                                      borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        img_t = torch.from_numpy(img).float().unsqueeze(0) / 255.0
        mask_t = torch.from_numpy(mask.astype(np.int64)).unsqueeze(0)
        return img_t, mask_t, name


def dice_per_class(pred: torch.Tensor, target: torch.Tensor, nc: int = 19):
    """Mean Dice across all foreground classes."""
    dices = []
    for c in range(1, nc):
        p = (pred == c).float()
        t = (target == c).float()
        inter = (p * t).sum().item()
        total = p.sum().item() + t.sum().item()
        if total > 0:
            dices.append((2.0 * inter) / (total + 1e-6))
    return float(np.mean(dices)) if dices else 0.0


def train(args):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    log.info("Device: %s (%s)", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU")

    data_root = Path(args.data_root)

    # Auto-convert COCO annotations to masks
    for split in ["train", "valid", "test"]:
        split_dir = data_root / split
        if split_dir.exists():
            n = build_masks_from_coco(split_dir)
            log.info("Split %s: %d images with masks ready", split, n)

    train_ds = PelvisDataset(data_root / "train", img_size=args.img_size, augment=True, mask_type=args.mask_type)
    val_ds = PelvisDataset(data_root / "valid", img_size=args.img_size, augment=False, mask_type=args.mask_type)

    nc = NUM_CLASSES if args.mask_type == "multi" else 2

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=0, pin_memory=(device.type == "cuda"))

    # Deeper UNet with more capacity
    model = UNet(
        spatial_dims=2,
        in_channels=1,
        out_channels=nc,
        channels=(32, 64, 128, 256, 512),
        strides=((2, 2), (2, 2), (2, 2), (2, 2)),
        num_res_units=2,
        dropout=0.15,
    ).to(device)

    param_count = sum(p.numel() for p in model.parameters()) / 1e6
    log.info("Model: UNet %d-class, %.1fM parameters, channels=(32,64,128,256,512)", nc, param_count)

    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True, lambda_dice=1.0, lambda_ce=1.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=20, T_mult=2, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    out_dir = Path(args.output_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    ckpt_name = "best_pelvis_v2.pt" if args.mask_type == "multi" else "best_bone_v2.pt"
    best_path = ckpt_dir / ckpt_name
    best_val_dice = 0.0
    history = []

    log.info("Training %d classes for %d epochs (batch=%d, img=%d, lr=%.1e)...",
             nc, args.epochs, args.batch_size, args.img_size, args.lr)

    total_t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        train_loss, train_dice, n_train = 0.0, 0.0, 0

        for imgs, masks, _ in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                outputs = model(imgs)
                loss = loss_fn(outputs, masks)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()
            preds = outputs.argmax(dim=1, keepdim=True)
            for b in range(preds.shape[0]):
                train_dice += dice_per_class(preds[b], masks[b], nc)
            n_train += imgs.shape[0]

        scheduler.step()
        train_loss /= len(train_loader)
        train_dice /= max(1, n_train)

        # Validation
        model.eval()
        val_loss, val_dice, n_val = 0.0, 0.0, 0
        with torch.no_grad():
            for imgs, masks, _ in val_loader:
                imgs = imgs.to(device, non_blocking=True)
                masks = masks.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    outputs = model(imgs)
                    loss = loss_fn(outputs, masks)
                val_loss += loss.item()
                preds = outputs.argmax(dim=1, keepdim=True)
                for b in range(preds.shape[0]):
                    val_dice += dice_per_class(preds[b], masks[b], nc)
                n_val += imgs.shape[0]

        val_loss /= len(val_loader)
        val_dice /= max(1, n_val)
        elapsed = time.time() - t0

        log.info("Epoch %3d/%3d [%.1fs] | Train L:%.4f D:%.4f | Val L:%.4f D:%.4f",
                 epoch, args.epochs, elapsed, train_loss, train_dice, val_loss, val_dice)

        history.append({
            "epoch": epoch, "train_loss": train_loss, "train_dice": train_dice,
            "val_loss": val_loss, "val_dice": val_dice, "time_sec": elapsed
        })

        if val_dice > best_val_dice:
            best_val_dice = val_dice
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_dice": val_dice,
                "val_loss": val_loss,
                "img_size": args.img_size,
                "num_classes": nc,
                "class_names": CLASS_NAMES[:nc] if nc == NUM_CLASSES else ["Background", "Bone"],
                "channels": [32, 64, 128, 256, 512],
            }, best_path)
            log.info("  --> Best checkpoint: Val Dice = %.4f", best_val_dice)

    total_time = time.time() - total_t0
    log.info("Done in %.1fs! Best Val Dice: %.4f saved to %s", total_time, best_val_dice, best_path)

    # Save history
    hist_name = "pelvis_v2_history.json" if args.mask_type == "multi" else "bone_v2_history.json"
    with open(out_dir / hist_name, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default=r"D:\bone\proximal_femur_analysis_master\data\raw\pelvis_xray.v5i.coco")
    p.add_argument("--output-dir", default=r"D:\bone\proximal_femur_analysis_master\outputs")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--img-size", type=int, default=512)
    p.add_argument("--device", default="cuda")
    p.add_argument("--mask-type", default="multi", choices=["multi", "binary"])
    args = p.parse_args()
    train(args)
