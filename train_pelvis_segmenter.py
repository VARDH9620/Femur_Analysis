#!/usr/bin/env python3
"""
High-Performance Multi-Class Bone Recognition & Segmentation Trainer
Dataset: Pelvis X-Ray COCO (18 anatomical bone structures + background = 19 classes)
Hardware: Optimized for NVIDIA GeForce RTX 3060 Laptop GPU (AMP FP16, In-RAM Caching)
"""

import argparse
import json
import logging
import os
import sys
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
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    force=True,
)
logger = logging.getLogger("pelvis_trainer")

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


class CachedPelvisDataset(Dataset):
    def __init__(self, folder: Path, img_size: int = 512, augment: bool = False):
        self.folder = Path(folder)
        self.img_size = img_size
        self.augment = augment
        self.cache = []

        valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}
        files = []
        for p in sorted(self.folder.iterdir()):
            if not p.is_file() or p.suffix.lower() not in valid_exts:
                continue
            if "_gtmask" in p.name or "_mask" in p.name or "_gtcolor" in p.name:
                continue
            # Look for 19-class multi mask first, fallback to binary mask
            mask_p = p.with_name(f"{p.stem}_gtmask19.png")
            if not mask_p.exists():
                mask_p = p.with_name(f"{p.stem}_gtmask.png")
            if mask_p.exists():
                files.append((p, mask_p))

        logger.info("Pre-caching %d images from %s into RAM at %dx%d...",
                    len(files), self.folder.name, img_size, img_size)
        t0 = time.time()
        for p, mask_p in files:
            img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            mask = cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE)
            if img is None or mask is None:
                continue
            img_s = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
            mask_s = cv2.resize(mask, (img_size, img_size), interpolation=cv2.INTER_NEAREST)
            self.cache.append((img_s, mask_s.astype(np.uint8), p.name))

        logger.info("Pre-cached %d items in %.1fs (Memory: ~%.1f MB)",
                    len(self.cache), time.time() - t0, len(self.cache) * img_size * img_size * 2 / 1e6)

    def __len__(self) -> int:
        return len(self.cache)

    def __getitem__(self, idx: int):
        img, mask, name = self.cache[idx]

        if self.augment:
            img = img.copy()
            mask = mask.copy()
            # Random brightness & contrast
            if np.random.rand() > 0.5:
                alpha = np.random.uniform(0.9, 1.1)
                beta = np.random.uniform(-10, 10)
                img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        # Normalize image to [0, 1]
        img_t = torch.from_numpy(img).float().unsqueeze(0) / 255.0
        mask_t = torch.from_numpy(mask.astype(np.int64)).unsqueeze(0)
        return img_t, mask_t, name


def compute_multiclass_dice(pred: torch.Tensor, target: torch.Tensor, num_classes: int = 19) -> float:
    """Mean Dice score across foreground classes."""
    dices = []
    for c in range(1, num_classes):
        p = (pred == c).float()
        t = (target == c).float()
        intersection = (p * t).sum().item()
        total = p.sum().item() + t.sum().item()
        if total > 0:
            dices.append((2.0 * intersection) / (total + 1e-6))
    if not dices:
        return 1.0
    return float(np.mean(dices))


def train(args):
    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    logger.info("Using device: %s (%s)", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU")

    data_root = Path(args.data_root)
    train_dir = data_root / "train"
    val_dir = data_root / "valid"

    train_ds = CachedPelvisDataset(train_dir, img_size=args.img_size, augment=True)
    val_ds = CachedPelvisDataset(val_dir, img_size=args.img_size, augment=False)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda")
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda")
    )

    num_classes = 19
    model = UNet(
        spatial_dims=2,
        in_channels=1,
        out_channels=num_classes,
        channels=(16, 32, 64, 128, 256),
        strides=((2, 2), (2, 2), (2, 2), (2, 2)),
        num_res_units=2,
        dropout=0.1,
    ).to(device)

    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True, lambda_dice=1.0, lambda_ce=1.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    out_ckpt_dir = Path(args.output_dir) / "checkpoints"
    out_ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_ckpt_dir / "best_pelvis_model.pt"

    best_val_dice = 0.0
    history = []

    logger.info("Training %d classes for %d epochs on %s (batch_size=%d, img_size=%d)...",
                num_classes, args.epochs, torch.cuda.get_device_name(0), args.batch_size, args.img_size)

    total_start = time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        train_loss = 0.0
        train_dice = 0.0
        n_train = 0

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
                train_dice += compute_multiclass_dice(preds[b], masks[b], num_classes)
            n_train += imgs.shape[0]

        scheduler.step()
        train_loss /= len(train_loader)
        train_dice /= max(1, n_train)

        # Validation
        model.eval()
        val_loss = 0.0
        val_dice = 0.0
        n_val = 0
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
                    val_dice += compute_multiclass_dice(preds[b], masks[b], num_classes)
                n_val += imgs.shape[0]

        val_loss /= len(val_loader)
        val_dice /= max(1, n_val)
        epoch_time = time.time() - t0

        logger.info(
            "Epoch %2d/%2d [%.2fs] | Train Loss: %.4f Dice: %.4f | Val Loss: %.4f Dice: %.4f",
            epoch, args.epochs, epoch_time, train_loss, train_dice, val_loss, val_dice,
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_dice": train_dice,
            "val_loss": val_loss,
            "val_dice": val_dice,
            "time_sec": epoch_time,
        })

        if val_dice > best_val_dice:
            best_val_dice = val_dice
            ckpt = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_dice": val_dice,
                "val_loss": val_loss,
                "img_size": args.img_size,
                "num_classes": num_classes,
                "class_names": CLASS_NAMES,
            }
            torch.save(ckpt, best_path)
            logger.info("  --> * Best checkpoint updated: Val Mean Dice = %.4f", best_val_dice)

    total_time = time.time() - total_start
    logger.info("Training Finished in %.1fs! Best Val Dice: %.4f", total_time, best_val_dice)

    # Save history
    hist_path = Path(args.output_dir) / "pelvis_training_history.json"
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-Class Pelvis Bone Recognizer on RTX 3060")
    parser.add_argument("--data-root", default=r"D:\bone\proximal_femur_analysis_master\data\raw\pelvis_xray.v1i.coco")
    parser.add_argument("--output-dir", default=r"D:\bone\proximal_femur_analysis_master\outputs")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    train(args)
