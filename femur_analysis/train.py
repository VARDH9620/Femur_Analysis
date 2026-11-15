#!/usr/bin/env python3
"""Training & validation loop for the proximal-femur segmentation model.

Usage::

    python train.py --epochs 50 --batch-size 4
    python train.py --config configs/config.yaml --epochs 100

Trains a MONAI UNet with DiceCELoss + AdamW + CosineAnnealingLR, evaluating
Dice and HD95 on the validation split each epoch.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

# Make sibling packages importable when running as a script.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils.config import (load_config, save_config, setup_logging,
                          seed_everything, get_device,
                          ensure_output_dirs, project_root)
from data.dataloader import build_dataloaders
from data.transforms import LABEL_KEY
from models.segmenter import (build_model, build_loss, build_optimizer,
                              build_scheduler, Metrics, save_checkpoint,
                              load_checkpoint)
from models.postprocess import full_postprocess

logger = logging.getLogger("train")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train femur segmentation model")
    p.add_argument("--config", default=None, help="Path to config.yaml")
    p.add_argument("--epochs", type=int, default=None,
                   help="Override training.max_epochs")
    p.add_argument("--batch-size", type=int, default=None,
                   help="Override training.batch_size")
    p.add_argument("--device", default=None, help="cpu | cuda")
    p.add_argument("--resume", default=None, help="Checkpoint to resume from")
    p.add_argument("--max-train-samples", type=int, default=None,
                   help="Limit training set size (debug)")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args()


def validate(model, val_loader, loss_fn, device, metrics: Metrics,
             cfg: dict) -> Dict[str, float]:
    """Run one validation epoch; return mean loss + aggregated metrics."""
    model.eval()
    metrics.reset()
    total_loss, n_batches = 0.0, 0
    post_cfg = cfg["postprocess"]
    with torch.no_grad():
        for batch in val_loader:
            images = batch["image"].to(device).float()
            labels = batch[LABEL_KEY].to(device).long()
            if labels.dim() == 3:
                labels = labels.unsqueeze(1)
            outputs = model(images)
            loss = loss_fn(outputs, labels)
            total_loss += loss.item()
            n_batches += 1
            # Build one-hot prediction + label for metrics.
            # labels is (B,1,H,W); outputs is (B,C,H,W).
            lbl_idx = labels  # (B,1,H,W)
            pred_idx = outputs.argmax(dim=1, keepdim=True)  # (B,1,H,W)
            pred_oh = torch.zeros_like(outputs)
            pred_oh.scatter_(1, pred_idx, 1.0)
            lbl_oh = torch.zeros_like(outputs)
            lbl_oh.scatter_(1, lbl_idx, 1.0)
            # Per-sample metric update.
            b = pred_oh.shape[0]
            for i in range(b):
                metrics.update(pred_oh[i], lbl_oh[i])
    mean_loss = total_loss / max(1, n_batches)
    agg = metrics.aggregate()
    return {"val_loss": mean_loss, **agg}


def train(args: argparse.Namespace) -> None:
    setup_logging(getattr(logging, args.log_level.upper(), logging.INFO))
    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg["training"]["max_epochs"] = args.epochs
        cfg["scheduler"]["T_max"] = args.epochs
    if args.batch_size is not None:
        cfg["training"]["batch_size"] = args.batch_size
    seed_everything(cfg["project"]["seed"])
    ensure_output_dirs(cfg)
    device = torch.device(args.device) if args.device else get_device()
    logger.info("Using device %s", device)

    # Dataloaders.
    loaders = build_dataloaders(cfg)
    train_loader = loaders["train"]
    val_loader = loaders["val"]
    if args.max_train_samples is not None:
        train_loader.dataset.data = train_loader.dataset.data[:args.max_train_samples]

    # Model / loss / optimiser / scheduler.
    model = build_model(cfg, device=device)
    loss_fn = build_loss(cfg).to(device)
    optimizer = build_optimizer(cfg, model.parameters())
    scheduler = build_scheduler(cfg, optimizer, cfg["training"]["max_epochs"])
    metrics = Metrics.from_config(cfg)

    start_epoch = 0
    best_metric = -1.0
    best_path = Path(cfg["paths"]["checkpoint_dir"]) / "best_model.pt"
    last_path = Path(cfg["paths"]["checkpoint_dir"]) / "last_model.pt"

    if args.resume:
        load_checkpoint(model, args.resume, device)
        # Try to load optimiser/scheduler state.
        try:
            ckpt = torch.load(args.resume, map_location=device,
                              weights_only=False)
            if "optimizer" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer"])
            if "scheduler" in ckpt:
                scheduler.load_state_dict(ckpt["scheduler"])
            if "epoch" in ckpt:
                start_epoch = int(ckpt["epoch"]) + 1
            if "best_metric" in ckpt:
                best_metric = float(ckpt["best_metric"])
            logger.info("Resumed from epoch %d (best=%.4f)",
                        start_epoch, best_metric)
        except Exception as exc:
            logger.warning("Could not restore optimizer/scheduler state: %s",
                           exc)

    # Persist the resolved config for reproducibility.
    save_config(cfg, Path(cfg["paths"]["output_dir"]) / "resolved_config.yaml")

    history = []
    max_epochs = cfg["training"]["max_epochs"]
    val_interval = cfg["training"]["val_interval"]
    for epoch in range(start_epoch, max_epochs):
        model.train()
        epoch_loss, n = 0.0, 0
        t0 = time.time()
        for batch in train_loader:
            images = batch["image"].to(device).float()
            labels = batch[LABEL_KEY].to(device).long()
            # DiceCELoss(to_onehot_y=True) expects (B, 1, H, W).
            if labels.dim() == 3:
                labels = labels.unsqueeze(1)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            loss = loss_fn(outputs, labels)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n += 1
        scheduler.step()
        mean_loss = epoch_loss / max(1, n)
        lr = optimizer.param_groups[0]["lr"]
        logger.info("Epoch %d/%d  train_loss=%.4f  lr=%.2e  (%.1fs)",
                    epoch + 1, max_epochs, mean_loss, lr, time.time() - t0)
        rec = {"epoch": epoch + 1, "train_loss": mean_loss, "lr": lr}

        if (epoch + 1) % val_interval == 0:
            v = validate(model, val_loader, loss_fn, device, metrics, cfg)
            logger.info("  val_loss=%.4f  dice=%.4f  hd95=%.2f",
                        v["val_loss"], v["dice_mean"], v["hd95_mean"])
            rec.update(v)
            if v["dice_mean"] > best_metric + cfg["training"]["best_metric_delta"]:
                best_metric = v["dice_mean"]
                save_checkpoint(model, str(best_path), epoch=epoch,
                                best_metric=best_metric,
                                optimizer=optimizer.state_dict(),
                                scheduler=scheduler.state_dict())
                logger.info("  * new best dice=%.4f -> %s",
                            best_metric, best_path)
        history.append(rec)
        save_checkpoint(model, str(last_path), epoch=epoch,
                        best_metric=best_metric,
                        optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict())
        # Persist history.
        hist_path = Path(cfg["paths"]["output_dir"]) / "training_history.json"
        hist_path.write_text(json.dumps(history, indent=2))

    logger.info("Training complete. Best val Dice=%.4f", best_metric)
    summary = {
        "best_val_dice": best_metric,
        "best_checkpoint": str(best_path),
        "epochs_run": max_epochs - start_epoch,
    }
    (Path(cfg["paths"]["output_dir"]) / "training_summary.json").write_text(
        json.dumps(summary, indent=2))


if __name__ == "__main__":
    train(parse_args())
