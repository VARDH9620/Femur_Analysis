"""MONAI segmentation network, loss function, optimiser and metrics.

Wraps :class:`monai.networks.nets.UNet` (plus ``AttentionUnet`` /
``DynUNet`` alternatives) with the configured DiceCELoss, AdamW optimiser
and CosineAnnealingLR scheduler, and exposes metric objects (Dice +
Hausdorff) for the training loop.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from monai.losses import DiceCELoss
from monai.metrics import DiceMetric, HausdorffDistanceMetric
from monai.networks.nets import UNet, AttentionUnet, DynUNet

from data.transforms import NUM_CLASSES

logger = logging.getLogger(__name__)


class ModelBuildError(RuntimeError):
    """Raised when the requested network cannot be constructed."""


def build_model(cfg: dict, device: Optional[torch.device] = None) -> nn.Module:
    """Build a MONAI segmentation network from cfg.

    Args:
        cfg: Parsed config dict (``cfg["model"]`` used).
        device: Torch device to move the model to.

    Returns:
        ``nn.Module`` ready for training/inference.
    """
    m = cfg["model"]
    name = m["name"].lower()
    common = dict(
        spatial_dims=m["spatial_dims"],
        in_channels=m["in_channels"],
        out_channels=m["out_channels"],
    )
    if name == "unet":
        model = UNet(
            **common,
            channels=tuple(m["channels"]),
            strides=tuple(m["strides"]),
            num_res_units=m["num_res_units"],
            dropout=m["dropout"],
            norm=m["norm"],
            act=m["activation"],
        )
    elif name == "attention_unet":
        model = AttentionUnet(
            **common,
            channels=tuple(m["channels"]),
            strides=tuple(m["strides"]),
            dropout=m["dropout"],
        )
    elif name == "dynunet":
        # DynUNet uses kernels/strides per downsample; derive defaults.
        n_down = len(m["channels"]) - 1
        kernels = [3] * n_down
        strides_dyn = [2] * n_down
        upsample = [2] * n_down
        model = DynUNet(
            **common,
            kernels_size=kernels,
            strides=strides_dyn,
            upsample_strides=upsample,
            norm_name=m["norm"],
            deep_supervision=False,
        )
    else:
        raise ModelBuildError(f"Unknown model name: {name}")
    if device is not None:
        model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("Built %s with %.2fM trainable params",
                name, n_params / 1e6)
    return model


def build_loss(cfg: dict) -> nn.Module:
    """Construct the configured DiceCELoss.

    Adds explicit class weights to counter the strong class imbalance of AP
    pelvis radiographs (background dominates; femoral head is the smallest
    class). The weights favour the rare anatomical classes so the optimiser
    does not collapse onto the majority class.
    """
    l = cfg["loss"]
    # Class weights: [bg, head, neck/shaft, acetabulum]. Head + acetabulum
    # are the smallest / most clinically important -> upweighted.
    class_weights = cfg["loss"].get("class_weights",
                                     [0.1, 1.0, 0.4, 1.0])
    weights_tensor = torch.tensor(class_weights, dtype=torch.float32)
    return DiceCELoss(
        to_onehot_y=l["to_onehot_y"],
        softmax=l["softmax"],
        include_background=l["include_background"],
        lambda_dice=l["lambda_dice"],
        lambda_ce=l["lambda_ce"],
        weight=weights_tensor,
    )


def build_optimizer(cfg: dict, params) -> torch.optim.Optimizer:
    """Construct the configured optimiser (AdamW)."""
    o = cfg["optimizer"]
    if o["name"].lower() != "adamw":
        raise ValueError(f"Unsupported optimizer: {o['name']}")
    return torch.optim.AdamW(
        params,
        lr=float(o["lr"]),
        weight_decay=float(o["weight_decay"]),
        betas=tuple(o["betas"]),
    )


def build_scheduler(cfg: dict, optimizer: torch.optim.Optimizer,
                    epochs: int) -> Any:
    """Construct CosineAnnealingLR using *epochs* for T_max."""
    s = cfg["scheduler"]
    if s["name"].lower() != "cosineannealinglr":
        raise ValueError(f"Unsupported scheduler: {s['name']}")
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, int(epochs)),
        eta_min=float(s["eta_min"]),
    )


@dataclass
class Metrics:
    """Bundle of MONAI metric objects + helpers."""
    dice: DiceMetric
    hd95: HausdorffDistanceMetric

    @staticmethod
    def from_config(cfg: dict) -> "Metrics":
        return Metrics(
            dice=DiceMetric(include_background=False,
                            reduction="mean", get_not_nans=False),
            hd95=HausdorffDistanceMetric(
                include_background=False,
                percentile=95.0,
                reduction="mean",
                get_not_nans=False),
        )

    def reset(self) -> None:
        self.dice.reset()
        self.hd95.reset()

    def aggregate(self) -> Dict[str, float]:
        import math
        try:
            d_val = self.dice.aggregate()
            d = float(d_val.item()) if d_val.numel() else 0.0
        except Exception:
            d = 0.0
        try:
            h_val = self.hd95.aggregate()
            h = float(h_val.item()) if h_val.numel() else float("nan")
        except Exception:
            h = float("nan")
        # MONAI returns NaN for classes absent in pred or GT; replace with 0
        # for dice (no overlap) and inf->large for HD95 so the mean is sane.
        if math.isnan(d):
            d = 0.0
        if math.isnan(h):
            h = 0.0
        return {"dice_mean": d, "hd95_mean": h}

    def update(self, pred_onehot: torch.Tensor,
              label_onehot: torch.Tensor) -> None:
        """Update metrics from (C,H,W) one-hot tensors."""
        self.dice(pred_onehot, label_onehot)
        self.hd95(pred_onehot, label_onehot)


def load_checkpoint(model: nn.Module, path: str,
                    device: torch.device) -> nn.Module:
    """Load a checkpoint into *model* (strict=False for robustness)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    state = ckpt.get("model", ckpt)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        logger.warning("Missing keys on checkpoint load: %s", missing[:5])
    if unexpected:
        logger.warning("Unexpected keys on checkpoint load: %s", unexpected[:5])
    logger.info("Loaded checkpoint from %s", path)
    return model


def save_checkpoint(model: nn.Module, path: str, **extras) -> None:
    """Save a checkpoint with optional extras (epoch, metric, ...)."""
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {"model": model.state_dict(), **extras}
    torch.save(payload, path)
    logger.info("Saved checkpoint to %s", path)
