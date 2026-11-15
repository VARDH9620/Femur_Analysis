"""U-Net segmentation training (PyTorch + segmentation-models-pytorch).

Usage:
    python training/train_unet.py

Expects detection crops + masks produced by the annotation workflow:
    dataset/crops/train/images/*.png  +  .../masks/*.png
    dataset/crops/val/images/*.png    +  .../masks/*.png
Augmentation is applied to TRAINING data only. Horizontal flipping must
also swap the side label when the mask carries side information.
"""

import os

import cv2
import numpy as np

from classical import settings
from training.augmentation import augment_pair

SEED = settings.UNET_SEED


def list_pairs(root):
    img_dir, mask_dir = os.path.join(root, "images"), os.path.join(root,
                                                                   "masks")
    pairs = []
    for name in sorted(os.listdir(img_dir)):
        mask_name = os.path.splitext(name)[0] + ".png"
        mask_path = os.path.join(mask_dir, mask_name)
        if os.path.exists(mask_path):
            pairs.append((os.path.join(img_dir, name), mask_path))
    return pairs


def load_pair(img_path, mask_path):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    mask = (cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE) > 127).astype(
        np.uint8)
    return img, mask


def make_batches(pairs, batch, size, train, rng):
    """Yield (images, onehot_masks) batches; augmentation on train only."""
    order = rng.permutation(len(pairs)) if train else np.arange(len(pairs))
    for start in range(0, len(order), batch):
        idxs = order[start:start + batch]
        xs, ys = [], []
        for i in idxs:
            img, mask = load_pair(*pairs[i])
            if train:
                img, mask = augment_pair(img, mask, rng)
            img = cv2.resize(img, (size, size))
            mask = cv2.resize(mask, (size, size),
                              interpolation=cv2.INTER_NEAREST)
            xs.append((img.astype(np.float32) / 255.0 - 0.5) / 0.5)
            onehot = np.stack([1 - mask, mask]).astype(np.float32)
            ys.append(onehot)
        yield np.stack(xs)[:, None], np.stack(ys)


def main():
    try:
        import torch
    except ImportError:
        raise SystemExit("PyTorch is not installed. See requirements.txt "
                         "for the CPU/CUDA install command.")
    from classical.unet_model import SegmentationLoss, build_unet

    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_root = os.path.join("dataset", "crops", "train")
    val_root = os.path.join("dataset", "crops", "val")
    train_pairs, val_pairs = list_pairs(train_root), list_pairs(val_root)
    if not train_pairs or not val_pairs:
        raise SystemExit("No training crops found. Annotate detection crops "
                         "and masks under dataset/crops/{train,val} first.")

    model = build_unet().to(device)
    loss_fn = SegmentationLoss()
    optim = torch.optim.Adam(model.parameters(), lr=settings.UNET_LR)

    best_dice, best_state = -1.0, None
    for epoch in range(settings.UNET_EPOCHS):
        model.train()
        for xb, yb in make_batches(train_pairs, settings.UNET_BATCH,
                                   settings.UNET_INPUT_SIZE, True, rng):
            x = torch.from_numpy(xb).to(device)
            y = torch.from_numpy(yb).to(device)
            optim.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optim.step()

        # validation Dice
        model.eval()
        dices = []
        with torch.no_grad():
            for xb, yb in make_batches(val_pairs, settings.UNET_BATCH,
                                       settings.UNET_INPUT_SIZE, False, rng):
                x = torch.from_numpy(xb).to(device)
                y = torch.from_numpy(yb).to(device)
                prob = torch.softmax(model(x), dim=1)[:, 1]
                pred = (prob > settings.SEG_PROB_THRESHOLD).float()
                inter = (pred * y[:, 1]).sum(dim=(1, 2))
                card = pred.sum(dim=(1, 2)) + y[:, 1].sum(dim=(1, 2))
                dices += (2 * inter / card.clamp(min=1)).tolist()
        mean_dice = float(np.mean(dices)) if dices else 0.0
        print("epoch %03d  val Dice %.4f" % (epoch + 1, mean_dice))
        if mean_dice > best_dice:
            best_dice, best_state = mean_dice, {
                k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    os.makedirs(os.path.dirname(settings.UNET_WEIGHTS), exist_ok=True)
    torch.save({"model_state": model.state_dict(),
                "val_dice": best_dice,
                "config": {"input": settings.UNET_INPUT_SIZE,
                           "loss": settings.UNET_LOSS,
                           "seed": SEED}}, settings.UNET_WEIGHTS)
    print("Saved", settings.UNET_WEIGHTS, "best val Dice %.4f" % best_dice)


if __name__ == "__main__":
    main()
