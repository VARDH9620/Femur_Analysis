"""U-Net architecture builder (single-channel input, 2-class output).

Requires: torch + segmentation-models-pytorch (optional dependencies).
The architecture follows the classic encoder-decoder design with skip
connections described in Chapter 5 of the report and Ronneberger et al.
(2015).
"""

from classical import settings


def build_unet():
    """Build a U-Net (efficientnet-b2 encoder by default).

    Returns an nn.Module mapping (N,1,256,256) float tensor -> (N,2,256,256)
    logits. Raises ImportError with installation guidance if the optional
    deep-learning stack is missing.
    """
    import torch.nn as nn
    import segmentation_models_pytorch as smp

    model = smp.Unet(
        encoder_name="efficientnet-b2",
        encoder_weights=None,          # initialisation is set by the trainer
        in_channels=1,
        classes=settings.UNET_NUM_CLASSES,
    )
    return model


class SegmentationLoss:
    """BCE + Dice combined loss (spec Section 7.3)."""

    def __init__(self):
        import torch.nn as nn

        self.bce = nn.BCEWithLogitsLoss()

    def __call__(self, logits, target_onehot):
        import torch

        bce = self.bce(logits, target_onehot)
        probs = torch.softmax(logits, dim=1)[:, 1:2]
        target = target_onehot[:, 1:2]
        dims = (1, 2, 3)
        intersection = torch.sum(probs * target, dims)
        cardinality = torch.sum(probs + target, dims)
        dice = 1.0 - torch.mean((2.0 * intersection + 1e-6) /
                                (cardinality + 1e-6))
        return bce + dice
