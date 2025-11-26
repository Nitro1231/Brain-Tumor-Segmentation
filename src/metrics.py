# src/metrics.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


def one_hot(labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    """
    Convert labels (B, D, H, W) -> one-hot (B, C, D, H, W).
    """
    return F.one_hot(labels, num_classes=num_classes).permute(0, 4, 1, 2, 3).float()


def dice_coefficient(
    preds: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    include_background: bool = False,
    eps: float = 1e-6,
) -> float:
    """
    Compute the mean multi-class Dice coefficient.

    Args:
        preds: predicted labels, shape (B, D, H, W), integer.
        targets: ground-truth labels, shape (B, D, H, W), integer.
        num_classes: number of classes.
        include_background: whether to include class 0 in Dice.
    """
    if preds.shape != targets.shape:
        raise ValueError(
            f"Shape mismatch in dice_coefficient: preds {preds.shape}, "
            f"targets {targets.shape}"
        )

    preds_1h = one_hot(preds, num_classes=num_classes)
    targets_1h = one_hot(targets, num_classes=num_classes)

    dims = (0, 2, 3, 4)  # sum over batch and spatial dims
    intersection = torch.sum(preds_1h * targets_1h, dim=dims)
    cardinality = torch.sum(preds_1h, dim=dims) + torch.sum(targets_1h, dim=dims)

    dice = (2.0 * intersection + eps) / (cardinality + eps)

    if not include_background and num_classes > 1:
        dice = dice[1:]

    return dice.mean().item()


class SoftDiceLoss(nn.Module):
    def __init__(
        self,
        num_classes: int,
        include_background: bool = False,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.include_background = include_background
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: (B, C, D, H, W)
            targets: (B, D, H, W)
        """
        num_classes = self.num_classes
        probs = F.softmax(logits, dim=1)
        targets_1h = one_hot(targets, num_classes=num_classes)

        dims = (0, 2, 3, 4)
        intersection = torch.sum(probs * targets_1h, dim=dims)
        cardinality = torch.sum(probs, dim=dims) + torch.sum(targets_1h, dim=dims)

        dice = (2.0 * intersection + self.eps) / (cardinality + self.eps)
        if not self.include_background and num_classes > 1:
            dice = dice[1:]
        loss = 1.0 - dice.mean()
        return loss


class DiceCELoss(nn.Module):
    """
    Combined CrossEntropy + Soft Dice loss.

    This encourages good calibration (CE) and overlap (Dice).
    """

    def __init__(
        self,
        num_classes: int,
        ce_weight: float = 0.5,
        dice_weight: float = 0.5,
        include_background: bool = False,
        class_weights: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.ce = nn.CrossEntropyLoss(weight=class_weights)
        self.dice = SoftDiceLoss(
            num_classes=num_classes,
            include_background=include_background,
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        loss_ce = self.ce(logits, targets)
        loss_dice = self.dice(logits, targets)
        return self.ce_weight * loss_ce + self.dice_weight * loss_dice


def dice_from_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    include_background: bool = False,
) -> float:
    """
    Convenience function: argmax logits -> labels, then Dice.
    """
    preds = torch.argmax(logits, dim=1)  # (B, D, H, W)
    return dice_coefficient(
        preds=preds,
        targets=targets,
        num_classes=num_classes,
        include_background=include_background,
    )
