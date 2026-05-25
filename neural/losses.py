from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        target = target.float()
        dims = (1, 2, 3)
        intersection = torch.sum(probs * target, dims)
        denom = torch.sum(probs + target, dims)
        dice = (2.0 * intersection + self.smooth) / (denom + self.smooth)
        return 1.0 - dice.mean()


class MulticlassDiceLoss(nn.Module):
    def __init__(self, num_classes: int, ignore_index: int = 255, smooth: float = 1.0):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        valid = target != self.ignore_index
        safe_target = torch.where(valid, target, torch.zeros_like(target))
        one_hot = F.one_hot(safe_target.long(), self.num_classes).permute(0, 3, 1, 2).float()
        valid_f = valid.unsqueeze(1).float()
        probs = F.softmax(logits, dim=1) * valid_f
        one_hot = one_hot * valid_f
        dims = (0, 2, 3)
        intersection = torch.sum(probs * one_hot, dims)
        denom = torch.sum(probs + one_hot, dims)
        dice = (2.0 * intersection + self.smooth) / (denom + self.smooth)
        return 1.0 - dice.mean()


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, ignore_index: int = 255):
        super().__init__()
        self.gamma = gamma
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, target.long(), ignore_index=self.ignore_index, reduction="none")
        valid = target != self.ignore_index
        pt = torch.exp(-ce)
        loss = ((1.0 - pt) ** self.gamma) * ce
        if valid.any():
            return loss[valid].mean()
        return loss.mean() * 0.0


def consistency_loss(logits_a: torch.Tensor, logits_b: torch.Tensor) -> torch.Tensor:
    pa = F.softmax(logits_a, dim=1)
    pb = F.softmax(logits_b, dim=1)
    return F.mse_loss(pa, pb)


def entropy_minimization_loss(logits: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    probs = F.softmax(logits, dim=1).clamp_min(1e-6)
    entropy = -(probs * probs.log()).sum(dim=1)
    if mask is not None:
        valid = mask > 0
        if valid.any():
            return entropy[valid].mean()
    return entropy.mean()

