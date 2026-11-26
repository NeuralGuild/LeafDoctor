"""Focal Loss with Label Smoothing and optional per-class alpha weights."""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLossWithLabelSmoothing(nn.Module):
    """Multi-class & 2-logit binary Focal Loss with Label Smoothing.

    Combines:
      1. Focal modulating factor (1 - p_t)^gamma to down-weight easy, clean leaves
         and focus gradients on subtle early lesions or cluttered field backgrounds.
      2. Class-balancing alpha weights to counter healthy vs. diseased class imbalance.
      3. Label smoothing to prevent overconfident predictions on noisy field labels.
    """

    def __init__(
        self,
        num_classes: int = 2,
        gamma: float = 2.0,
        alpha: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.05,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        if gamma < 0.0:
            raise ValueError(f"gamma must be >= 0, got {gamma}")
        if not (0.0 <= label_smoothing < 1.0):
            raise ValueError(f"label_smoothing must be in [0, 1), got {label_smoothing}")

        self.num_classes = num_classes
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.reduction = reduction

        if alpha is not None:
            self.register_buffer("alpha", alpha.float())
        else:
            self.alpha = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute loss from raw logits [B, C] and integer class targets [B]."""
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()

        # Construct smoothed target distribution
        with torch.no_grad():
            smooth_targets = torch.full_like(
                log_probs, self.label_smoothing / max(self.num_classes - 1, 1)
            )
            smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing)

        # True-class probability p_t for focal modulation
        p_t = probs.gather(1, targets.unsqueeze(1)).squeeze(1).clamp(min=1e-7, max=1.0)
        focal_factor = (1.0 - p_t) ** self.gamma

        # Cross-entropy against smoothed targets
        ce_loss = -(smooth_targets * log_probs).sum(dim=-1)
        loss = focal_factor * ce_loss

        if self.alpha is not None:
            alpha_t = self.alpha.to(logits.device).gather(0, targets)
            loss = alpha_t * loss

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss
