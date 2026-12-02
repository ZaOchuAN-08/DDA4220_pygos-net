import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class BackgroundSuppressionLoss(nn.Module):
    """Penalize raw predicted density on ground-truth background cells."""

    def __init__(
        self,
        use_hard_negative: bool = False,
        rho: float = 0.1,
        eta: float = 0.5,
        tolerance_margin: int | None = None,
    ):
        super().__init__()

        if not 0 < rho <= 1:
            raise ValueError("rho must be in (0, 1].")

        if not 0 <= eta <= 1:
            raise ValueError("eta must be in [0, 1].")

        if tolerance_margin is None:
            tolerance_margin = 1 if use_hard_negative else 0
        if not isinstance(tolerance_margin, int) or tolerance_margin < 0:
            raise ValueError("tolerance_margin must be a non-negative integer.")

        self.use_hard_negative = use_hard_negative
        self.rho = rho
        self.eta = eta
        self.tolerance_margin = tolerance_margin

    def build_background_mask(
        self,
        structural_mask: torch.Tensor,
        *,
        truncated_support: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exclude GT support, its square tolerance margin, and invalid cells."""
        background = structural_mask <= 0
        margin = self.tolerance_margin
        if margin:
            expanded_support = F.max_pool2d(
                (~background).float(),
                kernel_size=2 * margin + 1,
                stride=1,
                padding=margin,
            ).bool()
            background = ~expanded_support

        if truncated_support is not None:
            if truncated_support.shape != background.shape:
                raise ValueError("Truncated support and structural mask shapes must match.")
            truncated_support = truncated_support.to(device=background.device, dtype=torch.bool)
            background = background & ~truncated_support

        if valid_mask is not None:
            if valid_mask.shape != background.shape:
                raise ValueError("Valid mask and structural mask shapes must match.")
            valid_mask = valid_mask.to(device=background.device, dtype=torch.bool)
            background = background & valid_mask

        return background

    def forward(
        self,
        density_pred: torch.Tensor,
        structural_mask: torch.Tensor,
        *,
        truncated_support: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if density_pred.shape != structural_mask.shape:
            raise ValueError("Density and structural mask shapes must match.")
        if self.use_hard_negative and density_pred.ndim != 4:
            raise ValueError("Hard-negative mining expects density maps shaped [B, C, H, W].")

        background_mask = self.build_background_mask(
            structural_mask.to(device=density_pred.device),
            truncated_support=truncated_support,
            valid_mask=valid_mask,
        )

        if not self.use_hard_negative:
            values = density_pred[background_mask]
            return values.square().mean() if values.numel() else values.sum()

        image_losses = []
        for image_pred, image_background in zip(density_pred, background_mask):
            values = image_pred[image_background]
            if values.numel() == 0:
                # Summing the empty selection preserves the graph and gives zero gradients.
                image_losses.append(values.sum())
                continue

            diffuse_loss = values.square().mean()
            k = max(1, math.ceil(self.rho * values.numel()))
            indices = torch.topk(values.detach(), k=k).indices
            hard_loss = values[indices].square().mean()
            image_losses.append((1 - self.eta) * diffuse_loss + self.eta * hard_loss)

        if not image_losses:
            return density_pred.sum()
        return torch.stack(image_losses).mean()
