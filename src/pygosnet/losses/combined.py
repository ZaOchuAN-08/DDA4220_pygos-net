import torch.nn as nn

from .structural import MaskedStructuralLoss
from .segmentation import WeightedSegmentationLoss
from .background import BackgroundSuppressionLoss


class CombinedLoss(nn.Module):
    """Combine structural, segmentation and background supervision.

    An explicit False disables the added background term for ablations.
    Omitting the switch preserves the legacy background MSE.
    """

    def __init__(
        self,
        lambda_seg: float = 0.1,
        lambda_bg: float = 0.05,
        num_scales: int = 3,
        ssim_data_range: float = 1.0,
        foreground_weight: float = 1.0,
        background_weight: float = 1.0,
        use_hard_negative: bool | None = None,
        rho: float = 0.1,
        eta: float = 0.5,
        tolerance_margin: int | None = None,
    ):
        super().__init__()

        if lambda_seg < 0 or lambda_bg < 0:
            raise ValueError("Loss coefficients must be non-negative.")

        self.lambda_seg = lambda_seg
        self.lambda_bg = lambda_bg
        self.use_hard_negative = (
            None if use_hard_negative is None else bool(use_hard_negative)
        )

        self.structural_loss = MaskedStructuralLoss(
            num_scales=num_scales,
            data_range=ssim_data_range,
        )

        self.segmentation_loss = WeightedSegmentationLoss(
            foreground_weight=foreground_weight,
            background_weight=background_weight,
        )

        self.background_loss = BackgroundSuppressionLoss(
            use_hard_negative=self.use_hard_negative is True,
            rho=rho,
            eta=eta,
            tolerance_margin=tolerance_margin,
        )

    def forward(
        self,
        outputs: dict,
        batch: dict,
    ) -> dict:

        required_outputs = ("density", "segmentation_logits")
        required_batch = (
            "density",
            "seg_mask",
        )

        for key in required_outputs:
            if key not in outputs:
                raise KeyError(f"Missing model output: {key}")

        for key in required_batch:
            if key not in batch:
                raise KeyError(f"Missing batch field: {key}")

        density_pred = outputs["density"]
        segmentation_logits = outputs["segmentation_logits"]

        density_gt = batch["density"]
        seg_mask = batch["seg_mask"]
        # Older datasets used the same GT support map for both tasks.
        structural_mask = batch.get("structural_mask", seg_mask)

        sl = self.structural_loss(
            density_pred,
            density_gt,
            structural_mask,
        )

        seg = self.segmentation_loss(
            segmentation_logits,
            seg_mask,
        )

        if self.use_hard_negative is None:
            bg = self.background_loss(density_pred, structural_mask)
        elif self.use_hard_negative:
            # The thresholded structural mask defines the margin. Positive GT
            # tails from the truncated Gaussian are also excluded from mining.
            bg = self.background_loss(
                density_pred,
                structural_mask,
                truncated_support=density_gt > 0,
                valid_mask=batch.get("valid_mask"),
            )
        else:
            bg = density_pred[:0].sum()

        total = (
            sl
            + self.lambda_seg * seg
            + self.lambda_bg * bg
        )

        return {
            "total": total,
            "structural": sl,
            "segmentation": seg,
            "background": bg,
        }
