from pathlib import Path

import pytest
import torch
import yaml

from pygosnet.losses import BackgroundSuppressionLoss, CombinedLoss


def test_topk_numeric():

    criterion = BackgroundSuppressionLoss(
        use_hard_negative=True,
        rho=0.1,
        eta=0.5,
        tolerance_margin=0,
    )

    density = torch.tensor(
        [1.0] + [0.1] * 9
    ).reshape(1, 1, 2, 5)

    mask = torch.zeros_like(density)

    loss = criterion(density, mask)

    expected = 0.5 * 0.109 + 0.5 * 1.0

    assert loss.item() == pytest.approx(expected)

def test_hard_negative_gradient():

    criterion = BackgroundSuppressionLoss(
        use_hard_negative=True,
        rho=0.1,
        eta=0.5,
        tolerance_margin=0,
    )

    density = torch.tensor(
        [1.0] + [0.1] * 9
    ).reshape(1, 1, 2, 5).requires_grad_()

    mask = torch.zeros_like(density)

    loss = criterion(density, mask)

    loss.backward()

    grad = density.grad.flatten()

    assert torch.isfinite(grad).all()

    assert grad[0].item() == pytest.approx(1.1)

    assert grad[1].item() == pytest.approx(0.01)

def test_no_background():

    criterion = BackgroundSuppressionLoss(
        use_hard_negative=True,
    )

    density = torch.ones(
        1, 1, 4, 4,
        requires_grad=True,
    )

    mask = torch.ones_like(density)

    loss = criterion(density, mask)

    assert loss.item() == 0.0

    loss.backward()

    assert torch.all(density.grad == 0)

def test_tolerance_exclusion():

    criterion = BackgroundSuppressionLoss(
        tolerance_margin=1,
    )

    mask = torch.zeros(1, 1, 5, 5)

    mask[0, 0, 2, 2] = 1

    background = criterion.build_background_mask(mask)

    assert background.sum().item() == 16

    assert not background[0, 0, 2, 2]

    assert not background[0, 0, 1, 1]

    assert background[0, 0, 0, 0]


def test_topk_rounds_up_for_nonintegral_candidate_count():
    criterion = BackgroundSuppressionLoss(use_hard_negative=True, tolerance_margin=0)
    density = torch.arange(1.0, 12.0).reshape(1, 1, 1, 11)

    loss = criterion(density, torch.zeros_like(density))

    # k = ceil(0.1 * 11) = 2, so both 10 and 11 contribute to the hard term.
    expected = 0.5 * (506 / 11) + 0.5 * ((10**2 + 11**2) / 2)
    assert loss.item() == pytest.approx(expected)


def test_mse_default_pools_background_cells_across_images():
    density = torch.tensor([[[[2.0, 9.0]]], [[[4.0, 4.0]]]])
    support = torch.tensor([[[[0.0, 1.0]]], [[[0.0, 0.0]]]])

    loss = BackgroundSuppressionLoss()(density, support)

    assert loss.item() == pytest.approx((2**2 + 4**2 + 4**2) / 3)


def test_topk_excludes_gt_tails_tolerance_and_invalid_cells():
    criterion = BackgroundSuppressionLoss(use_hard_negative=True)
    density = torch.zeros(1, 1, 5, 5)
    density[0, 0, 0, 0] = 9.0  # invalid
    density[0, 0, 0, 4] = 8.0  # truncated Gaussian tail below the support threshold
    density[0, 0, 1, 1] = 7.0  # within the tolerance margin
    density[0, 0, 2, 2] = 6.0  # structural support
    density[0, 0, 4, 4] = 2.0  # verified background
    density.requires_grad_()

    support = torch.zeros_like(density, dtype=torch.bool)
    support[0, 0, 2, 2] = True
    truncated = support.clone()
    truncated[0, 0, 0, 4] = True
    valid = torch.ones_like(support)
    valid[0, 0, 0, 0] = False

    loss = criterion(density, support, truncated_support=truncated, valid_mask=valid)
    loss.backward()

    # 25 cells - 9 in dilated support - 1 extra GT tail - 1 invalid = 14, so k = 2.
    assert loss.item() == pytest.approx(0.5 * 4 / 14 + 0.5 * 4 / 2)
    assert torch.count_nonzero(density.grad).item() == 1
    assert density.grad[0, 0, 4, 4].item() == pytest.approx(2 / 14 + 2 / 2)


def test_combined_loss_uses_raw_density_and_per_image_reduction_in_mixed_batch():
    criterion = CombinedLoss(use_hard_negative=True, tolerance_margin=1)
    density = torch.full((3, 1, 4, 4), 2.0, requires_grad=True)
    logits = torch.full_like(density, -1.0, requires_grad=True)
    density_gt = torch.zeros_like(density)
    density_gt[1, 0, 1, 1] = 1.0
    density_gt[2] = 1.0
    support = density_gt > 0
    seg_mask = support.clone()
    seg_mask[1] = True  # The explicit structural mask takes precedence for density losses.
    outputs = {
        "density": density,
        "density_masked": torch.zeros_like(density),
        "segmentation": logits.sigmoid(),
        "segmentation_logits": logits,
    }
    batch = {"density": density_gt, "structural_mask": support, "seg_mask": seg_mask}

    losses = criterion(outputs, batch)
    structural_grad = torch.autograd.grad(losses["structural"], density, retain_graph=True)[0]
    background_grad = torch.autograd.grad(losses["background"], density, retain_graph=True)[0]
    losses["total"].backward()

    # Empty and sparse images each have mean squared background density 4.
    # The third image has no candidates and contributes a zero to the batch mean.
    assert losses["background"].item() == pytest.approx((4 + 4 + 0) / 3)
    assert torch.count_nonzero(structural_grad[0]).item() == 0
    assert torch.count_nonzero(background_grad[0]).item() == 16
    assert torch.count_nonzero(background_grad[2]).item() == 0
    assert torch.count_nonzero(density.grad[0]).item() == 16
    assert torch.count_nonzero(logits.grad[0]).item() == 16

    empty_outputs = {key: value[:1] for key, value in outputs.items()}
    empty_batch = {key: value[:1] for key, value in batch.items()}
    empty_losses = criterion(empty_outputs, empty_batch)
    assert empty_losses["structural"].item() == 0.0
    assert empty_losses["background"].item() == pytest.approx(4.0)
    assert empty_losses["segmentation"].item() > 0.0


def test_combined_mining_excludes_truncated_gt_tail():
    criterion = CombinedLoss(use_hard_negative=True, num_scales=1, tolerance_margin=1)
    density = torch.full((1, 1, 5, 5), 2.0)
    density[0, 0, 0, 0] = 10.0
    density.requires_grad_()
    density_gt = torch.zeros_like(density)
    density_gt[0, 0, 0, 0] = 0.0005
    density_gt[0, 0, 4, 4] = 0.9995
    support = density_gt > 0.001
    outputs = {"density": density, "segmentation_logits": torch.zeros_like(density)}
    batch = {"density": density_gt, "seg_mask": support}

    background = criterion(outputs, batch)["background"]
    background.backward()

    assert background.item() == pytest.approx(4.0)
    assert density.grad[0, 0, 0, 0].item() == 0.0


@pytest.mark.parametrize(
    ("config_name", "use_dcb", "use_hard_negative"),
    [
        ("baseline", False, False),
        ("plus_dcb", True, False),
        ("plus_hardneg", False, True),
        ("pygos_net", True, True),
    ],
)
def test_ablation_config_controls_background_term(config_name, use_dcb, use_hard_negative):
    path = Path(__file__).resolve().parents[1] / "configs" / "ablation" / f"{config_name}.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert config["model"]["kwargs"]["use_dcb"] is use_dcb

    criterion = CombinedLoss(**config["loss"]["kwargs"])
    assert criterion.use_hard_negative is use_hard_negative
    assert criterion.background_loss.rho == 0.1
    assert criterion.background_loss.eta == 0.5
    assert criterion.background_loss.tolerance_margin == 1

    density = torch.arange(1.0, 17.0).reshape(1, 1, 4, 4).requires_grad_()
    mask = torch.zeros_like(density)
    outputs = {"density": density, "segmentation_logits": torch.zeros_like(density)}
    batch = {"density": mask, "structural_mask": mask, "seg_mask": mask}
    losses = criterion(outputs, batch)
    losses["background"].backward()

    expected = 0.5 * (1496 / 16) + 0.5 * ((15**2 + 16**2) / 2)
    assert losses["background"].item() == pytest.approx(expected if use_hard_negative else 0.0)
    assert torch.count_nonzero(density.grad).item() == (16 if use_hard_negative else 0)
    torch.testing.assert_close(
        losses["total"],
        losses["structural"] + criterion.lambda_seg * losses["segmentation"]
        + criterion.lambda_bg * losses["background"],
    )
