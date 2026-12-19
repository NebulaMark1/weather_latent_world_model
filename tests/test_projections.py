from __future__ import annotations

import torch

from sevir_hwlm.metrics.projections import (
    projection_base_masks,
    projection_moments,
)


def test_projection_base_masks() -> None:
    pos, neg = projection_base_masks(8, "mean", 8, 8)
    assert pos.all() and not neg.any()
    pos, neg = projection_base_masks(8, "left_minus_right", 8, 8)
    assert int(pos.sum()) == 32
    assert int(neg.sum()) == 32
    pos, neg = projection_base_masks(8, "center_minus_surround", 8, 8)
    assert int(pos.sum()) == 16
    assert int(neg.sum()) == 48


def test_projection_moments_difference_and_shared_variance() -> None:
    target = torch.ones(1, 1, 1, 8, 8)
    target_mask = torch.ones_like(target, dtype=torch.bool)
    means = torch.full((1, 1, 1, 1, 8, 8), 2.0)
    logvars = torch.zeros_like(means)
    target_proj, comp_proj, comp_var, valid = projection_moments(
        target,
        target_mask,
        means,
        logvars,
        8,
        "left_minus_right",
        rho=0.0,
    )
    assert torch.allclose(target_proj, torch.zeros_like(target_proj))
    assert torch.allclose(comp_proj, torch.zeros_like(comp_proj))
    assert torch.allclose(comp_var, torch.full_like(comp_var, 1.0 / 16.0))
    assert bool(valid.all())

    # With one scalar shared noise per member, the left-right difference of
    # constant sigma=1 has shared variance (1-1)^2 = 0.
    _, _, shared_var, _ = projection_moments(
        target,
        target_mask,
        means,
        logvars,
        8,
        "left_minus_right",
        rho=0.5,
    )
    assert torch.allclose(
        shared_var, torch.full_like(shared_var, 0.5 * (1.0 / 16.0))
    )

    # If the positive side is entirely masked out, that tile is skipped.
    mask = target_mask.clone()
    pos, _ = projection_base_masks(8, "left_minus_right", 8, 8)
    mask[..., pos] = False
    _, _, _, valid = projection_moments(
        target, mask, means, logvars, 8, "left_minus_right", rho=0.0
    )
    assert not bool(valid.any())
