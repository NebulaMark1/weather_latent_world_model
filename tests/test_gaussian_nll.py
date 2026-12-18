from __future__ import annotations

import torch

from sevir_hwlm.losses.gaussian_nll import masked_gaussian_nll


def test_masked_gaussian_nll_value_and_missing_invariance() -> None:
    pred_mean = torch.zeros(1, 1, 1, 2, 2)
    pred_logvar = torch.zeros(1, 1, 1, 2, 2)
    target = torch.ones(1, 1, 1, 2, 2)
    mask = torch.ones(1, 1, 1, 2, 2, dtype=torch.bool)
    loss = masked_gaussian_nll(pred_mean, pred_logvar, target, mask)
    assert loss.item() == 0.5

    mask[0, 0, 0, 0, 0] = False
    target[0, 0, 0, 0, 0] = 100.0
    loss2 = masked_gaussian_nll(pred_mean, pred_logvar, target, mask)
    assert torch.isclose(loss, loss2)


def test_masked_gaussian_nll_mask_gradient() -> None:
    mean = torch.zeros(1, 1, 1, 2, 2, requires_grad=True)
    logvar = torch.zeros_like(mean, requires_grad=True)
    target = torch.ones(1, 1, 1, 2, 2)
    mask = torch.ones(1, 1, 1, 2, 2, dtype=torch.bool)
    mask[0, 0, 0, 0, 0] = False
    loss = masked_gaussian_nll(mean, logvar, target, mask)
    loss.backward()
    assert mean.grad is not None and logvar.grad is not None
    assert mean.grad[~mask] == 0
    assert logvar.grad[~mask] == 0


def test_masked_gaussian_nll_all_missing() -> None:
    mean = torch.zeros(1, 2, 1, 2, 2, requires_grad=True)
    logvar = torch.zeros_like(mean, requires_grad=True)
    target = torch.ones(1, 2, 1, 2, 2)
    mask = torch.zeros(1, 2, 1, 2, 2, dtype=torch.bool)
    loss = masked_gaussian_nll(mean, logvar, target, mask)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.zeros_like(mean).eq(mean.grad).all()
