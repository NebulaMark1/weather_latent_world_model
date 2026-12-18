from __future__ import annotations

import torch

from sevir_hwlm.losses.masked import (
    forecast_deterministic_loss,
    masked_mae,
    masked_mse,
)


def _batch():
    torch.manual_seed(0)
    pred = torch.randn(2, 3, 1, 4, 4)
    target = torch.randn(2, 3, 1, 4, 4)
    mask = torch.ones(2, 3, 1, 4, 4, dtype=torch.bool)
    mask[0, 0, :, 0, 0] = False
    mask[1, 2] = False  # an entirely missing frame must be ignored
    return pred, target, mask


def test_missing_pixels_do_not_affect_loss_or_gradients() -> None:
    pred, target, mask = _batch()
    pred.requires_grad_(True)
    loss = masked_mse(pred, target, mask)
    loss.backward()
    assert torch.all(pred.grad[~mask] == 0)

    changed = pred.detach().clone()
    changed[~mask] = 123.0
    assert torch.isclose(
        masked_mse(pred.detach(), target, mask),
        masked_mse(changed, target, mask),
        atol=0,
        rtol=0,
    )


def test_zero_when_prediction_matches_target() -> None:
    pred, target, mask = _batch()
    assert masked_mse(pred, pred, mask).item() == 0.0
    assert masked_mae(pred, pred, mask).item() == 0.0


def test_all_missing_does_not_produce_nan() -> None:
    pred = torch.randn(1, 12, 1, 4, 4, requires_grad=True)
    target = torch.randn(1, 12, 1, 4, 4)
    mask = torch.zeros(1, 12, 1, 4, 4, dtype=torch.bool)
    result = forecast_deterministic_loss(pred, target, mask)
    assert torch.isfinite(result["total"])
    result["total"].backward()
    assert torch.isfinite(pred.grad).all()
    assert torch.all(pred.grad == 0)
