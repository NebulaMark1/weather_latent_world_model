"""Masked heteroscedastic Gaussian NLL for VIL forecasts."""

from __future__ import annotations

import torch

from ..models.gaussian import clamp_logvar
from .masked import average_valid_frames, per_frame_masked_mean


def gaussian_nll_per_frame(
    pred_mean: torch.Tensor,
    pred_logvar: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-frame valid-pixel NLL and valid-pixel counts."""
    if pred_mean.shape != target.shape:
        raise ValueError("prediction and target shapes differ")
    if pred_logvar.shape != pred_mean.shape:
        raise ValueError("pred_mean and pred_logvar shapes differ")
    mean = pred_mean.float()
    logvar = clamp_logvar(pred_logvar.float())
    target = target.float()
    nll = 0.5 * (
        logvar + (target - mean).pow(2) * torch.exp(-logvar)
    )
    return per_frame_masked_mean(nll, mask)


def masked_gaussian_nll(
    pred_mean: torch.Tensor,
    pred_logvar: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Per-frame valid-pixel NLL followed by a valid-frame average.

    Inputs use the time-major model layout ``[B, T, C, H, W]``.
    """
    per_frame, valid = gaussian_nll_per_frame(
        pred_mean, pred_logvar, target, mask
    )
    return average_valid_frames(per_frame, valid)
