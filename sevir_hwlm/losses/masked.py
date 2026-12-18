"""Mask-aware deterministic forecast losses."""

from __future__ import annotations

import torch


def _per_frame_masked_mean(
    values: torch.Tensor, mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean over all non-time dimensions for each sample/frame.

    ``values`` and ``mask`` are ``[B, T, ...]``.  Frames with no valid pixels
    are excluded from the time average.
    """
    if values.shape != mask.shape:
        # Allow a 1-channel mask to broadcast over values.
        mask = mask.expand_as(values)
    values = values.float()
    mask = mask.bool()
    reduce_dims = tuple(range(2, values.ndim))
    valid = mask.sum(dim=reduce_dims)  # [B, T]
    per_frame = (values * mask).sum(dim=reduce_dims) / valid.clamp(min=1)
    return per_frame, valid


def _average_valid_frames(
    per_frame: torch.Tensor, valid_pixels: torch.Tensor
) -> torch.Tensor:
    valid_frames = (valid_pixels > 0).float()
    n_valid = valid_frames.sum(dim=1).clamp(min=1)
    per_sample = (per_frame * valid_frames).sum(dim=1) / n_valid
    return per_sample.mean()


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    per_frame, valid = _per_frame_masked_mean((pred - target) ** 2, mask)
    return _average_valid_frames(per_frame, valid)


def masked_mae(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    per_frame, valid = _per_frame_masked_mean((pred - target).abs(), mask)
    return _average_valid_frames(per_frame, valid)


def forecast_deterministic_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    *,
    mse_weight: float = 1.0,
    mae_weight: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Return per-sample time-major masked MSE/MAE and their weighted sum.

    ``pred``/``target``/``mask`` use the model output convention
    ``[B, T, C, H, W]``.
    """
    mse = masked_mse(pred, target, mask)
    mae = masked_mae(pred, target, mask)
    total = mse_weight * mse + mae_weight * mae
    return {"mse": mse, "mae": mae, "total": total}
