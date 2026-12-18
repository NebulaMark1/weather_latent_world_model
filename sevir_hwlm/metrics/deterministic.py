"""Deterministic forecast error metrics for VIL."""

from __future__ import annotations

import torch


def masked_regression_sums(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    scale: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Accumulate per-lead squared/absolute errors over valid pixels.

    All tensors use the model output layout ``[B, T, C, H, W]``.  ``scale`` is
    applied to the residual (use 254 to report errors on the original encoded
    VIL scale).  The returned tensors have shape ``[T]``.
    """
    if pred.shape != target.shape:
        raise ValueError("prediction and target shapes differ")
    if mask.shape != pred.shape:
        mask = mask.expand_as(pred)
    diff = (pred.float() - target.float()) * float(scale)
    valid = mask.bool()
    dims = (0, 2, 3, 4)
    return {
        "squared_error": (diff.pow(2) * valid).sum(dim=dims),
        "absolute_error": (diff.abs() * valid).sum(dim=dims),
        "count": valid.sum(dim=dims),
    }


def finalize_regression_metrics(
    squared_error: list[float],
    absolute_error: list[float],
    count: list[float],
    lead_minutes: list[int] | None = None,
) -> dict:
    """Turn accumulated per-lead sums into JSON-serializable metrics."""
    per_lead = []
    total_sq = 0.0
    total_abs = 0.0
    total_count = 0.0
    for index, (sq, ab, n) in enumerate(zip(squared_error, absolute_error, count)):
        lead = lead_minutes[index] if lead_minutes else 5 * (index + 1)
        per_lead.append(
            {
                "frame_index": index,
                "lead_minutes": int(lead),
                "mse": None if n <= 0 else sq / n,
                "mae": None if n <= 0 else ab / n,
                "valid_pixels": int(n),
            }
        )
        total_sq += sq
        total_abs += ab
        total_count += n
    return {
        "overall": {
            "mse": None if total_count <= 0 else total_sq / total_count,
            "mae": None if total_count <= 0 else total_abs / total_count,
            "valid_pixels": int(total_count),
        },
        "per_lead": per_lead,
    }
