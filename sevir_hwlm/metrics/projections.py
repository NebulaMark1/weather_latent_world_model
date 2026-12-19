"""Evaluation-only signed spatial projection diagnostics."""

from __future__ import annotations

import torch

from .probabilistic import (
    regional_mean,
)


PROJECTIONS = (
    "mean",
    "left_minus_right",
    "top_minus_bottom",
    "center_minus_surround",
)


def projection_base_masks(
    region_size: int,
    projection: str,
    height: int,
    width: int,
    *,
    center_fraction: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return positive/negative pixel masks tiled over an H x W field.

    ``center_minus_surround`` defines the center as the central
    ``center_fraction`` of rows and columns of every tile.
    """
    if projection not in PROJECTIONS:
        raise ValueError(f"unknown projection: {projection}")
    if region_size <= 0:
        raise ValueError("region_size must be positive")
    if height % region_size or width % region_size:
        raise ValueError("height and width must be divisible by region_size")
    pattern_pos = torch.zeros(region_size, region_size, dtype=torch.bool)
    pattern_neg = torch.zeros_like(pattern_pos)
    if projection == "mean":
        pattern_pos.fill_(True)
    elif projection == "left_minus_right":
        half = region_size // 2
        pattern_pos[:, :half] = True
        pattern_neg[:, half:] = True
    elif projection == "top_minus_bottom":
        half = region_size // 2
        pattern_pos[:half, :] = True
        pattern_neg[half:, :] = True
    else:
        half = region_size // 2
        low = max(0, (region_size - half) // 2)
        high = min(region_size, low + half)
        pattern_pos[low:high, low:high] = True
        pattern_neg[~pattern_pos] = True
    pos = pattern_pos.repeat(
        height // region_size, width // region_size
    )
    neg = pattern_neg.repeat(
        height // region_size, width // region_size
    )
    return pos, neg


def _masked_projection(
    value: torch.Tensor,
    positive_mask: torch.Tensor,
    negative_mask: torch.Tensor,
    region_size: int,
    projection: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project a field; returns projection, positive/negative counts, and validity."""
    if projection == "mean":
        mean, count = regional_mean(value, positive_mask, region_size)
        return mean, count, count, count > 0
    pos_mean, pos_count = regional_mean(
        value, positive_mask, region_size
    )
    neg_mean, neg_count = regional_mean(
        value, negative_mask, region_size
    )
    valid = (pos_count > 0) & (neg_count > 0)
    return pos_mean - neg_mean, pos_count, neg_count, valid


def projection_moments(
    target: torch.Tensor,
    target_mask: torch.Tensor,
    component_means: torch.Tensor,
    component_logvars: torch.Tensor,
    region_size: int,
    projection: str,
    *,
    rho: float | None = None,
    center_fraction: float = 0.5,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Compute target/component projection moments.

    Returns ``(target_projection, component_projections,
    component_projection_vars, valid)``.  For A2 shared noise, pass
    ``rho``; the projection variance then uses the analytic shared-noise
    formula instead of independent conditional variance.
    """
    if target.shape != target_mask.shape:
        raise ValueError("target and mask shapes differ")
    if component_means.ndim != target.ndim + 1:
        raise ValueError("components must be [S, *target.shape]")
    if component_means.shape != component_logvars.shape:
        raise ValueError("component means/logvars shapes differ")
    if component_means.shape[1:] != target.shape:
        raise ValueError("component shapes must match target")
    if rho is not None and not 0.0 <= float(rho) <= 1.0:
        raise ValueError("rho must be in [0, 1]")
    height, width = target.shape[-2:]
    pos_base, neg_base = projection_base_masks(
        region_size,
        projection,
        height,
        width,
        center_fraction=center_fraction,
    )
    pos_base = pos_base.to(target.device)
    neg_base = neg_base.to(target.device)
    positive_mask = target_mask & pos_base.view(1, 1, 1, height, width)
    if projection == "mean":
        negative_mask = positive_mask
    else:
        negative_mask = target_mask & neg_base.view(
            1, 1, 1, height, width
        )
    target_proj, pos_count, neg_count, valid = _masked_projection(
        target, positive_mask, negative_mask, region_size, projection
    )
    if projection == "mean":
        counts = pos_count
    else:
        counts = torch.minimum(pos_count, neg_count)
    # The helper only tests counts > 0; the actual normalising counts are
    # applied below.
    valid_counts = valid.to(dtype=target.dtype)
    component_projections = []
    component_projections_var = []
    for s in range(component_means.shape[0]):
        mean_s = component_means[s].float()
        logvar_s = component_logvars[s].float()
        projection_s, pos_count_s, neg_count_s, valid_s = (
            _masked_projection(
                mean_s,
                positive_mask,
                negative_mask,
                region_size,
                projection,
            )
        )
        sigma = torch.exp(0.5 * logvar_s)
        if projection == "mean":
            var_sum = regional_mean(
                torch.exp(logvar_s), positive_mask, region_size
            )[0]
            var_s = var_sum / pos_count_s.clamp_min(1.0)
            if rho is not None and float(rho) > 0.0:
                sigma_mean = regional_mean(
                    sigma, positive_mask, region_size
                )[0]
                var_s = (
                    (1.0 - float(rho)) * var_s
                    + float(rho) * sigma_mean.pow(2)
                )
        else:
            var_pos = regional_mean(
                torch.exp(logvar_s), positive_mask, region_size
            )[0] / pos_count_s.clamp_min(1.0)
            var_neg = regional_mean(
                torch.exp(logvar_s), negative_mask, region_size
            )[0] / neg_count_s.clamp_min(1.0)
            var_s = var_pos + var_neg
            if rho is not None and float(rho) > 0.0:
                sigma_pos = regional_mean(
                    sigma, positive_mask, region_size
                )[0]
                sigma_neg = regional_mean(
                    sigma, negative_mask, region_size
                )[0]
                var_s = (
                    (1.0 - float(rho)) * var_s
                    + float(rho) * (sigma_pos - sigma_neg).pow(2)
                )
        component_projections.append(projection_s)
        component_projections_var.append(var_s)
    # A2 is expected to have one component; C models never pass rho.
    return (
        target_proj,
        torch.stack(component_projections, dim=0),
        torch.stack(component_projections_var, dim=0),
        valid_counts,
    )
