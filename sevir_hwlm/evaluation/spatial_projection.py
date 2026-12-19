"""Analytic projection-variance terms for correlated decoder noise."""

from __future__ import annotations

from typing import Sequence

import torch

from sevir_hwlm.metrics.probabilistic import regional_mean
from sevir_hwlm.metrics.projections import projection_base_masks
from sevir_hwlm.models.gaussian import clamp_logvar

from .spatial_correlation import FiniteGaussianField


def projection_variance_terms(
    target_mask: torch.Tensor,
    component_logvars: torch.Tensor,
    scale: int,
    projection: str,
    *,
    center_fraction: float = 0.5,
    finite_fields: Sequence[FiniteGaussianField] | None = None,
) -> dict[str, torch.Tensor | list | None]:
    """Compute V0, global-shared V1, and finite-kernel V1 per mixture comp.

    ``target_mask`` is ``[B,T,C,H,W]`` and component log-variances are
    ``[S,B,T,C,H,W]``.  The returned tensors have shape
    ``[S,B,T,C,H//scale,W//scale]`` (except ``valid``).
    """
    if target_mask.ndim != 5:
        raise ValueError("target_mask must be [B,T,C,H,W]")
    if component_logvars.ndim != 6 or component_logvars.shape[1:] != target_mask.shape:
        raise ValueError("component_logvars must be [S,*target_mask.shape]")
    if component_logvars.shape[0] <= 0:
        raise ValueError("mixture must contain at least one component")
    height, width = target_mask.shape[-2:]
    if scale <= 0 or height % scale or width % scale:
        raise ValueError("scale must divide target spatial size")
    device = target_mask.device
    bsize, n_leads, channels = target_mask.shape[:3]
    ones = torch.ones_like(target_mask, dtype=torch.float32)
    pos_base, neg_base = projection_base_masks(
        scale,
        projection,
        height,
        width,
        center_fraction=center_fraction,
    )
    pos_base = pos_base.to(device)
    neg_base = neg_base.to(device)
    if projection == "mean":
        pos_mask = target_mask
        neg_mask = target_mask
        pos_counts = regional_mean(ones, pos_mask, scale)[1]
        valid = pos_counts > 0
        counts_pos = pos_counts
        counts_neg = pos_counts
        safe_pos = pos_counts.clamp_min(1.0)
        weights = pos_mask.float() / safe_pos.repeat_interleave(
            scale, dim=-2
        ).repeat_interleave(scale, dim=-1)
        weights = weights * valid.repeat_interleave(
            scale, dim=-2
        ).repeat_interleave(scale, dim=-1)
    else:
        pos_mask = target_mask & pos_base.view(
            1, 1, 1, height, width
        )
        neg_mask = target_mask & neg_base.view(
            1, 1, 1, height, width
        )
        pos_counts = regional_mean(ones, pos_mask, scale)[1]
        neg_counts = regional_mean(ones, neg_mask, scale)[1]
        valid = (pos_counts > 0) & (neg_counts > 0)
        counts_pos = pos_counts
        counts_neg = neg_counts
        pos_weights = pos_mask.float() / pos_counts.clamp_min(1.0).repeat_interleave(
            scale, dim=-2
        ).repeat_interleave(scale, dim=-1)
        neg_weights = neg_mask.float() / neg_counts.clamp_min(1.0).repeat_interleave(
            scale, dim=-2
        ).repeat_interleave(scale, dim=-1)
        valid_pixels = valid.repeat_interleave(
            scale, dim=-2
        ).repeat_interleave(scale, dim=-1)
        weights = (pos_weights - neg_weights) * valid_pixels

    sigma = torch.exp(
        0.5 * clamp_logvar(component_logvars.float())
    )
    weights_expanded = weights.unsqueeze(0)
    values = weights_expanded * sigma
    n_components = values.shape[0]
    rows = height // scale
    cols = width // scale
    flat = values.reshape(
        n_components * bsize * n_leads * channels, height, width
    )
    blocks = flat.reshape(
        flat.shape[0], rows, scale, cols, scale
    ).permute(0, 1, 3, 2, 4)
    v0 = (blocks * blocks).sum(dim=(-2, -1))
    v1_global = blocks.sum(dim=(-2, -1)).pow(2)
    finite = []
    for field in finite_fields or []:
        finite.append(field.block_quadratic_form(flat, scale))
    shape = (n_components, bsize, n_leads, channels, rows, cols)
    result: dict[str, torch.Tensor | list] = {
        "v0": v0.reshape(shape),
        "v1_global": v1_global.reshape(shape),
        "valid": valid,
        "counts_pos": counts_pos,
        "counts_neg": counts_neg,
    }
    if finite:
        result["v1_finite"] = torch.stack(
            [value.reshape(shape) for value in finite], dim=0
        )
    else:
        result["v1_finite"] = None
    return result
