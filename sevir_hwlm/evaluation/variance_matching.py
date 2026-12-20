"""Masked mean utilities for P2.3A variance-matching audits."""

from __future__ import annotations

import torch

from .multiscale_noise import SpatialNoiseConfig


def masked_mean(value: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Mean over valid entries, with an explicit zero fallback for empty masks."""
    valid = valid.to(dtype=value.dtype)
    return (value * valid).sum() / valid.sum().clamp_min(1.0)


def mixture_component_moments(
    terms: dict[str, object],
    config: SpatialNoiseConfig,
    latent_var: torch.Tensor,
    valid: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """MC-average component variances, then apply one common valid mask.

    ``terms`` are the cached projection-variance terms for the regional mean.
    The MC axis is reduced before masking, as required by P2.3A.
    """
    v0 = terms["v0"]
    v1_global = terms["v1_global"]
    v1_finite = terms["v1_finite"]
    if not isinstance(v0, torch.Tensor) or not isinstance(
        v1_global, torch.Tensor
    ):
        raise TypeError("term tensors are required")
    v0_mean = v0.mean(dim=0)
    v1_global_mean = v1_global.mean(dim=0)
    decoder = (
        float(config.independent) * v0_mean
        + float(config.global_shared) * v1_global_mean
    )
    if v1_finite is not None:
        if isinstance(v1_finite, torch.Tensor):
            finite_terms = list(v1_finite)
        else:
            finite_terms = list(v1_finite)  # type: ignore[arg-type]
        if len(finite_terms) != len(config.finite):
            raise ValueError("finite terms do not match config")
        for index, (_, weight) in enumerate(config.finite):
            decoder = decoder + float(weight) * finite_terms[index].mean(dim=0)
    total = decoder + latent_var
    return {
        "v0_mean": v0_mean,
        "v1_global_mean": v1_global_mean,
        "decoder": decoder,
        "latent_var": latent_var,
        "total": total,
        "decoder_masked": masked_mean(decoder, valid),
        "latent_masked": masked_mean(latent_var, valid),
        "total_masked": masked_mean(total, valid),
        "valid_count": valid.sum(),
    }


def matched_global_rho(
    mean_v0: float,
    mean_v1_global: float,
    mean_target_pvar: float,
    mean_latent: float,
) -> float:
    """Solve the global-rho variance match without clamping."""
    denominator = mean_v1_global - mean_v0
    if abs(denominator) <= 1e-15:
        raise ValueError("global shared variance equals independent variance")
    return (
        mean_target_pvar - mean_v0 - mean_latent
    ) / denominator
