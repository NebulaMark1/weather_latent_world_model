"""Strict per-region variance matching for P2.3A."""

from __future__ import annotations

import torch

from .multiscale_noise import SpatialNoiseConfig


def region_variance_match(
    terms: dict[str, object],
    config: SpatialNoiseConfig,
    *,
    eps: float = 1e-12,
) -> dict[str, torch.Tensor]:
    """Compute component-wise rho matching the regional-mean conditional variance.

    The returned rho is shape-compatible with the component variance tensors
    ``[S,B,T,C,rows,cols]``.  It is determined only by predicted decoder
    variances and the region geometry; target values are not used.
    """
    v0 = terms["v0"]
    v1g = terms["v1_global"]
    v1f = terms["v1_finite"]
    if not isinstance(v0, torch.Tensor) or not isinstance(
        v1g, torch.Tensor
    ):
        raise TypeError("cached variance terms are required")
    v_spatial = float(config.independent) * v0 + float(
        config.global_shared
    ) * v1g
    if v1f is not None:
        if isinstance(v1f, torch.Tensor):
            finite_terms = list(v1f)
        else:
            finite_terms = list(v1f)  # type: ignore[arg-type]
        if len(finite_terms) != len(config.finite):
            raise ValueError("finite terms do not match config")
        for index, (_, weight) in enumerate(config.finite):
            v_spatial = v_spatial + float(weight) * finite_terms[index]
    denominator = v1g - v0
    numerator = v_spatial - v0
    safe = denominator.abs() > eps
    safe_denominator = torch.where(
        safe, denominator, torch.ones_like(denominator)
    )
    rho = torch.where(
        safe,
        numerator / safe_denominator,
        torch.zeros_like(numerator),
    )
    bad = (~safe) & (numerator.abs() > eps)
    matched = (1.0 - rho) * v0 + rho * v1g
    return {
        "v_spatial": v_spatial,
        "rho": rho,
        "safe": safe,
        "bad": bad,
        "matched_global": matched,
    }
