"""Uncertainty diagnostic helpers."""

from __future__ import annotations

import torch

from ..models.gaussian import clamp_logvar


def variance_from_logvar(logvar: torch.Tensor) -> torch.Tensor:
    return torch.exp(clamp_logvar(logvar.float()))


def global_covariance_diagonal(
    loadings: torch.Tensor,
    global_logvar: torch.Tensor,
) -> torch.Tensor:
    """Diagonal variance contribution of ``B g`` for each local element.

    ``loadings`` is ``[B, C, H, W, K]`` and ``global_logvar`` is ``[B, K]``.
    The returned tensor is ``[B, C, H, W]`` = sum_k B_k^2 var(g_k).
    """
    if loadings.ndim != 5:
        raise ValueError("loadings must be [B, C, H, W, K]")
    if global_logvar.ndim != 2 or global_logvar.shape[0] != loadings.shape[0]:
        raise ValueError("global_logvar must be [B, K]")
    if global_logvar.shape[1] != loadings.shape[-1]:
        raise ValueError("global_logvar K differs from loading K")
    global_var = torch.exp(clamp_logvar(global_logvar.float())).unsqueeze(1).unsqueeze(1).unsqueeze(1)
    return (loadings.float().pow(2) * global_var).sum(dim=-1)


def loading_rms(loadings: torch.Tensor) -> torch.Tensor:
    """Per-local-element RMS loading norm over K; returns ``[B, C, H, W]``."""
    if loadings.ndim != 5:
        raise ValueError("loadings must be [B, C, H, W, K]")
    return loadings.float().pow(2).mean(dim=-1).sqrt()
