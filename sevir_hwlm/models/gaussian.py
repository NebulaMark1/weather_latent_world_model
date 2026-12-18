"""Diagonal Gaussian utilities for the stochastic RSSM."""

from __future__ import annotations

import torch

LOGVAR_MIN = -10.0
LOGVAR_MAX = 5.0


def clamp_logvar(
    logvar: torch.Tensor,
    min_val: float = LOGVAR_MIN,
    max_val: float = LOGVAR_MAX,
) -> torch.Tensor:
    return logvar.clamp(min=float(min_val), max=float(max_val))


def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """Sample ``mu + sigma * eps`` with ``sigma = exp(0.5 * logvar)``."""
    logvar = clamp_logvar(logvar)
    return mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)


def diagonal_gaussian_kl(
    q_mu: torch.Tensor,
    q_logvar: torch.Tensor,
    p_mu: torch.Tensor,
    p_logvar: torch.Tensor,
) -> torch.Tensor:
    """Elementwise KL(q || p) for two diagonal Gaussians.

    Inputs are usually shaped ``[B, C, H, W]``.  The returned tensor has the
    same shape; the caller performs the sum/mean reduction.
    """
    if q_mu.shape != p_mu.shape or q_logvar.shape != p_logvar.shape:
        raise ValueError("diagonal_gaussian_kl requires matching shapes")
    q_mu = q_mu.float()
    q_logvar = clamp_logvar(q_logvar.float())
    p_mu = p_mu.float()
    p_logvar = clamp_logvar(p_logvar.float())
    return 0.5 * (
        p_logvar
        - q_logvar
        + torch.exp(q_logvar - p_logvar)
        + (q_mu - p_mu).pow(2) * torch.exp(-p_logvar)
        - 1.0
    )
