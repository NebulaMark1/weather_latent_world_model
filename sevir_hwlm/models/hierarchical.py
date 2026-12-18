"""Analytic KL for the conditional low-rank hierarchical Gaussian.

The global factor is ``g ~ N(mu_g, diag(var_g))`` and the local conditional
mean is ``mu_l + B g``.  The local conditional variance is shared across g
(i.e. local logvar does not depend on g); this keeps the local expected KL
analytic.  The global and local expected KL are returned separately and their
sum is the hierarchical KL for one observation step.
"""

from __future__ import annotations

import torch

from .gaussian import clamp_logvar, diagonal_gaussian_kl


def hierarchical_local_expected_kl_elements(
    q_mu_local: torch.Tensor,
    q_logvar_local: torch.Tensor,
    q_loading: torch.Tensor,
    p_mu_local: torch.Tensor,
    p_logvar_local: torch.Tensor,
    p_loading: torch.Tensor,
    q_global_mu: torch.Tensor,
    q_global_logvar: torch.Tensor,
) -> torch.Tensor:
    """Per-local-element ``E_q(g)[KL(q(z|g) || p(z|g))]``."""
    if q_mu_local.ndim != 4:
        raise ValueError("local means must be [B, C, H, W]")
    if q_loading.ndim != 5:
        raise ValueError("loadings must be [B, C, H, W, K]")
    if q_global_mu.ndim != 2:
        raise ValueError("global means must be [B, K]")
    if q_mu_local.shape != p_mu_local.shape:
        raise ValueError("local mean shapes differ")
    if q_logvar_local.shape != q_mu_local.shape:
        raise ValueError("local logvar shape differs from local mean")
    if p_logvar_local.shape != p_mu_local.shape:
        raise ValueError("prior local logvar shape differs from prior mean")
    if q_loading.shape != p_loading.shape:
        raise ValueError("loading shapes differ")
    if q_loading.shape[:4] != q_mu_local.shape:
        raise ValueError("loading local shape must match local mean")
    if q_loading.shape[-1] != q_global_mu.shape[-1]:
        raise ValueError("loading K must match global K")
    if q_global_mu.shape != q_global_logvar.shape:
        raise ValueError("global mean/logvar shapes differ")

    q_mu = q_mu_local.float()
    p_mu = p_mu_local.float()
    q_logvar = clamp_logvar(q_logvar_local.float())
    p_logvar = clamp_logvar(p_logvar_local.float())
    q_loading = q_loading.float()
    p_loading = p_loading.float()
    q_global_mu = q_global_mu.float()
    q_global_var = torch.exp(clamp_logvar(q_global_logvar.float()))

    delta_mu0 = q_mu - p_mu
    delta_loading = q_loading - p_loading
    mean_delta = delta_mu0 + torch.einsum(
        "bchwk,bk->bchw", delta_loading, q_global_mu
    )
    var_delta = torch.einsum("bchwk,bk->bchw", delta_loading.pow(2), q_global_var)
    expected_sq = mean_delta.pow(2) + var_delta
    return 0.5 * (
        p_logvar
        - q_logvar
        + (torch.exp(q_logvar) + expected_sq) * torch.exp(-p_logvar)
        - 1.0
    )


def hierarchical_local_expected_kl(
    q_mu_local: torch.Tensor,
    q_logvar_local: torch.Tensor,
    q_loading: torch.Tensor,
    p_mu_local: torch.Tensor,
    p_logvar_local: torch.Tensor,
    p_loading: torch.Tensor,
    q_global_mu: torch.Tensor,
    q_global_logvar: torch.Tensor,
) -> torch.Tensor:
    """Per-sample expected local KL summed over local latent dimensions."""
    elements = hierarchical_local_expected_kl_elements(
        q_mu_local,
        q_logvar_local,
        q_loading,
        p_mu_local,
        p_logvar_local,
        p_loading,
        q_global_mu,
        q_global_logvar,
    )
    return elements.sum(dim=(1, 2, 3))


def hierarchical_gaussian_kl(
    q_mu_local: torch.Tensor,
    q_logvar_local: torch.Tensor,
    q_loading: torch.Tensor,
    p_mu_local: torch.Tensor,
    p_logvar_local: torch.Tensor,
    p_loading: torch.Tensor,
    q_global_mu: torch.Tensor,
    q_global_logvar: torch.Tensor,
    p_global_mu: torch.Tensor,
    p_global_logvar: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Return per-sample ``kl_global``, ``kl_local`` and their sum.

    ``kl_local`` is the analytic expectation under ``q(g)``; the local
    conditional logvar must not depend on ``g``.
    """
    global_kl = diagonal_gaussian_kl(
        q_global_mu, q_global_logvar, p_global_mu, p_global_logvar
    ).sum(dim=1)
    local_kl = hierarchical_local_expected_kl(
        q_mu_local,
        q_logvar_local,
        q_loading,
        p_mu_local,
        p_logvar_local,
        p_loading,
        q_global_mu,
        q_global_logvar,
    )
    return {
        "kl_global": global_kl,
        "kl_local": local_kl,
        "kl_total": global_kl + local_kl,
    }
