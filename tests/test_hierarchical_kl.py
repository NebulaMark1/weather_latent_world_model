from __future__ import annotations

import torch

from sevir_hwlm.models.gaussian import diagonal_gaussian_kl
from sevir_hwlm.models.hierarchical import (
    hierarchical_gaussian_kl,
    hierarchical_local_expected_kl,
)


def _params(
    batch: int = 2,
    channels: int = 2,
    height: int = 2,
    width: int = 2,
    k: int = 3,
):
    torch.manual_seed(0)
    q_mu = torch.randn(batch, channels, height, width)
    p_mu = torch.randn_like(q_mu)
    q_logvar = torch.randn_like(q_mu) * 0.5
    p_logvar = torch.randn_like(q_mu) * 0.5
    q_loading = torch.randn(batch, channels, height, width, k) * 0.3
    p_loading = torch.randn_like(q_loading) * 0.3
    q_g_mu = torch.randn(batch, k)
    p_g_mu = torch.randn(batch, k)
    q_g_logvar = torch.randn(batch, k) * 0.5
    p_g_logvar = torch.randn(batch, k) * 0.5
    return (
        q_mu,
        q_logvar,
        q_loading,
        p_mu,
        p_logvar,
        p_loading,
        q_g_mu,
        q_g_logvar,
        p_g_mu,
        p_g_logvar,
    )


def test_hierarchical_kl_zero_when_all_distributions_match() -> None:
    (
        q_mu,
        q_logvar,
        q_loading,
        _,
        _,
        _,
        q_g_mu,
        q_g_logvar,
        _,
        _,
    ) = _params()
    kl = hierarchical_gaussian_kl(
        q_mu,
        q_logvar,
        q_loading,
        q_mu,
        q_logvar,
        q_loading,
        q_g_mu,
        q_g_logvar,
        q_g_mu,
        q_g_logvar,
    )
    assert torch.allclose(kl["kl_global"], torch.zeros_like(kl["kl_global"]), atol=1e-6)
    assert torch.allclose(kl["kl_local"], torch.zeros_like(kl["kl_local"]), atol=1e-6)
    assert torch.allclose(kl["kl_total"], torch.zeros_like(kl["kl_total"]), atol=1e-6)


def test_hierarchical_kl_global_and_zero_loading_limits() -> None:
    (
        q_mu,
        q_logvar,
        q_loading,
        p_mu,
        p_logvar,
        p_loading,
        q_g_mu,
        q_g_logvar,
        p_g_mu,
        p_g_logvar,
    ) = _params()
    zero = torch.zeros_like(q_loading)
    kl = hierarchical_gaussian_kl(
        q_mu,
        q_logvar,
        zero,
        p_mu,
        p_logvar,
        torch.zeros_like(p_loading),
        q_g_mu,
        q_g_logvar,
        p_g_mu,
        p_g_logvar,
    )
    expected_global = diagonal_gaussian_kl(
        q_g_mu, q_g_logvar, p_g_mu, p_g_logvar
    ).sum(dim=1)
    assert torch.allclose(kl["kl_global"], expected_global, atol=1e-6)
    expected_local = diagonal_gaussian_kl(
        q_mu, q_logvar, p_mu, p_logvar
    ).sum(dim=(1, 2, 3))
    assert torch.allclose(kl["kl_local"], expected_local, atol=1e-6)
    assert torch.allclose(kl["kl_total"], expected_global + expected_local, atol=1e-6)


def test_hierarchical_local_kl_matches_monte_carlo() -> None:
    torch.manual_seed(1)
    batch, channels, height, width, k = 1, 2, 2, 2, 3
    q_mu = torch.randn(batch, channels, height, width)
    p_mu = torch.randn_like(q_mu)
    q_logvar = torch.randn_like(q_mu) * 0.4
    p_logvar = torch.randn_like(q_mu) * 0.4
    q_loading = torch.randn(batch, channels, height, width, k) * 0.4
    p_loading = torch.randn_like(q_loading) * 0.4
    g_mu = torch.randn(batch, k)
    g_logvar = torch.randn(batch, k) * 0.3

    analytic = hierarchical_local_expected_kl(
        q_mu, q_logvar, q_loading, p_mu, p_logvar, p_loading, g_mu, g_logvar
    )
    n_samples = 100_000
    torch.manual_seed(2)
    eps = torch.randn(n_samples, k)
    g = g_mu + torch.exp(0.5 * g_logvar) * eps
    delta_mu0 = q_mu - p_mu
    delta_loading = q_loading - p_loading
    delta = delta_mu0.expand(n_samples, -1, -1, -1) + torch.einsum(
        "nchwk,nk->nchw",
        delta_loading.expand(n_samples, -1, -1, -1, -1),
        g,
    )
    q_var = torch.exp(q_logvar)
    p_var = torch.exp(p_logvar)
    local_kl = 0.5 * (
        p_logvar
        - q_logvar
        + (q_var + delta.pow(2)) * torch.exp(-p_logvar)
        - 1.0
    )
    mc = local_kl.sum(dim=(1, 2, 3)).mean()
    assert torch.isfinite(analytic).all()
    assert (analytic >= -1e-6).all()
    assert torch.allclose(analytic.squeeze(), mc, atol=1e-2)


def test_hierarchical_kl_shapes_and_gradients() -> None:
    (
        q_mu,
        q_logvar,
        q_loading,
        p_mu,
        p_logvar,
        p_loading,
        q_g_mu,
        q_g_logvar,
        p_g_mu,
        p_g_logvar,
    ) = _params(batch=2, channels=2, height=2, width=2, k=3)
    for t in (q_mu, q_logvar, q_loading, p_mu, p_logvar, p_loading, q_g_mu, q_g_logvar, p_g_mu, p_g_logvar):
        t.requires_grad_(True)
    kl = hierarchical_gaussian_kl(
        q_mu,
        q_logvar,
        q_loading,
        p_mu,
        p_logvar,
        p_loading,
        q_g_mu,
        q_g_logvar,
        p_g_mu,
        p_g_logvar,
    )
    assert kl["kl_global"].shape == (2,)
    assert kl["kl_local"].shape == (2,)
    assert kl["kl_total"].shape == (2,)
    kl["kl_total"].sum().backward()
    for name, tensor in (
        ("q_mu", q_mu),
        ("q_logvar", q_logvar),
        ("q_loading", q_loading),
        ("p_mu", p_mu),
        ("p_logvar", p_logvar),
        ("p_loading", p_loading),
        ("q_g_mu", q_g_mu),
        ("q_g_logvar", q_g_logvar),
        ("p_g_mu", p_g_mu),
        ("p_g_logvar", p_g_logvar),
    ):
        assert tensor.grad is not None, name
        assert torch.isfinite(tensor.grad).all(), name
