from __future__ import annotations

import torch

from sevir_hwlm.models.gaussian import (
    clamp_logvar,
    diagonal_gaussian_kl,
    reparameterize,
)


def test_diagonal_kl_is_zero_when_distributions_match() -> None:
    mu = torch.randn(2, 4, 5, 5)
    logvar = torch.randn(2, 4, 5, 5)
    kl = diagonal_gaussian_kl(mu, logvar, mu, logvar)
    assert torch.allclose(kl, torch.zeros_like(kl), atol=1e-6)


def test_diagonal_kl_nonnegative_and_finite() -> None:
    torch.manual_seed(0)
    q_mu = torch.randn(2, 4, 5, 5)
    p_mu = torch.randn(2, 4, 5, 5)
    q_logvar = torch.randn(2, 4, 5, 5) * 4
    p_logvar = torch.randn(2, 4, 5, 5) * 4
    kl = diagonal_gaussian_kl(q_mu, q_logvar, p_mu, p_logvar)
    assert torch.isfinite(kl).all()
    assert (kl >= -1e-6).all()


def test_reparameterize_seed_and_shape() -> None:
    mu = torch.zeros(2, 3, 4, 4)
    logvar = torch.zeros(2, 3, 4, 4)
    torch.manual_seed(1)
    a = reparameterize(mu, logvar)
    torch.manual_seed(1)
    b = reparameterize(mu, logvar)
    assert a.shape == mu.shape
    assert torch.equal(a, b)
    assert torch.isfinite(a).all()


def test_clamp_logvar() -> None:
    x = torch.tensor([-100.0, 0.0, 100.0])
    y = clamp_logvar(x)
    assert y.tolist() == [-10.0, 0.0, 5.0]
