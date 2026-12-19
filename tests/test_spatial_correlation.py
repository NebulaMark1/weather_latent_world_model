from __future__ import annotations

import math

import torch

from sevir_hwlm.evaluation.spatial_correlation import (
    FiniteGaussianField,
)
from sevir_hwlm.evaluation.spatial_projection import (
    projection_variance_terms,
)
from sevir_hwlm.metrics.projections import projection_moments


def test_finite_gaussian_field_marginal_and_correlation() -> None:
    height = width = 64
    length = 6.0
    field = FiniteGaussianField(
        height,
        width,
        length,
        device=torch.device("cpu"),
        dtype=torch.float64,
    )
    assert torch.allclose(
        field.c_y.diag(),
        torch.ones(height, dtype=torch.float64),
        atol=1e-10,
    )
    assert torch.allclose(
        field.c_x.diag(),
        torch.ones(width, dtype=torch.float64),
        atol=1e-10,
    )
    middle = height // 2
    offset = 3
    empirical = field.c_y[middle, middle + offset].item()
    expected = math.exp(-(offset * offset) / (2.0 * length * length))
    assert abs(empirical - expected) < 1e-6

    torch.manual_seed(0)
    white = torch.randn(10000, height, width, dtype=torch.float64)
    samples = field.sample(white)
    pixel_var = samples.var(dim=0, unbiased=False)
    assert torch.allclose(
        pixel_var,
        torch.ones_like(pixel_var),
        atol=0.1,
        rtol=0.0,
    )


def test_finite_block_quadratic_form_matches_mc() -> None:
    height = width = 16
    field = FiniteGaussianField(
        height,
        width,
        5.0,
        device=torch.device("cpu"),
        dtype=torch.float64,
    )
    torch.manual_seed(1)
    values = torch.zeros(1, height, width, dtype=torch.float64)
    values[0, :8, :8] = torch.randn(8, 8, dtype=torch.float64)
    analytic = field.block_quadratic_form(values, 8)[0].sum().item()
    n_samples = 20000
    white = torch.randn(n_samples, height, width, dtype=torch.float64)
    samples = field.sample(white)
    projections = (samples * values[0]).sum(dim=(-2, -1))
    mc = float(projections.var(unbiased=False).item())
    assert abs(mc - analytic) / analytic < 0.05


def test_finite_projection_terms_match_global_and_mc() -> None:
    torch.manual_seed(2)
    b, t, c, h, w = 1, 2, 1, 16, 16
    s = 3
    target_mask = torch.ones(b, t, c, h, w, dtype=torch.bool)
    logvars = torch.randn(s, b, t, c, h, w) - 2.0
    means = torch.randn(s, b, t, c, h, w)
    field = FiniteGaussianField(
        h, w, 4.0, device=torch.device("cpu"), dtype=torch.float32
    )
    terms = projection_variance_terms(
        target_mask,
        logvars,
        4,
        "left_minus_right",
        finite_fields=[field],
    )
    _, _, v0, _ = projection_moments(
        torch.zeros(b, t, c, h, w),
        target_mask,
        means,
        logvars,
        4,
        "left_minus_right",
        rho=0.0,
    )
    _, _, v1, _ = projection_moments(
        torch.zeros(b, t, c, h, w),
        target_mask,
        means,
        logvars,
        4,
        "left_minus_right",
        rho=1.0,
    )
    assert torch.allclose(terms["v0"], v0, atol=1e-5, rtol=1e-4)
    assert torch.allclose(
        terms["v1_global"], v1, atol=1e-5, rtol=1e-4
    )
    finite = terms["v1_finite"][0]
    # The finite kernel covariance must be positive semidefinite.
    assert torch.all(finite >= -1e-6)


def test_finite_projection_terms_mask_and_missing_lead() -> None:
    torch.manual_seed(3)
    b, t, c, h, w = 1, 2, 1, 16, 16
    s = 2
    target_mask = torch.ones(b, t, c, h, w, dtype=torch.bool)
    target_mask[:, 1, :, :, :] = False
    target_mask[..., 0, 0] = False
    logvars = torch.randn(s, b, t, c, h, w) - 2.0
    field = FiniteGaussianField(
        h, w, 4.0, device=torch.device("cpu"), dtype=torch.float32
    )
    terms = projection_variance_terms(
        target_mask,
        logvars,
        4,
        "center_minus_surround",
        finite_fields=[field],
    )
    assert not bool(terms["valid"][:, 1].any())
    assert torch.isfinite(terms["v0"]).all()
    assert torch.isfinite(terms["v1_global"]).all()
    assert torch.isfinite(terms["v1_finite"]).all()
