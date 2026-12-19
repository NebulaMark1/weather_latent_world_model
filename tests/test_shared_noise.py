from __future__ import annotations

import math

import torch

from sevir_hwlm.evaluation.shared_noise import (
    combine_decoder_noise,
    draw_shared_noise,
    make_noise_generator,
)
from sevir_hwlm.metrics.probabilistic import (
    gaussian_mixture_crps,
    regional_analytic_mixture_metrics,
    regional_gaussian_mixture_moments,
    regional_mean,
)
from sevir_hwlm.metrics.projections import (
    projection_base_masks,
    projection_moments,
)


def test_shared_noise_rho0_matches_existing_mixture_metrics() -> None:
    torch.manual_seed(0)
    target = torch.randn(1, 2, 1, 8, 8)
    means = torch.randn(3, 1, 2, 1, 8, 8)
    logvars = torch.randn_like(means) - 1.0
    mask = torch.ones_like(target, dtype=torch.bool)
    base = regional_analytic_mixture_metrics(
        target, means, logvars, mask, 2
    )
    rho0 = regional_analytic_mixture_metrics(
        target, means, logvars, mask, 2, rho=0.0
    )
    for key in (
        "analytic_nll",
        "analytic_crps",
        "analytic_coverage_0.5",
        "analytic_coverage_0.9",
        "analytic_interval_width_0.5",
        "analytic_interval_width_0.9",
        "analytic_predictive_variance",
        "analytic_squared_error",
        "pit_hist",
    ):
        assert torch.allclose(
            torch.as_tensor(base[key], dtype=torch.float64),
            torch.as_tensor(rho0[key], dtype=torch.float64),
            atol=1e-6,
        )


def test_shared_noise_preserves_pixel_marginal_variance() -> None:
    torch.manual_seed(1)
    means = torch.randn(3, 1, 1, 1, 4, 4)
    logvars = torch.randn_like(means) - 1.0
    mask = torch.ones(1, 1, 1, 4, 4, dtype=torch.bool)
    reference = regional_gaussian_mixture_moments(
        means, logvars, mask, 1, return_components=True
    )
    sigma2 = torch.exp(logvars)
    assert torch.allclose(
        reference["component_vars"], sigma2, atol=1e-6, rtol=1e-5
    )
    for rho in (0.0, 0.1, 0.5, 1.0):
        moments = regional_gaussian_mixture_moments(
            means,
            logvars,
            mask,
            1,
            return_components=True,
            rho=rho,
        )
        assert torch.allclose(
            moments["component_vars"], sigma2, atol=1e-6, rtol=1e-5
        )
        assert torch.allclose(
            moments["total_variance"],
            reference["total_variance"],
            atol=1e-6,
            rtol=1e-5,
        )


def test_shared_noise_projection_variance_matches_mixture_mc() -> None:
    torch.manual_seed(2)
    s, b, t, c, h, w = 2, 1, 1, 1, 8, 8
    target = torch.zeros(b, t, c, h, w)
    mask = torch.ones_like(target, dtype=torch.bool)
    means = torch.randn(s, b, t, c, h, w)
    logvars = torch.randn_like(means) - 2.0
    rho = 0.25
    _, component_proj, component_var, _ = projection_moments(
        target,
        mask,
        means,
        logvars,
        8,
        "left_minus_right",
        rho=rho,
    )
    analytic_total = (
        component_var.mean(dim=0)
        + component_proj.var(dim=0, unbiased=False)
    ).reshape(-1)[0]
    n_samples = 20000
    sigma = torch.exp(0.5 * logvars)
    component_index = torch.randint(0, s, (n_samples,))
    epsilon = torch.randn(n_samples, b, t, c, h, w)
    shared = torch.randn(n_samples, b, t, c, 1, 1)
    noise = (
        math.sqrt(1.0 - rho) * epsilon
        + math.sqrt(rho) * shared
    )
    samples = means[component_index] + sigma[component_index] * noise
    pos, neg = projection_base_masks(8, "left_minus_right", 8, 8)
    pos_mask = pos.view(1, 1, 1, 1, h, w).expand(
        n_samples, b, t, c, h, w
    )
    neg_mask = neg.view(1, 1, 1, 1, h, w).expand(
        n_samples, b, t, c, h, w
    )
    pos_mean = regional_mean(samples, pos_mask, 8)[0]
    neg_mean = regional_mean(samples, neg_mask, 8)[0]
    mc_var = (pos_mean - neg_mean).reshape(-1).var(unbiased=False)
    assert torch.allclose(
        mc_var.double(), analytic_total.double(), rtol=0.04, atol=5e-4
    )


def test_shared_noise_uses_private_rng_and_rho0_is_identity() -> None:
    torch.manual_seed(3)
    epsilon = torch.randn(2, 1, 1, 1, 1, 1)
    state_before = torch.get_rng_state().clone()
    generator = make_noise_generator(torch.device("cpu"), 123)
    shared = draw_shared_noise(
        (2, 1, 1, 1, 1),
        device=torch.device("cpu"),
        dtype=torch.float32,
        generator=generator,
    )
    _ = combine_decoder_noise(epsilon, shared, 0.25)
    state_after = torch.get_rng_state().clone()
    assert torch.equal(state_before, state_after)
    assert torch.equal(
        combine_decoder_noise(epsilon, shared, 0.0), epsilon
    )


def test_latent_rng_stream_is_identical_across_rho() -> None:
    def simulate(rho: float) -> list[torch.Tensor]:
        torch.manual_seed(5)
        generator = make_noise_generator(torch.device("cpu"), 77)
        latent_draws = []
        for _ in range(4):
            latent_draws.append(torch.randn(6))
            epsilon = torch.randn(2, 1, 1, 1, 1, 1)
            if rho > 0:
                shared = draw_shared_noise(
                    (2, 1, 1, 1, 1, 1),
                    device=torch.device("cpu"),
                    dtype=torch.float32,
                    generator=generator,
                )
                _ = combine_decoder_noise(epsilon, shared, rho)
        return latent_draws

    baseline = simulate(0.0)
    for rho in (0.001, 0.025, 0.25, 0.5):
        current = simulate(rho)
        assert all(
            torch.equal(a, b) for a, b in zip(baseline, current)
        )


def test_shared_noise_handles_masks_missing_leads_and_small_variance() -> None:
    torch.manual_seed(4)
    means = torch.randn(2, 1, 2, 1, 4, 4)
    logvars = torch.full_like(means, -30.0)
    mask = torch.ones(1, 2, 1, 4, 4, dtype=torch.bool)
    mask[:, 1, :, :, :] = False
    mask[..., 0, 0] = False
    moments = regional_gaussian_mixture_moments(
        means,
        logvars,
        mask,
        2,
        return_components=True,
        rho=0.25,
    )
    assert moments["valid_count"].shape == mask.shape[:-2] + (2, 2)
    assert moments["valid_count"][0, 1].sum().item() == 0
    assert torch.isfinite(moments["component_vars"]).all()
    assert torch.isfinite(moments["total_variance"]).all()

    target = torch.zeros_like(mask, dtype=torch.float32)
    target_region, counts = regional_mean(target, mask, 2)
    valid = counts > 0
    crps = gaussian_mixture_crps(
        target_region,
        moments["component_means"],
        moments["component_vars"],
    )
    assert torch.isfinite(crps[valid]).all()
    analytic = regional_analytic_mixture_metrics(
        target,
        means,
        logvars,
        mask,
        2,
        rho=0.25,
    )
    assert sum(analytic["n_regions"]) > 0
    assert all(
        math.isfinite(value)
        for value in analytic["analytic_crps"]
        if value is not None
    )
