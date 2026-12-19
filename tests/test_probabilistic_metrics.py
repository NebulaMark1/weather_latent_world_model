from __future__ import annotations

import math

import torch

from sevir_hwlm.metrics.probabilistic import (
    energy_score_per_frame,
    ensemble_coverage_membership,
    ensemble_crps,
    gaussian_crps,
    gaussian_mixture_cdf,
    gaussian_mixture_crps,
    gaussian_mixture_crps_u_statistic,
    gaussian_mixture_nll,
    gaussian_mixture_quantiles,
    mixture_gaussian_nll,
    mixture_variance_decomposition,
    pearson_from_sums,
    regional_analytic_mixture_metrics,
    regional_analytic_shared_noise_metrics,
    regional_gaussian_mixture_moments,
    regional_mean,
    regional_mixture_metrics,
    regional_sample_means,
    regional_shared_noise_variance,
    shuffle_ensemble_spatially,
    variogram_pair_counts,
    variogram_score,
)


def test_gaussian_crps_known_values() -> None:
    target = torch.tensor([0.0, 1.0, 1.0])
    mean = torch.zeros(3)
    logvar = torch.tensor([0.0, -20.0, 0.0])
    crps = gaussian_crps(target, mean, logvar)
    expected_at_zero = 2.0 / math.sqrt(2.0 * math.pi) - 1.0 / math.sqrt(math.pi)
    assert torch.isclose(crps[0], torch.tensor(expected_at_zero), atol=1e-6)
    assert abs(crps[1].item() - 1.0) < 1e-2
    assert crps[2].item() > 0
    assert torch.isfinite(crps).all()


def test_pearson_from_sums() -> None:
    # y = 2x for x in {0, 1, 2}: perfect correlation.
    assert pearson_from_sums(3, 3.0, 6.0, 5.0, 20.0, 10.0) == 1.0
    assert pearson_from_sums(1, 0.0, 0.0, 0.0, 0.0, 0.0) is None
    assert pearson_from_sums(2, 2.0, 2.0, 2.0, 2.0, 2.0) is None


def test_energy_score_per_frame() -> None:
    target = torch.tensor([[[0.0, 1.0]]])
    mask = torch.ones_like(target, dtype=torch.bool)
    equal = target.unsqueeze(0)
    assert torch.isclose(
        energy_score_per_frame(target, equal, mask, p=2.0), torch.zeros(1, 1)
    )
    constant = torch.zeros_like(equal)
    es = energy_score_per_frame(target, constant, mask, p=2.0)
    # E||c-y||^2 = 1, variance term is zero.
    assert torch.isclose(es, torch.tensor([[1.0]]))
    samples = torch.stack(
        [torch.zeros_like(target), torch.ones_like(target)], dim=0
    )
    es2 = energy_score_per_frame(target, samples, mask, p=2.0)
    # First term 1; sample variance of the two fields = 0.5.
    assert torch.isclose(es2, torch.tensor([[0.5]]))
    mask[0, 0, 0] = False
    es3 = energy_score_per_frame(target, samples, mask, p=2.0)
    # Remaining pixel is target=1, samples 0/1: MSE term 0.5, variance term 0.25.
    assert torch.isclose(es3, torch.tensor([[0.25]]))


def test_energy_score_p1_discriminates_ensemble_joint_distribution() -> None:
    target = torch.zeros(1, 1, 2)
    mask = torch.ones_like(target, dtype=torch.bool)
    ensemble_a = torch.tensor([[[[1.0, 0.0]]], [[[-1.0, 0.0]]]])
    ensemble_b = torch.tensor([[[[1.0, 1.0]]], [[[-1.0, -1.0]]]])
    score_a = energy_score_per_frame(target, ensemble_a, mask, p=1.0)
    score_b = energy_score_per_frame(target, ensemble_b, mask, p=1.0)
    # Both ensembles have zero mean, but different joint spatial distributions.
    assert torch.isclose(score_a, torch.tensor([[0.5]]))
    assert torch.isclose(score_b, torch.tensor([[2.0**0.5 / 2.0]]))
    assert not torch.isclose(score_a, score_b)
    # p=2 degenerates to the squared error of the mean for both ensembles.
    degenerate_a = energy_score_per_frame(target, ensemble_a, mask, p=2.0)
    degenerate_b = energy_score_per_frame(target, ensemble_b, mask, p=2.0)
    assert torch.isclose(degenerate_a, torch.zeros(1, 1))
    assert torch.isclose(degenerate_b, torch.zeros(1, 1))


def test_energy_score_p1_mask_and_downsampling() -> None:
    target = torch.tensor([[[1.0, 999.0, 2.0, -999.0]]])
    mask = torch.tensor([[[True, False, True, False]]])
    samples = torch.tensor(
        [[[[1.5, 0.0, 2.5, 0.0]]], [[[0.5, 0.0, 1.5, 0.0]]]]
    )
    full = energy_score_per_frame(target, samples, mask, p=1.0)
    # Invalid pixels must not affect the score.
    target_changed = target.clone()
    target_changed[0, 0, 1] = -5.0
    target_changed[0, 0, 3] = 5.0
    samples_changed = samples.clone()
    samples_changed[:, :, :, 1] = 7.0
    samples_changed[:, :, :, 3] = -7.0
    full_changed = energy_score_per_frame(
        target_changed, samples_changed, mask, p=1.0
    )
    assert torch.isclose(full, full_changed)
    one_pixel = energy_score_per_frame(
        target, samples, mask, p=1.0, max_pixels=1
    )
    assert torch.isfinite(one_pixel).all()
    assert torch.isclose(one_pixel, torch.tensor([[0.25]]))


def test_ensemble_crps_single_and_small_ensemble() -> None:
    target = torch.tensor([1.0])
    assert torch.isclose(
        ensemble_crps(target, torch.tensor([[0.0]])), torch.tensor([1.0])
    )
    two = ensemble_crps(target, torch.tensor([[0.0], [2.0]]))
    assert torch.isclose(two, torch.tensor([0.5]))
    three = ensemble_crps(target, torch.tensor([[0.0], [0.0], [2.0]]))
    assert torch.isclose(three, torch.tensor([5.0 / 9.0]))


def test_spatial_ensemble_shuffle_preserves_pixel_marginals() -> None:
    torch.manual_seed(0)
    samples = torch.randn(6, 1, 1, 1, 4, 4)
    target = torch.randn(1, 1, 1, 4, 4)
    generator = torch.Generator().manual_seed(7)
    shuffled = shuffle_ensemble_spatially(samples, generator)
    assert torch.allclose(samples.mean(dim=0), shuffled.mean(dim=0), atol=1e-6)
    assert torch.allclose(
        ensemble_crps(target, samples),
        ensemble_crps(target, shuffled),
        atol=1e-6,
    )

    # A constant per-member field has strongly correlated regional means.
    # Per-pixel member shuffling should reduce the regional variance.
    members = torch.arange(8, dtype=torch.float32)
    constant = members.view(8, 1, 1, 1, 1, 1).expand(8, 1, 1, 1, 4, 4)
    mask = torch.ones(1, 1, 1, 4, 4, dtype=torch.bool)
    original_means = regional_sample_means(constant, mask, 4)
    shuffled_means = regional_sample_means(
        shuffle_ensemble_spatially(
            constant, torch.Generator().manual_seed(8)
        ),
        mask,
        4,
    )
    original_variance = original_means.var(dim=0, unbiased=False).item()
    shuffled_variance = shuffled_means.var(dim=0, unbiased=False).item()
    assert shuffled_variance < original_variance


def test_mixture_gaussian_nll_matches_single_component() -> None:
    target = torch.tensor([1.0])
    means = torch.tensor([[0.0], [0.0], [0.0]])
    logvars = torch.zeros_like(means)
    nll = mixture_gaussian_nll(target, means, logvars)
    assert torch.isclose(nll, torch.tensor([0.5]))
    single = mixture_gaussian_nll(target, means[:1], logvars[:1])
    assert torch.isclose(single, torch.tensor([0.5]))
    assert torch.isfinite(nll).all()


def test_gaussian_mixture_crps_matches_gaussian_and_numeric() -> None:
    target = torch.tensor([0.4])
    mean = torch.tensor([[0.1]])
    logvar = torch.tensor([[0.3]])
    analytic = gaussian_mixture_crps(
        target, mean, torch.exp(logvar)
    )
    gaussian = gaussian_crps(target, mean[0], logvar[0])
    assert torch.isclose(analytic, gaussian.double(), atol=1e-6)

    target = torch.tensor([0.3])
    means = torch.tensor([[-1.0], [2.0]])
    variances = torch.tensor([[0.5], [1.0]])
    analytic = gaussian_mixture_crps(target, means, variances)
    grid = torch.linspace(-20.0, 20.0, 40001, dtype=torch.float64)
    weights = torch.tensor([0.5, 0.5], dtype=torch.float64)
    sigma = variances.squeeze(-1).sqrt()
    means_flat = means.squeeze(-1)
    cdf = (
        weights[:, None]
        * torch.special.ndtr(
            (grid[None, :] - means_flat[:, None]) / sigma[:, None]
        )
    ).sum(dim=0)
    indicator = (grid >= target.item()).double()
    numeric = torch.trapz((cdf - indicator).pow(2), grid)
    assert torch.isclose(analytic, numeric.reshape_as(analytic), atol=1e-3)


def test_u_statistic_crps_component_properties_and_gradients() -> None:
    target = torch.tensor([0.4, -0.2])
    means = torch.tensor([[0.1, 0.2], [0.1, 0.2]], requires_grad=True)
    variances = torch.tensor([[0.3, 0.5], [0.3, 0.5]], requires_grad=True)
    u_stat = gaussian_mixture_crps_u_statistic(
        target, means, variances
    )
    finite = gaussian_mixture_crps(target, means, variances)
    assert torch.allclose(u_stat.double(), finite, atol=1e-6)
    (u_stat.sum() + finite.sum()).backward()
    assert means.grad is not None and torch.isfinite(means.grad).all()
    assert variances.grad is not None and torch.isfinite(variances.grad).all()
    assert means.grad.abs().sum() > 0
    try:
        gaussian_mixture_crps_u_statistic(
            target, means[:1], variances[:1]
        )
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("U-statistic CRPS must reject S=1")


def test_u_statistic_crps_dispersion_synthetic() -> None:
    torch.manual_seed(0)
    target = torch.randn(4096)
    base = torch.randn(4, target.shape[0])
    decoder_var = 0.01
    grid = torch.linspace(0.0, 1.2, 25)
    for count in (2, 4):
        finite_values = []
        u_values = []
        for sigma in grid:
            means = sigma * base[:count]
            variances = torch.full_like(means, decoder_var)
            finite_values.append(
                float(gaussian_mixture_crps(target, means, variances).mean())
            )
            u_values.append(
                float(
                    gaussian_mixture_crps_u_statistic(
                        target, means, variances
                    ).mean()
                )
            )
        finite_best = float(grid[torch.tensor(finite_values).argmin()])
        u_best = float(grid[torch.tensor(u_values).argmin()])
        assert u_best > finite_best
        assert 0.8 <= u_best <= 1.2


def test_gaussian_mixture_nll_matches_gaussian() -> None:
    target = torch.tensor([1.0])
    mean = torch.tensor([[0.0]])
    logvar = torch.tensor([[0.0]])
    nll = gaussian_mixture_nll(target, mean, torch.exp(logvar))
    expected = (
        0.5 * (logvar + (target - mean).pow(2) * torch.exp(-logvar))
    ).double()
    assert torch.allclose(nll.reshape_as(expected), expected)


def test_gaussian_mixture_cdf_and_quantiles() -> None:
    means = torch.tensor([[-1.0], [1.0]])
    variances = torch.ones_like(means)
    at_zero = gaussian_mixture_cdf(torch.tensor([0.0]), means, variances)
    assert torch.isclose(at_zero, torch.tensor([0.5], dtype=torch.float64))
    quantiles = gaussian_mixture_quantiles(
        means, variances, [0.5, 0.9]
    )
    assert torch.isclose(
        quantiles[0], torch.tensor([0.0], dtype=torch.float64), atol=1e-5
    )
    at_q90 = gaussian_mixture_cdf(quantiles[1], means, variances)
    assert torch.isclose(
        at_q90, torch.tensor([0.9], dtype=torch.float64), atol=1e-4
    )

    mean = torch.tensor([[0.0]])
    var = torch.tensor([[1.0]])
    single = gaussian_mixture_quantiles(mean, var, [0.9])[0]
    expected = torch.special.ndtri(torch.tensor(0.9, dtype=torch.float64))
    assert torch.isclose(single, expected.reshape_as(single), atol=1e-4)


def test_mixture_variance_decomposition() -> None:
    means = torch.tensor([[[[0.0, 0.0]]], [[[2.0, 4.0]]]])
    logvars = torch.zeros_like(means)
    out = mixture_variance_decomposition(means, logvars)
    # Component means are 0 and 2 (first pixel), 0 and 4 (second pixel);
    # decoder variance is 1 everywhere.
    assert torch.allclose(out["mixture_mean"], torch.tensor([[[1.0, 2.0]]]))
    assert torch.allclose(out["latent_variance"], torch.tensor([[[1.0, 4.0]]]))
    assert torch.allclose(out["decoder_variance"], torch.tensor([[[1.0, 1.0]]]))
    assert torch.allclose(out["total_variance"], torch.tensor([[[2.0, 5.0]]]))


def test_regional_variance_decomposition_and_masked_means() -> None:
    # S=2, one channel, 2x2 field; region_size=2 pools the whole field.
    means = torch.stack(
        [
            torch.zeros(1, 1, 1, 2, 2),
            torch.full((1, 1, 1, 2, 2), 2.0),
        ]
    )
    logvars = torch.zeros_like(means)
    mask = torch.ones(1, 1, 1, 2, 2, dtype=torch.bool)
    mask[..., 0, 0] = False
    out = regional_gaussian_mixture_moments(means, logvars, mask, 2)
    assert torch.allclose(out["valid_count"], torch.tensor([[[3.0]]]))
    # Region mean of component means: 0 and 2 -> mixture mean 1.
    assert torch.allclose(out["mixture_mean"], torch.tensor([[[1.0]]]))
    assert torch.allclose(out["latent_variance"], torch.tensor([[[1.0]]]))
    # Sum of 3 unit decoder variances / N_R^2 = 3/9.
    assert torch.allclose(out["decoder_variance"], torch.tensor([[[1.0 / 3.0]]]))
    assert torch.allclose(out["total_variance"], torch.tensor([[[4.0 / 3.0]]]))
    assert torch.allclose(out["latent_fraction"], torch.tensor([[[0.75]]]))

    target = torch.ones(1, 1, 1, 2, 2)
    target_mean, counts = regional_mean(target, mask, 2)
    assert torch.allclose(target_mean, torch.tensor([[[1.0]]]))
    assert torch.allclose(counts, torch.tensor([[[3.0]]]))

    samples = torch.stack(
        [torch.zeros(1, 1, 1, 2, 2), torch.full((1, 1, 1, 2, 2), 2.0)]
    )
    sample_means = regional_sample_means(samples, mask, 2)
    assert torch.allclose(
        sample_means, torch.tensor([0.0, 2.0]).view(2, 1, 1, 1, 1, 1)
    )


def test_regional_mixture_metrics_aggregate_over_tiles() -> None:
    target = torch.ones(1, 1, 1, 2, 2)
    mask = torch.ones_like(target, dtype=torch.bool)
    component_means = torch.zeros(2, 1, 1, 1, 2, 2)
    component_logvars = torch.zeros_like(component_means)
    sample_fields = torch.zeros_like(component_means)
    out = regional_mixture_metrics(
        target,
        component_means,
        component_logvars,
        sample_fields,
        mask,
        region_size=1,
    )
    assert out["n_regions"] == [4.0]
    assert out["mse"] == [4.0]
    assert out["mae"] == [4.0]
    assert out["crps"] == [4.0]
    assert out["coverage_0.5"] == [0.0]
    assert out["coverage_0.9"] == [0.0]
    assert out["interval_width_0.5"] == [0.0]
    assert out["interval_width_0.9"] == [0.0]
    assert out["latent_variance"] == [0.0]
    assert out["decoder_variance"] == [4.0]
    assert out["latent_fraction"] == [0.0]
    assert out["valid_pixels"] == [4.0]
    assert out["error_sum"] == [-4.0]
    assert out["sample_variance"] == [0.0]


def test_regional_analytic_mixture_metrics_gaussian_case() -> None:
    target = torch.ones(1, 1, 1, 2, 2)
    mask = torch.ones_like(target, dtype=torch.bool)
    component_means = torch.zeros(2, 1, 1, 1, 2, 2)
    component_logvars = torch.zeros_like(component_means)
    out = regional_analytic_mixture_metrics(
        target,
        component_means,
        component_logvars,
        mask,
        region_size=1,
    )
    assert out["n_regions"] == [4]
    # Four identical N(0,1) regions, target 1:
    # analytic NLL per region is 0.5, CRPS is the Gaussian CRPS, and PIT=0.8413.
    assert abs(out["analytic_nll"][0] - 2.0) < 1e-6
    gaussian = gaussian_crps(
        target.reshape(-1)[:1],
        torch.zeros(1),
        torch.zeros(1),
    ).item()
    assert abs(out["analytic_crps"][0] - 4.0 * gaussian) < 1e-5
    assert out["analytic_coverage_0.5"][0] == 0.0
    assert out["analytic_coverage_0.9"][0] == 4.0
    width_90 = 2.0 * torch.special.ndtri(torch.tensor(0.95)).item()
    assert abs(out["analytic_interval_width_0.9"][0] - 4.0 * width_90) < 1e-3
    assert sum(out["pit_hist"][0]) == 4.0
    assert out["pit_hist"][0][8] == 4.0


def test_ensemble_coverage_membership() -> None:
    samples = torch.tensor([[0.0], [1.0], [2.0], [3.0]])
    inside = ensemble_coverage_membership(torch.tensor([1.5]), samples, 0.5)
    outside = ensemble_coverage_membership(torch.tensor([3.5]), samples, 0.5)
    assert inside.item() is True
    assert outside.item() is False


def test_variogram_score_basic_and_mask() -> None:
    target = torch.tensor([[[0.0, 1.0], [2.0, 3.0]]])
    pairs = torch.tensor([[0, 1], [2, 3]])
    samples = target.unsqueeze(0).repeat(3, 1, 1, 1)
    same = variogram_score(target, samples, pairs)
    assert torch.isclose(same, torch.zeros_like(same), atol=1e-6)

    zero_samples = torch.zeros_like(samples)
    score = variogram_score(target, zero_samples, pairs)
    # |0-1|^0.5 = 1, |2-3|^0.5 = 1; expected zero; sum of squares = 2.
    assert torch.isclose(score, torch.tensor([2.0]))

    mask = torch.ones_like(target, dtype=torch.bool)
    mask[..., 0, 1] = False
    masked = variogram_score(target, zero_samples, pairs, mask=mask)
    assert torch.isclose(masked, torch.tensor([1.0]))


def test_variogram_score_normalize_and_finite() -> None:
    torch.manual_seed(0)
    target = torch.randn(2, 3, 1, 4, 4)
    samples = torch.randn(5, 2, 3, 1, 4, 4)
    pairs = torch.tensor([[0, 1], [2, 5], [10, 15], [0, 15]])
    score = variogram_score(target, samples, pairs, normalize=True)
    assert score.shape == (2, 3, 1)
    assert torch.isfinite(score).all()
    assert (score >= 0).all()


def test_variogram_pair_counts_excludes_invalid_pairs() -> None:
    mask = torch.ones(2, 3, 1, 2, 2, dtype=torch.bool)
    mask[0, 0, 0, 0, 0] = False
    pairs = torch.tensor([[0, 1], [2, 3], [0, 3]])
    counts = variogram_pair_counts(mask, pairs)
    assert counts.shape == (2, 3, 1)
    # First frame has pairs (0,1) and (0,3) invalid; only (2,3) remains.
    assert counts[0, 0, 0].item() == 1.0
    assert (counts[1] == 3.0).all()


def test_regional_shared_noise_variance_matches_analytic_formula() -> None:
    mean = torch.zeros(1, 1, 1, 4, 4)
    logvar = torch.zeros_like(mean)
    mask = torch.ones_like(mean, dtype=torch.bool)
    # Sigma=1 everywhere, N=4 => independent = 4/16 = 0.25;
    # shared = (4/4)^2 = 1.
    _, variance, counts = regional_shared_noise_variance(
        mean, logvar, mask, 2, rho=0.25
    )
    assert (counts == 4).all()
    assert torch.allclose(variance, torch.full_like(variance, 0.4375))
    _, independent_region, _ = regional_shared_noise_variance(
        mean, logvar, mask, 2, rho=0.0
    )
    assert torch.allclose(
        independent_region, torch.full_like(independent_region, 0.25)
    )
    _, shared_only, _ = regional_shared_noise_variance(
        mean, logvar, mask, 2, rho=1.0
    )
    assert torch.allclose(shared_only, torch.ones_like(shared_only))
    # A one-pixel region has the same marginal variance for every rho.
    for rho in (0.0, 0.1, 0.5, 1.0):
        _, pixel_variance, _ = regional_shared_noise_variance(
            mean, logvar, mask, 1, rho=rho
        )
        assert torch.allclose(pixel_variance, torch.ones_like(pixel_variance))


def test_shared_noise_analytic_rho0_matches_independent_gaussian() -> None:
    torch.manual_seed(0)
    target = torch.randn(1, 2, 1, 8, 8)
    mean = torch.randn(1, 2, 1, 8, 8)
    logvar = torch.randn(1, 2, 1, 8, 8) - 1.0
    mask = torch.ones_like(target, dtype=torch.bool)
    shared = regional_analytic_shared_noise_metrics(
        target, mean, logvar, mask, 2, 0.0
    )
    independent = regional_analytic_mixture_metrics(
        target, mean.unsqueeze(0), logvar.unsqueeze(0), mask, 2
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
            torch.as_tensor(shared[key], dtype=torch.float64),
            torch.as_tensor(independent[key], dtype=torch.float64),
            atol=1e-6,
        )


def test_shared_noise_analytic_rho1_predictive_variance_theory() -> None:
    target = torch.ones(1, 1, 1, 8, 8)
    mean = torch.zeros_like(target)
    logvar = torch.zeros_like(target)
    mask = torch.ones_like(target, dtype=torch.bool)
    out = regional_analytic_shared_noise_metrics(
        target, mean, logvar, mask, 2, 1.0
    )
    # sigma=1, N=4 => (sum sigma / N)^2 = 1 per region.
    assert out["n_regions"] == [16]
    assert abs(out["analytic_predictive_variance"][0] - 16.0) < 1e-5


def test_shared_noise_mc_region_variance_converges() -> None:
    torch.manual_seed(0)
    mean = torch.zeros(1, 1, 1, 4, 4)
    logvar = torch.linspace(-1.0, 1.0, 16).reshape(1, 1, 1, 4, 4)
    mask = torch.ones_like(mean, dtype=torch.bool)
    rho = 0.25
    _, analytic_var, _ = regional_shared_noise_variance(
        mean, logvar, mask, 2, rho
    )
    sigma = torch.exp(0.5 * logvar)
    n_members = 50000
    epsilon = torch.randn(n_members, 1, 1, 4, 4)
    shared = torch.randn(n_members, 1, 1, 1, 1)
    samples = mean + sigma * (
        math.sqrt(1.0 - rho) * epsilon
        + math.sqrt(rho) * shared
    )
    region_means = torch.nn.functional.avg_pool2d(
        samples.reshape(n_members, 1, 4, 4), kernel_size=2, stride=2
    )
    empirical_var = region_means.reshape(n_members, 4).var(dim=0)
    assert torch.allclose(
        empirical_var, analytic_var.reshape(-1), rtol=0.05, atol=5e-4
    )
