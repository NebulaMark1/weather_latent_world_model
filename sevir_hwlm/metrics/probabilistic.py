"""Probabilistic forecast metrics for Gaussian and ensemble prediction."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from ..models.gaussian import clamp_logvar


REGION_VARIANCE_FLOOR = 1e-30


def _mixture_weights(
    weights: torch.Tensor | None,
    count: int,
    target: torch.Tensor,
) -> torch.Tensor:
    if weights is None:
        return torch.full(
            (count,),
            1.0 / float(count),
            device=target.device,
            dtype=torch.float64,
        )
    if weights.ndim != 1 or weights.shape[0] != count:
        raise ValueError("mixture weights must have shape [S]")
    weights = weights.to(device=target.device, dtype=torch.float64)
    if (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("mixture weights must be non-negative with positive sum")
    return weights / weights.sum()


def _gaussian_abs_mean(delta: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """E|N(delta, sigma^2)| for a scalar Gaussian."""
    z = delta / sigma
    return (
        sigma * math.sqrt(2.0 / math.pi) * torch.exp(-0.5 * z.pow(2))
        + delta * (2.0 * torch.special.ndtr(z) - 1.0)
    )


def gaussian_mixture_crps(
    target: torch.Tensor,
    component_means: torch.Tensor,
    component_vars: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Analytic CRPS of an equal/weighted Gaussian mixture.

    Uses ``E|X-y| - 0.5 E|X-X'|``.  Component variances are floored by
    ``REGION_VARIANCE_FLOOR``; this floor is independent of the pixel-wise
    decoder logvar clamp and is intended for aggregated region variances.
    """
    if component_means.shape != component_vars.shape:
        raise ValueError("component means and variances must have matching shapes")
    if component_means.ndim < 1:
        raise ValueError("components must have a sample dimension")
    if component_means.shape[1:] != target.shape:
        raise ValueError("components must be [S, *target.shape]")
    count = component_means.shape[0]
    if count <= 0:
        raise ValueError("mixture must contain at least one component")
    weights = _mixture_weights(weights, count, target)
    means = component_means.double()
    variances = component_vars.double().clamp_min(REGION_VARIANCE_FLOOR)
    y = target.double()
    first = torch.zeros_like(y)
    for s in range(count):
        first = first + weights[s] * _gaussian_abs_mean(
            means[s] - y, variances[s].sqrt()
        )
    pair = torch.zeros_like(y)
    weight_shape = (count,) + (1,) * y.ndim
    for s in range(count):
        delta = means[s].unsqueeze(0) - means
        var = variances[s].unsqueeze(0) + variances
        values = _gaussian_abs_mean(delta, var.sqrt())
        pair = pair + weights[s] * (
            weights.view(weight_shape) * values
        ).sum(dim=0)
    return first - 0.5 * pair


def gaussian_mixture_crps_u_statistic(
    target: torch.Tensor,
    component_means: torch.Tensor,
    component_vars: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Differentiable U-statistic Gaussian mixture CRPS for training.

    Unlike the finite-mixture CRPS, the pair term excludes diagonal pairs
    (i == j): ``sum_{i != j} A(mu_i-mu_j, sqrt(var_i+var_j)) / (S(S-1))``.
    The result is deliberately not clamped to be non-negative.
    """
    if component_means.shape != component_vars.shape:
        raise ValueError("component means and variances must match")
    if component_means.ndim < 1:
        raise ValueError("components must have a sample dimension")
    if component_means.shape[1:] != target.shape:
        raise ValueError("components must be [S, *target.shape]")
    count = component_means.shape[0]
    if count < 2:
        raise ValueError("U-statistic CRPS requires at least two components")
    weights_tensor = _mixture_weights(
        weights, count, target
    ).to(dtype=component_means.dtype)
    means = component_means
    variances = component_vars.clamp_min(REGION_VARIANCE_FLOOR)
    y = target
    first = torch.zeros_like(y)
    for i in range(count):
        first = first + weights_tensor[i] * _gaussian_abs_mean(
            means[i] - y, variances[i].sqrt()
        )
    weighted_pair = torch.zeros_like(y)
    for i in range(count):
        for j in range(count):
            if i == j:
                continue
            delta = means[i] - means[j]
            variance = variances[i] + variances[j]
            weighted_pair = weighted_pair + (
                weights_tensor[i]
                * weights_tensor[j]
                * _gaussian_abs_mean(delta, variance.sqrt())
            )
    denominator = 1.0 - weights_tensor.pow(2).sum()
    if float(denominator) <= 0:
        raise ValueError("mixture weights must have positive off-diagonal mass")
    return first - 0.5 * weighted_pair / denominator


def gaussian_mixture_nll(
    target: torch.Tensor,
    component_means: torch.Tensor,
    component_vars: torch.Tensor,
    weights: torch.Tensor | None = None,
    *,
    include_constant: bool = False,
) -> torch.Tensor:
    """Analytic Gaussian mixture NLL (constant omitted by default)."""
    if component_means.shape != component_vars.shape:
        raise ValueError("component means and variances must have matching shapes")
    if component_means.shape[1:] != target.shape:
        raise ValueError("components must be [S, *target.shape]")
    count = component_means.shape[0]
    weights = _mixture_weights(weights, count, target)
    means = component_means.double()
    variances = component_vars.double().clamp_min(REGION_VARIANCE_FLOOR)
    y = target.double().unsqueeze(0)
    logpdf = -0.5 * (
        torch.log(variances)
        + (y - means).pow(2) / variances
    )
    if include_constant:
        logpdf = logpdf - 0.5 * math.log(2.0 * math.pi)
    broadcast = weights.view((count,) + (1,) * target.ndim)
    return -torch.logsumexp(torch.log(broadcast) + logpdf, dim=0)


def gaussian_mixture_cdf(
    values: torch.Tensor,
    component_means: torch.Tensor,
    component_vars: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """CDF of a Gaussian mixture at ``values``."""
    if component_means.shape != component_vars.shape:
        raise ValueError("component means and variances must have matching shapes")
    if component_means.shape[1:] != values.shape:
        raise ValueError("components must be [S, *values.shape]")
    count = component_means.shape[0]
    weights = _mixture_weights(weights, count, values)
    means = component_means.double()
    variances = component_vars.double().clamp_min(REGION_VARIANCE_FLOOR)
    z = (values.double().unsqueeze(0) - means) / variances.sqrt()
    cdf = torch.special.ndtr(z)
    return (weights.view((count,) + (1,) * values.ndim) * cdf).sum(dim=0)


def gaussian_mixture_quantiles(
    component_means: torch.Tensor,
    component_vars: torch.Tensor,
    probabilities: tuple[float, ...] | list[float],
    weights: torch.Tensor | None = None,
    *,
    iterations: int = 60,
) -> list[torch.Tensor]:
    """Mixture quantiles by vectorized bisection.

    The returned tensors have shape ``component_means.shape[1:]``.
    """
    if component_means.shape != component_vars.shape:
        raise ValueError("component means and variances must have matching shapes")
    count = component_means.shape[0]
    if count <= 0:
        raise ValueError("mixture must contain at least one component")
    weights = _mixture_weights(weights, count, component_means)
    means = component_means.double()
    variances = component_vars.double().clamp_min(REGION_VARIANCE_FLOOR)
    sigma = variances.sqrt()
    low_base = means.min(dim=0).values - 12.0 * sigma.max(dim=0).values
    high_base = means.max(dim=0).values + 12.0 * sigma.max(dim=0).values
    quantiles: list[torch.Tensor] = []
    for probability in probabilities:
        if not 0.0 < probability < 1.0:
            raise ValueError("quantile probabilities must be in (0, 1)")
        low = low_base.clone()
        high = high_base.clone()
        for _ in range(int(iterations)):
            mid = 0.5 * (low + high)
            cdf = gaussian_mixture_cdf(mid, means, variances, weights)
            below = cdf < probability
            low = torch.where(below, mid, low)
            high = torch.where(below, high, mid)
        quantiles.append(0.5 * (low + high))
    return quantiles


def pearson_from_sums(
    n: float,
    sum_x: float,
    sum_y: float,
    sum_x2: float,
    sum_y2: float,
    sum_xy: float,
) -> float | None:
    """Pearson correlation from streaming sums."""
    if n < 2:
        return None
    numerator = float(n) * sum_xy - sum_x * sum_y
    denominator = math.sqrt(
        max(0.0, (float(n) * sum_x2 - sum_x * sum_x) * (float(n) * sum_y2 - sum_y * sum_y))
    )
    if denominator <= 0:
        return None
    return numerator / denominator


def energy_score_per_frame(
    target: torch.Tensor,
    samples: torch.Tensor,
    mask: torch.Tensor,
    *,
    p: float = 1.0,
    max_pixels: int | None = None,
) -> torch.Tensor:
    """Energy score of an ensemble for each batch/frame.

    Uses the standard proper score
    ``E||X-y||^p - 0.5 E||X-X'||^p`` with the sample estimator over
    ``samples[0]``.  ``p=1`` uses the Euclidean L2 norm to the first power and
    is the default/proper score; ``p=2`` is retained for comparison but its
    sample estimator collapses to the squared error of the ensemble mean.
    Missing pixels are removed per frame; frames with no valid pixels give NaN.

    The pairwise term is computed through the sample Gram matrix, avoiding an
    ``[S, S, N]`` tensor.  For very large fields, ``max_pixels`` deterministically
    selects an evenly spaced subset of valid pixels to bound memory/time.
    """
    if p not in (1.0, 2.0):
        raise NotImplementedError("energy_score_per_frame supports p=1 and p=2")
    if max_pixels is not None and max_pixels <= 0:
        raise ValueError("max_pixels must be positive")
    if samples.ndim != target.ndim + 1 or samples.shape[1:] != target.shape:
        raise ValueError("samples must be [S, *target.shape]")
    if mask.shape != target.shape:
        raise ValueError("mask must match target shape")
    batch, frames = target.shape[:2]
    scores = torch.full(
        (batch, frames), float("nan"), device=target.device, dtype=torch.float32
    )
    for b in range(batch):
        for t in range(frames):
            flat_mask = mask[b, t].bool().reshape(-1)
            if not bool(flat_mask.any().item()):
                continue
            y = target[b, t].reshape(-1)[flat_mask].float()
            x = samples[:, b, t].reshape(samples.shape[0], -1)[:, flat_mask].float()
            if max_pixels is not None and x.shape[1] > max_pixels:
                index = torch.arange(
                    max_pixels, device=x.device
                ) * x.shape[1] // max_pixels
                x = x[:, index]
                y = y[index]
            squared = (x - y.unsqueeze(0)).pow(2).sum(dim=1)
            if p == 2.0:
                first = squared.mean()
                x_norm2 = x.pow(2).sum(dim=1)
                pairwise = (
                    x_norm2[:, None]
                    + x_norm2[None, :]
                    - 2.0 * (x @ x.T)
                ).clamp_min(0.0).mean()
            else:
                first = squared.sqrt().mean()
                x_norm2 = x.pow(2).sum(dim=1)
                pairwise = (
                    x_norm2[:, None]
                    + x_norm2[None, :]
                    - 2.0 * (x @ x.T)
                ).clamp_min(0.0).sqrt().mean()
            scores[b, t] = first - 0.5 * pairwise
    return scores


def gaussian_crps(
    target: torch.Tensor,
    mean: torch.Tensor,
    logvar: torch.Tensor,
) -> torch.Tensor:
    """Elementwise CRPS of ``N(mean, exp(logvar))`` against ``target``."""
    if target.shape != mean.shape or logvar.shape != mean.shape:
        raise ValueError("gaussian_crps requires matching target/mean/logvar shapes")
    target = target.float()
    mean = mean.float()
    sigma = torch.exp(0.5 * clamp_logvar(logvar.float()))
    z = (target - mean) / sigma
    normal_pdf = torch.exp(-0.5 * z.pow(2)) / math.sqrt(2.0 * math.pi)
    normal_cdf = torch.special.ndtr(z)
    return sigma * (
        z * (2.0 * normal_cdf - 1.0)
        + 2.0 * normal_pdf
        - 1.0 / math.sqrt(math.pi)
    )


def ensemble_crps(target: torch.Tensor, samples: torch.Tensor) -> torch.Tensor:
    """Elementwise CRPS of an empirical ensemble ``samples[0]``."""
    if samples.ndim != target.ndim + 1 or samples.shape[1:] != target.shape:
        raise ValueError("samples must be [S, *target.shape]")
    if samples.shape[0] <= 0:
        raise ValueError("ensemble must contain at least one sample")
    samples = samples.float()
    target = target.float()
    n = samples.shape[0]
    mean_abs_error = (samples - target.unsqueeze(0)).abs().mean(dim=0)
    sorted_samples = torch.sort(samples, dim=0).values
    idx = torch.arange(n, device=samples.device, dtype=samples.dtype).view(
        n, *([1] * (samples.ndim - 1))
    )
    weights = 2.0 * idx - float(n) + 1.0
    pairwise_term = (weights * sorted_samples).sum(dim=0) / float(n * n)
    return torch.clamp(mean_abs_error - pairwise_term, min=0.0)


def shuffle_ensemble_spatially(
    samples: torch.Tensor,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Independently permute ensemble-member identity at every spatial site.

    Each pixel keeps its exact ensemble marginal (and therefore its sample
    mean/CRPS), while cross-pixel ensemble correlations are destroyed.
    """
    if samples.ndim < 1:
        raise ValueError("samples must have a leading ensemble dimension")
    noise = torch.rand(
        samples.shape,
        device=samples.device,
        dtype=torch.float32,
        generator=generator,
    )
    permutation = torch.argsort(noise, dim=0)
    return torch.gather(samples, 0, permutation)


def mixture_gaussian_nll(
    target: torch.Tensor,
    component_means: torch.Tensor,
    component_logvars: torch.Tensor,
) -> torch.Tensor:
    """Elementwise NLL of an equal-weight Gaussian mixture.

    The ``0.5 * log(2 pi)`` constant is omitted, matching the project's
    per-component Gaussian NLL convention.  With one component this equals
    ``0.5 * (logvar + (target - mean)^2 / var)``.
    """
    if (
        component_means.ndim != target.ndim + 1
        or component_means.shape[1:] != target.shape
        or component_logvars.shape != component_means.shape
    ):
        raise ValueError(
            "components must be [S, *target.shape] with matching shapes"
        )
    n = component_means.shape[0]
    if n <= 0:
        raise ValueError("mixture must contain at least one component")
    target = target.float()
    means = component_means.float()
    logvars = clamp_logvar(component_logvars.float())
    component_nlls = 0.5 * (
        logvars
        + (target.unsqueeze(0) - means).pow(2) * torch.exp(-logvars)
    )
    return -torch.logsumexp(-component_nlls, dim=0) + math.log(float(n))


def mixture_variance_decomposition(
    component_means: torch.Tensor,
    component_logvars: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Decompose mixture variance into latent and decoder components.

    For an equal-weight mixture over stochastic latent rollouts,
    ``Var(X) = Var_s(E[X | s]) + E_s[Var(X | s)]``.  The first term is the
    variance of the component means (latent-induced); the second is the mean
    of the Gaussian decoder variances (decoder conditional).
    """
    if component_means.shape != component_logvars.shape:
        raise ValueError("component means and logvars must have matching shapes")
    if component_means.shape[0] <= 0:
        raise ValueError("mixture must contain at least one component")
    means = component_means.float()
    logvars = clamp_logvar(component_logvars.float())
    mixture_mean = means.mean(dim=0)
    latent_variance = means.var(dim=0, unbiased=False)
    decoder_variance = torch.exp(logvars).mean(dim=0)
    return {
        "mixture_mean": mixture_mean,
        "latent_variance": latent_variance,
        "decoder_variance": decoder_variance,
        "total_variance": latent_variance + decoder_variance,
    }


def _region_sum_pool(
    values: torch.Tensor,
    mask: torch.Tensor,
    region_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sum values and valid-pixel counts over non-overlapping spatial regions."""
    if region_size <= 0:
        raise ValueError("region_size must be positive")
    if values.shape != mask.shape:
        raise ValueError("values and mask must have the same shape")
    if values.ndim < 2:
        raise ValueError("values must include spatial dimensions")
    h, w = values.shape[-2:]
    if h % region_size != 0 or w % region_size != 0:
        raise ValueError("spatial dimensions must be divisible by region_size")
    leading = values.shape[:-2]
    v = values.float() * mask.to(dtype=values.dtype).float()
    m = mask.to(dtype=torch.float32)
    v_flat = v.reshape(-1, h, w).unsqueeze(1)
    m_flat = m.reshape(-1, h, w).unsqueeze(1)
    sums = F.avg_pool2d(v_flat, region_size, region_size) * float(
        region_size * region_size
    )
    counts = F.avg_pool2d(m_flat, region_size, region_size) * float(
        region_size * region_size
    )
    out_shape = (*leading, h // region_size, w // region_size)
    return sums.squeeze(1).reshape(out_shape), counts.squeeze(1).reshape(
        out_shape
    )


def regional_mean(
    values: torch.Tensor,
    mask: torch.Tensor,
    region_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Masked mean and valid count for every non-overlapping region."""
    sums, counts = _region_sum_pool(values, mask, region_size)
    return sums / counts.clamp_min(1.0), counts


def regional_shared_noise_variance(
    pred_mean: torch.Tensor,
    pred_logvar: torch.Tensor,
    mask: torch.Tensor,
    region_size: int,
    rho: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Analytic regional variance for A2 shared-noise predictions.

    For ``Y_i = mu_i + sigma_i (sqrt(1-rho) eps_i + sqrt(rho) g)`` the
    region-mean variance is
    ``(1-rho) sum(sigma_i^2)/N^2 + rho (sum(sigma_i))^2/N^2``.
    """
    if not 0.0 <= float(rho) <= 1.0:
        raise ValueError("rho must be in [0, 1]")
    region_means, counts = regional_mean(pred_mean, mask, region_size)
    sigma = torch.exp(0.5 * clamp_logvar(pred_logvar.float()))
    sigma_mean, _ = regional_mean(sigma, mask, region_size)
    sigma2_mean, _ = regional_mean(sigma.pow(2), mask, region_size)
    denominator = counts.clamp_min(1.0)
    independent = sigma2_mean / denominator
    shared = sigma_mean.pow(2)
    variance = (1.0 - float(rho)) * independent + float(rho) * shared
    return region_means, variance, counts


def regional_gaussian_mixture_moments(
    component_means: torch.Tensor,
    component_logvars: torch.Tensor,
    mask: torch.Tensor,
    region_size: int,
    *,
    return_components: bool = False,
    rho: float | None = None,
) -> dict[str, torch.Tensor]:
    """Region-mean mixture moments with latent/decoder variance decomposition.

    ``component_means`` and ``component_logvars`` have shape
    ``[S, *leading, H, W]`` and ``mask`` has shape ``[*leading, H, W]``.
    For each region R the returned moments follow

    * latent variance = Var_s(mean_i_in_R(component_mean_s_i))
    * decoder variance = mean_s(sum_i_in_R(component_variance_s_i) / N_R^2)
    * total variance = latent + decoder

    When ``rho`` is provided, each component's decoder variance uses the
    shared-noise formula
    ``(1-rho) sum_i sigma_i^2 / N^2 + rho (sum_i sigma_i / N)^2``.
    """
    if component_means.shape != component_logvars.shape:
        raise ValueError("component means and logvars must have matching shapes")
    if component_means.shape[0] <= 0:
        raise ValueError("mixture must contain at least one component")
    if component_means.shape[1:] != mask.shape:
        raise ValueError("mask must match component leading/spatial dimensions")
    if rho is not None and not 0.0 <= float(rho) <= 1.0:
        raise ValueError("rho must be in [0, 1]")
    mask_expanded = mask.unsqueeze(0).expand_as(component_means)
    region_means, counts = regional_mean(
        component_means, mask_expanded, region_size
    )
    counts = counts[0]
    variance_sums, _ = _region_sum_pool(
        torch.exp(clamp_logvar(component_logvars.float())),
        mask_expanded,
        region_size,
    )
    safe_counts = counts.clamp_min(1.0)
    mixture_mean = region_means.mean(dim=0)
    latent_variance = region_means.var(dim=0, unbiased=False)
    independent_component_vars = (
        variance_sums / safe_counts.unsqueeze(0).pow(2)
    )
    if rho is None:
        component_vars = independent_component_vars
    else:
        sigma = torch.exp(0.5 * clamp_logvar(component_logvars.float()))
        sigma_sums, _ = _region_sum_pool(
            sigma,
            mask_expanded,
            region_size,
        )
        sigma_means = sigma_sums / safe_counts.unsqueeze(0)
        component_vars = (
            (1.0 - float(rho)) * independent_component_vars
            + float(rho) * sigma_means.pow(2)
        )
    decoder_variance = component_vars.mean(dim=0)
    total_variance = latent_variance + decoder_variance
    latent_fraction = torch.where(
        total_variance > 0,
        latent_variance / total_variance.clamp_min(1e-30),
        torch.zeros_like(total_variance),
    )
    result = {
        "mixture_mean": mixture_mean,
        "latent_variance": latent_variance,
        "decoder_variance": decoder_variance,
        "total_variance": total_variance,
        "latent_fraction": latent_fraction,
        "valid_count": counts,
    }
    if return_components:
        result["component_means"] = region_means
        result["component_vars"] = component_vars
    return result


def regional_sample_means(
    samples: torch.Tensor,
    mask: torch.Tensor,
    region_size: int,
) -> torch.Tensor:
    """Masked region mean for each ensemble member."""
    if samples.ndim < 3:
        raise ValueError("samples must be [S, *target.shape]")
    if samples.shape[1:] != mask.shape:
        raise ValueError("mask must match samples[1:]")
    return regional_mean(
        samples, mask.unsqueeze(0).expand_as(samples), region_size
    )[0]


def regional_mixture_metrics(
    target: torch.Tensor,
    component_means: torch.Tensor,
    component_logvars: torch.Tensor,
    sample_fields: torch.Tensor,
    mask: torch.Tensor,
    region_size: int,
    *,
    coverage_levels: tuple[float, ...] = (0.5, 0.9),
) -> dict[str, list[float]]:
    """Aggregate regional-mean point/probabilistic metrics per lead.

    Regional units are non-overlapping ``region_size``-pixel tiles.  Point
    metrics use the mixture mean; CRPS, coverage and interval widths use the
    ensemble of sampled decoder fields averaged over the valid pixels of each
    region.  Values are sums over valid regions (plus region counts) so they
    can be accumulated across batches.
    """
    if target.shape != mask.shape:
        raise ValueError("target and mask must match")
    if component_means.ndim != target.ndim + 1:
        raise ValueError("components must be [S, *target.shape]")
    if sample_fields.shape != component_means.shape:
        raise ValueError("sample_fields must match component shapes")
    moments = regional_gaussian_mixture_moments(
        component_means, component_logvars, mask, region_size
    )
    target_region, counts = regional_mean(target, mask, region_size)
    sample_region = regional_sample_means(sample_fields, mask, region_size)
    n_leads = target_region.shape[1]
    names = [
        "mse",
        "mae",
        "crps",
        "latent_variance",
        "decoder_variance",
        "total_variance",
        "latent_fraction",
        "valid_pixels",
        "error_sum",
        "sample_variance",
    ]
    for level in coverage_levels:
        names.extend(
            [
                f"coverage_{level:g}",
                f"interval_width_{level:g}",
            ]
        )
    out: dict[str, list[float]] = {
        name: [0.0] * n_leads for name in names
    }
    out["n_regions"] = [0.0] * n_leads
    for k in range(n_leads):
        valid = counts[:, k] > 0
        n_valid = int(valid.sum().item())
        out["n_regions"][k] = float(n_valid)
        if n_valid == 0:
            continue
        target_lead = target_region[:, k][valid]
        mixture_mean = moments["mixture_mean"][:, k][valid]
        sample_lead = sample_region[:, :, k][:, valid]
        out["mse"][k] = float(
            (mixture_mean - target_lead).pow(2).sum().item()
        )
        out["mae"][k] = float(
            (mixture_mean - target_lead).abs().sum().item()
        )
        out["crps"][k] = float(
            ensemble_crps(target_lead, sample_lead).sum().item()
        )
        out["latent_variance"][k] = float(
            moments["latent_variance"][:, k][valid].sum().item()
        )
        out["decoder_variance"][k] = float(
            moments["decoder_variance"][:, k][valid].sum().item()
        )
        out["total_variance"][k] = float(
            moments["total_variance"][:, k][valid].sum().item()
        )
        out["latent_fraction"][k] = float(
            moments["latent_fraction"][:, k][valid].sum().item()
        )
        out["valid_pixels"][k] = float(counts[:, k][valid].sum().item())
        out["error_sum"][k] = float(
            (mixture_mean - target_lead).sum().item()
        )
        out["sample_variance"][k] = float(
            sample_lead.var(dim=0, unbiased=False).sum().item()
        )
        for level in coverage_levels:
            alpha = (1.0 - level) / 2.0
            coverage = ensemble_coverage_membership(
                target_lead, sample_lead, level
            )
            lower = torch.quantile(sample_lead, alpha, dim=0)
            upper = torch.quantile(sample_lead, 1.0 - alpha, dim=0)
            out[f"coverage_{level:g}"][k] = float(coverage.sum().item())
            out[f"interval_width_{level:g}"][k] = float(
                (upper - lower).sum().item()
            )
    return out


def _regional_analytic_from_moments(
    target_region: torch.Tensor,
    component_region_means: torch.Tensor,
    component_region_vars: torch.Tensor,
    counts: torch.Tensor,
    *,
    coverage_levels: tuple[float, ...] = (0.5, 0.9),
    pit_bins: int = 10,
    quantile_iterations: int = 60,
) -> dict[str, object]:
    """Analytic regional metrics from precomputed component moments."""
    n_leads = target_region.shape[1]
    names = [
        "analytic_nll",
        "analytic_crps",
        "analytic_predictive_variance",
        "analytic_squared_error",
        "analytic_absolute_error",
    ]
    for level in coverage_levels:
        names.extend(
            [
                f"analytic_coverage_{level:g}",
                f"analytic_interval_width_{level:g}",
            ]
        )
    out: dict[str, object] = {
        name: [0.0] * n_leads for name in names
    }
    out["n_regions"] = [0] * n_leads
    out["pit_hist"] = [[0.0] * int(pit_bins) for _ in range(n_leads)]
    probabilities = []
    for level in coverage_levels:
        probabilities.extend([(1.0 - level) / 2.0, (1.0 + level) / 2.0])
    for k in range(n_leads):
        valid = counts[:, k] > 0
        n_valid = int(valid.sum().item())
        out["n_regions"][k] = n_valid
        if n_valid == 0:
            continue
        target_lead = target_region[:, k][valid]
        means = component_region_means[:, :, k][:, valid]
        variances = component_region_vars[:, :, k][:, valid]
        out["analytic_nll"][k] = float(
            gaussian_mixture_nll(target_lead, means, variances)
            .sum()
            .item()
        )
        out["analytic_crps"][k] = float(
            gaussian_mixture_crps(target_lead, means, variances)
            .sum()
            .item()
        )
        predictive_variance = variances.mean(dim=0) + means.var(
            dim=0, unbiased=False
        )
        out["analytic_predictive_variance"][k] = float(
            predictive_variance.sum().item()
        )
        out["analytic_squared_error"][k] = float(
            (target_lead - means.mean(dim=0)).pow(2).sum().item()
        )
        out["analytic_absolute_error"][k] = float(
            (target_lead - means.mean(dim=0)).abs().sum().item()
        )
        pit = gaussian_mixture_cdf(target_lead, means, variances)
        out["pit_hist"][k] = (
            torch.histc(
                pit.float(),
                bins=int(pit_bins),
                min=0.0,
                max=1.0,
            )
            .cpu()
            .tolist()
        )
        quantile_values = gaussian_mixture_quantiles(
            means,
            variances,
            probabilities,
            iterations=quantile_iterations,
        )
        for index, level in enumerate(coverage_levels):
            low = quantile_values[2 * index]
            high = quantile_values[2 * index + 1]
            inside = (target_lead >= low) & (target_lead <= high)
            out[f"analytic_coverage_{level:g}"][k] = float(
                inside.sum().item()
            )
            out[f"analytic_interval_width_{level:g}"][k] = float(
                (high - low).sum().item()
            )
    return out


def regional_analytic_from_moments(
    target_region: torch.Tensor,
    component_region_means: torch.Tensor,
    component_region_vars: torch.Tensor,
    counts: torch.Tensor,
    *,
    coverage_levels: tuple[float, ...] = (0.5, 0.9),
    pit_bins: int = 10,
    quantile_iterations: int = 60,
) -> dict[str, object]:
    """Public wrapper for analytic metrics from precomputed regional moments."""
    return _regional_analytic_from_moments(
        target_region,
        component_region_means,
        component_region_vars,
        counts,
        coverage_levels=coverage_levels,
        pit_bins=pit_bins,
        quantile_iterations=quantile_iterations,
    )


def regional_analytic_mixture_metrics(
    target: torch.Tensor,
    component_means: torch.Tensor,
    component_logvars: torch.Tensor,
    mask: torch.Tensor,
    region_size: int,
    *,
    rho: float | None = None,
    coverage_levels: tuple[float, ...] = (0.5, 0.9),
    pit_bins: int = 10,
    quantile_iterations: int = 60,
) -> dict[str, object]:
    """Analytic Gaussian-mixture regional metrics for each lead.

    Uses ``mu_s_R = mean_i(mu_s_i)`` and
    ``var_s_R = sum_i(var_s_i) / N_R^2`` for each latent component, then
    evaluates the equal-weight Gaussian mixture.  This is the analytic
    counterpart of the empirical regional metrics and returns sums/counts
    for accumulation across batches.
    """
    if target.shape != mask.shape:
        raise ValueError("target and mask must match")
    if component_means.ndim != target.ndim + 1:
        raise ValueError("components must be [S, *target.shape]")
    moments = regional_gaussian_mixture_moments(
        component_means,
        component_logvars,
        mask,
        region_size,
        return_components=True,
        rho=rho,
    )
    target_region, counts = regional_mean(target, mask, region_size)
    return regional_analytic_from_moments(
        target_region,
        moments["component_means"],
        moments["component_vars"],
        counts,
        coverage_levels=coverage_levels,
        pit_bins=pit_bins,
        quantile_iterations=quantile_iterations,
    )


def regional_analytic_shared_noise_metrics(
    target: torch.Tensor,
    pred_mean: torch.Tensor,
    pred_logvar: torch.Tensor,
    mask: torch.Tensor,
    region_size: int,
    rho: float,
    *,
    coverage_levels: tuple[float, ...] = (0.5, 0.9),
    pit_bins: int = 10,
    quantile_iterations: int = 60,
) -> dict[str, object]:
    """Analytic regional metrics for A2 shared-noise predictions.

    The region-mean distribution is Gaussian with the variance from
    ``regional_shared_noise_variance``; the independent conditional variance
    is never used for shared-noise analytic metrics.
    """
    if target.shape != mask.shape:
        raise ValueError("target and mask must match")
    if pred_mean.shape != target.shape or pred_logvar.shape != target.shape:
        raise ValueError("pred_mean/pred_logvar must match target shape")
    region_means, region_vars, counts = regional_shared_noise_variance(
        pred_mean, pred_logvar, mask, region_size, rho
    )
    target_region, _ = regional_mean(target, mask, region_size)
    return regional_analytic_from_moments(
        target_region,
        region_means.unsqueeze(0),
        region_vars.unsqueeze(0),
        counts,
        coverage_levels=coverage_levels,
        pit_bins=pit_bins,
        quantile_iterations=quantile_iterations,
    )


def ensemble_coverage_membership(
    target: torch.Tensor,
    samples: torch.Tensor,
    level: float,
) -> torch.Tensor:
    """Whether ``target`` is inside the central ``level`` empirical interval."""
    if not 0.0 < level < 1.0:
        raise ValueError("level must be in (0, 1)")
    if samples.ndim != target.ndim + 1 or samples.shape[1:] != target.shape:
        raise ValueError("samples must be [S, *target.shape]")
    samples = samples.float()
    target = target.float()
    alpha = (1.0 - level) / 2.0
    lower = torch.quantile(samples, alpha, dim=0)
    upper = torch.quantile(samples, 1.0 - alpha, dim=0)
    return (target >= lower) & (target <= upper)


def variogram_score(
    target: torch.Tensor,
    samples: torch.Tensor,
    pairs: torch.Tensor,
    *,
    p: float = 0.5,
    weights: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    normalize: bool = False,
) -> torch.Tensor:
    """Variogram score for selected spatial pairs.

    For each pair ``(i, j)`` it compares the observed ``|y_i - y_j|^p`` with
    the forecast expected value ``E |X_i - X_j|^p`` (Scheuerer & Hamill,
    2015).  ``target`` is ``[..., H, W]`` and ``samples`` is
    ``[S, ..., H, W]``.  ``pairs`` is ``[P, 2]`` of flattened spatial indices.
    Missing pixels are excluded when ``mask`` is supplied.
    """
    if p <= 0:
        raise ValueError("p must be positive")
    if target.ndim < 2:
        raise ValueError("target must end with spatial H, W dims")
    if samples.ndim != target.ndim + 1 or samples.shape[1:] != target.shape:
        raise ValueError("samples must be [S, *target.shape]")
    if pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ValueError("pairs must be [P, 2]")
    if samples.shape[0] <= 0:
        raise ValueError("samples must be non-empty")
    h, w = target.shape[-2:]
    n = h * w
    if pairs.numel() and (
        int(pairs.min().item()) < 0 or int(pairs.max().item()) >= n
    ):
        raise ValueError("pair indices are out of range")
    if mask is not None and mask.shape != target.shape:
        raise ValueError("mask must have the target shape")
    n_pairs = pairs.shape[0]
    if weights is not None:
        if weights.ndim != 1 or weights.shape[0] != n_pairs:
            raise ValueError("weights must be [P]")
        weights = weights.float()
    else:
        weights = torch.ones(n_pairs, device=target.device)
    if n_pairs == 0:
        shape = target.shape[:-2]
        return torch.zeros(shape, device=target.device)

    i = pairs[:, 0].to(device=target.device, dtype=torch.long)
    j = pairs[:, 1].to(device=target.device, dtype=torch.long)
    target_flat = target.float().reshape(*target.shape[:-2], n)
    sample_flat = samples.float().reshape(samples.shape[0], *samples.shape[1:-2], n)
    target_diff = (target_flat[..., i] - target_flat[..., j]).abs().pow(p)
    sample_diff = (
        sample_flat[..., i] - sample_flat[..., j]
    ).abs().pow(p).mean(dim=0)
    contribution = (target_diff - sample_diff).pow(2)
    weight_shape = [1] * (contribution.ndim - 1) + [n_pairs]
    contribution = contribution * weights.view(*weight_shape)

    if mask is not None:
        mask_flat = mask.bool().reshape(*mask.shape[:-2], n)
        valid = mask_flat[..., i] & mask_flat[..., j]
        contribution = contribution * valid.to(contribution.dtype)
    else:
        valid = None

    score = contribution.sum(dim=-1)
    if normalize:
        if valid is None:
            denominator = weights.sum().clamp(min=1e-12)
        else:
            denominator = (
                valid.to(contribution.dtype) * weights.view(*weight_shape)
            ).sum(dim=-1).clamp(min=1e-12)
        score = score / denominator
    return score


def variogram_pair_counts(
    mask: torch.Tensor,
    pairs: torch.Tensor,
) -> torch.Tensor:
    """Number of valid pixel pairs per frame for a variogram mask."""
    if mask.ndim < 2:
        raise ValueError("mask must end with spatial H, W dims")
    if pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ValueError("pairs must be [P, 2]")
    h, w = mask.shape[-2:]
    n = h * w
    if pairs.numel() and (
        int(pairs.min().item()) < 0 or int(pairs.max().item()) >= n
    ):
        raise ValueError("pair indices are out of range")
    if pairs.shape[0] == 0:
        return torch.zeros(mask.shape[:-2], device=mask.device)
    mask_flat = mask.bool().reshape(*mask.shape[:-2], n)
    i = pairs[:, 0].to(device=mask.device, dtype=torch.long)
    j = pairs[:, 1].to(device=mask.device, dtype=torch.long)
    valid = mask_flat[..., i] & mask_flat[..., j]
    return valid.sum(dim=-1).to(dtype=torch.float32)
