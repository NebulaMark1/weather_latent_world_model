"""Probabilistic forecast metrics for Gaussian and ensemble prediction."""

from __future__ import annotations

import math

import torch

from ..models.gaussian import clamp_logvar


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
