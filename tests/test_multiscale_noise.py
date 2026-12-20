from __future__ import annotations

import math

import torch

from sevir_hwlm.evaluation.multiscale_noise import (
    SpatialNoiseConfig,
    combine_projection_variance,
    sample_multiscale_noise,
)
from sevir_hwlm.evaluation.spatial_correlation import FiniteGaussianField


def test_config_validation_and_legacy_conversion() -> None:
    cfg = SpatialNoiseConfig(independent=0.2, finite=((16.0, 0.3),), global_shared=0.5)
    assert abs(sum([cfg.independent, cfg.global_shared, 0.3]) - 1.0) < 1e-12
    legacy = SpatialNoiseConfig.from_legacy(0.25, 16.0)
    assert legacy.independent == 0.75
    assert legacy.finite == ((16.0, 0.25),)
    assert legacy.global_shared == 0.0
    try:
        SpatialNoiseConfig(independent=0.5, global_shared=0.4)
    except ValueError:
        pass
    else:
        raise AssertionError("weights must sum to one")


def test_combine_multiscale_basis_variance() -> None:
    torch.manual_seed(0)
    s, b, t, c, h, w = 2, 1, 2, 1, 16, 16
    terms = {
        "v0": torch.rand(s, b, t, c, 2, 2),
        "v1_global": torch.rand(s, b, t, c, 2, 2),
        "v1_finite": [
            torch.rand(s, b, t, c, 2, 2),
            torch.rand(s, b, t, c, 2, 2),
        ],
    }
    cfg = SpatialNoiseConfig(
        independent=0.25,
        finite=((4.0, 0.5), (64.0, 0.1)),
        global_shared=0.15,
    )
    combined = combine_projection_variance(terms, cfg)
    expected = (
        0.25 * terms["v0"]
        + 0.5 * terms["v1_finite"][0]
        + 0.1 * terms["v1_finite"][1]
        + 0.15 * terms["v1_global"]
    )
    assert torch.allclose(combined, expected)


def test_multiscale_sampling_uses_private_generator() -> None:
    torch.manual_seed(3)
    field = FiniteGaussianField(16, 16, 4.0, device=torch.device("cpu"))
    cfg = SpatialNoiseConfig(
        independent=0.3,
        finite=((4.0, 0.3),),
        global_shared=0.4,
    )
    generator = torch.Generator(device="cpu").manual_seed(7)
    state = torch.get_rng_state().clone()
    pred = torch.zeros(2, 1, 1, 16, 16)
    noise = sample_multiscale_noise(pred, cfg, {4.0: field}, generator)
    assert noise.shape == pred.shape
    assert torch.isfinite(noise).all()
    assert torch.equal(torch.get_rng_state(), state)
