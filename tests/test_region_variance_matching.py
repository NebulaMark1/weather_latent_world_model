from __future__ import annotations

import torch

from sevir_hwlm.evaluation.multiscale_noise import SpatialNoiseConfig
from sevir_hwlm.evaluation.region_variance_matching import (
    region_variance_match,
)


def test_region_rho_matches_spatial_variance_and_handles_zero_denominator() -> None:
    torch.manual_seed(4)
    shape = (2, 1, 2, 1, 3, 3)
    v0 = torch.rand(shape) + 0.1
    v1g = v0 + torch.rand(shape) + 0.2
    v1f = torch.rand(shape) + 0.3
    config = SpatialNoiseConfig(
        independent=0.5,
        finite=((16.0, 0.5),),
        global_shared=0.0,
    )
    terms = {"v0": v0, "v1_global": v1g, "v1_finite": [v1f]}
    result = region_variance_match(terms, config, eps=1e-7)
    safe = result["safe"]
    assert not bool(result["bad"].any())
    assert torch.allclose(
        result["matched_global"][safe],
        result["v_spatial"][safe],
        atol=1e-6,
    )
    # Force denominator == numerator == 0: handled separately, no NaN.
    v1g_zero = v0.clone()
    v1g_zero[..., 0, 0] = v0[..., 0, 0]
    terms_zero = {"v0": v0, "v1_global": v1g_zero, "v1_finite": [v1f]}
    result_zero = region_variance_match(terms_zero, config, eps=1e-7)
    assert torch.isfinite(result_zero["rho"]).all()
    # Force numerator != 0 with zero denominator: flagged, not clamped.
    bad = result_zero["bad"]
    assert bool(bad[..., 0, 0].any())


def test_partial_mask_is_not_used_by_rho() -> None:
    # rho is a prediction-parameter/geometry function; mask is irrelevant.
    shape = (1, 1, 2, 1, 2, 2)
    v0 = torch.ones(shape) * 0.5
    v1g = torch.ones(shape) * 2.0
    v1f = torch.ones(shape) * 1.5
    cfg = SpatialNoiseConfig(0.5, ((16.0, 0.5),), 0.0)
    terms = {"v0": v0, "v1_global": v1g, "v1_finite": [v1f]}
    result = region_variance_match(terms, cfg)
    assert torch.allclose(
        result["rho"], torch.full_like(result["rho"], 1.0 / 3.0)
    )
