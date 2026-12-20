from __future__ import annotations

import torch

from sevir_hwlm.evaluation.multiscale_noise import SpatialNoiseConfig
from sevir_hwlm.evaluation.variance_matching import (
    masked_mean,
    matched_global_rho,
    mixture_component_moments,
)


def _terms():
    torch.manual_seed(11)
    shape = (2, 1, 2, 1, 4, 4)
    return {
        "v0": torch.rand(shape) + 0.1,
        "v1_global": torch.rand(shape) + 1.0,
        "v1_finite": [torch.rand(shape) + 0.3],
    }


def test_masked_mean_all_partial_and_missing_lead_region() -> None:
    value = torch.arange(32, dtype=torch.float32).reshape(1, 2, 1, 4, 4)
    valid = torch.ones_like(value, dtype=torch.bool)
    all_mean = masked_mean(value, valid)
    assert torch.allclose(all_mean, value.mean())

    partial = valid.clone()
    partial[..., 0, 0] = False
    assert torch.allclose(
        masked_mean(value, partial),
        value[partial].mean(),
    )

    missing_lead = valid.clone()
    missing_lead[:, 1, :, :, :] = False
    assert torch.allclose(
        masked_mean(value, missing_lead),
        value[missing_lead].mean(),
    )

    missing_region = valid.clone()
    missing_region[..., 0, :] = False
    assert torch.allclose(
        masked_mean(value, missing_region),
        value[missing_region].mean(),
    )

    empty = torch.zeros_like(value, dtype=torch.bool)
    assert float(masked_mean(value, empty)) == 0.0


def test_component_sum_and_matched_rho() -> None:
    terms = _terms()
    config = SpatialNoiseConfig(
        independent=0.5,
        finite=((16.0, 0.5),),
        global_shared=0.0,
    )
    valid = torch.ones(1, 2, 1, 4, 4, dtype=torch.bool)
    valid[..., 0, 0] = False
    valid[:, 1, :, 0, :] = False
    latent = torch.rand(1, 2, 1, 4, 4)
    moments = mixture_component_moments(
        terms, config, latent, valid
    )
    v0 = masked_mean(terms["v0"].mean(dim=0), valid)
    v1f = masked_mean(
        terms["v1_finite"][0].mean(dim=0), valid
    )
    expected_decoder = 0.5 * v0 + 0.5 * v1f
    assert torch.allclose(moments["decoder_masked"], expected_decoder)
    assert torch.allclose(
        moments["total_masked"],
        moments["decoder_masked"] + moments["latent_masked"],
    )

    # target decoder variance .5*1 + .5*3 = 2, latent .2; global v1g=5.
    rho = matched_global_rho(
        mean_v0=1.0,
        mean_v1_global=5.0,
        mean_target_pvar=2.2,
        mean_latent=0.2,
    )
    assert abs(rho - 0.25) < 1e-12
    matched = (1.0 - rho) * 1.0 + rho * 5.0 + 0.2
    assert abs(matched - 2.2) < 1e-12

    # Empty valid mask is defined as zero, not NaN.
    empty = torch.zeros_like(valid)
    empty_moments = mixture_component_moments(
        terms, config, latent, empty
    )
    assert float(empty_moments["total_masked"]) == 0.0
