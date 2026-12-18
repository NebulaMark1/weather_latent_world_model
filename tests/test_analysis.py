from __future__ import annotations

import math

import torch

from sevir_hwlm.analysis.diagnostics import (
    global_covariance_diagonal,
    loading_rms,
    variance_from_logvar,
)


def test_global_covariance_diagonal() -> None:
    loadings = torch.ones(1, 2, 2, 2, 3)
    global_logvar = torch.tensor(
        [[0.0, math.log(2.0), math.log(3.0)]]
    )
    cov = global_covariance_diagonal(loadings, global_logvar)
    assert cov.shape == (1, 2, 2, 2)
    assert torch.allclose(cov, torch.full_like(cov, 6.0))


def test_loading_rms_and_variance_from_logvar() -> None:
    loadings = torch.tensor([[[[[1.0, 1.0]]]]])
    assert loading_rms(loadings).item() == 1.0
    var = variance_from_logvar(torch.tensor([0.0, math.log(2.0)]))
    assert torch.allclose(var, torch.tensor([1.0, 2.0]))
