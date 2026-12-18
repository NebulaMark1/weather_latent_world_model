from __future__ import annotations

import torch

from sevir_hwlm.metrics.deterministic import (
    finalize_regression_metrics,
    masked_regression_sums,
)


def test_masked_regression_sums_respect_mask() -> None:
    pred = torch.zeros(2, 3, 1, 2, 2)
    target = torch.ones(2, 3, 1, 2, 2)
    mask = torch.ones(2, 3, 1, 2, 2, dtype=torch.bool)
    mask[0, 0, :, 0, 0] = False
    stats = masked_regression_sums(pred, target, mask, scale=254.0)
    for k in range(3):
        count = float(stats["count"][k])
        assert count == 2 * 1 * 2 * 2 - (1 if k == 0 else 0)
        assert torch.isclose(
            stats["squared_error"][k], torch.tensor(count * 254.0**2)
        )
        assert torch.isclose(
            stats["absolute_error"][k], torch.tensor(count * 254.0)
        )


def test_metric_finalization() -> None:
    metrics = finalize_regression_metrics(
        squared_error=[200.0, 0.0],
        absolute_error=[20.0, 0.0],
        count=[2.0, 0.0],
    )
    assert metrics["overall"]["mse"] == 100.0
    assert metrics["overall"]["mae"] == 10.0
    assert metrics["per_lead"][0]["lead_minutes"] == 5
    assert metrics["per_lead"][1]["mse"] is None
