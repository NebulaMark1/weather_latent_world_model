from __future__ import annotations

import pytest
import torch

from sevir_hwlm.metrics.thresholds import (
    finalize_threshold_metrics,
    threshold_counts,
)


def _tensors():
    pred = torch.tensor([[[[[1.0, 0.0], [2.0, 2.0]]]]])
    target = torch.tensor([[[[[1.0, 2.0], [0.0, 3.0]]]]])
    mask = torch.ones(1, 1, 1, 2, 2, dtype=torch.bool)
    return pred, target, mask


def test_threshold_counts() -> None:
    pred, target, mask = _tensors()
    result = threshold_counts(pred, target, mask, thresholds=[1.0, 2.0], scale=1.0)
    assert result[0]["hits"].item() == 2
    assert result[0]["misses"].item() == 1
    assert result[0]["false_alarms"].item() == 1
    assert result[1]["hits"].item() == 1
    assert result[1]["misses"].item() == 1
    assert result[1]["false_alarms"].item() == 1


def test_threshold_counts_mask() -> None:
    pred, target, mask = _tensors()
    mask[0, 0, 0, 1, 1] = False
    result = threshold_counts(pred, target, mask, thresholds=[1.0], scale=1.0)
    assert result[0]["hits"].item() == 1
    assert result[0]["misses"].item() == 1
    assert result[0]["false_alarms"].item() == 1


def test_finalize_threshold_metrics() -> None:
    metrics = finalize_threshold_metrics(
        hits=[[2.0, 0.0]],
        misses=[[1.0, 0.0]],
        false_alarms=[[1.0, 0.0]],
        thresholds=[16.0],
    )
    entry = metrics["overall"][0]
    assert entry["csi"] == pytest.approx(0.5, abs=1e-5)
    assert entry["pod"] == pytest.approx(2.0 / 3.0, abs=1e-5)
    assert entry["sucr"] == pytest.approx(2.0 / 3.0, abs=1e-5)
    assert entry["bias"] == pytest.approx(1.0, abs=1e-5)
    assert metrics["per_lead"][0]["lead_minutes"] == 5
    assert metrics["per_lead"][1]["metrics"][0]["csi"] is None
    assert metrics["per_lead"][1]["metrics"][0]["pod"] is None
