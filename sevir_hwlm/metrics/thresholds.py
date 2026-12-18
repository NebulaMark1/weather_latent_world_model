"""Contingency-table metrics (CSI/POD/SUCR/BIAS) for deterministic forecasts."""

from __future__ import annotations

from typing import Sequence

import torch


def threshold_counts(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    thresholds: Sequence[float],
    scale: float = 254.0,
) -> list[dict[str, torch.Tensor | float]]:
    """Count hits/misses/false alarms per lead time and threshold.

    ``pred``/``target``/``mask`` use the model output layout ``[B, T, C, H, W]``
    and values on the normalized VIL scale.  ``scale`` converts them to the
    encoded VIL scale on which the official thresholds are defined.
    """
    if pred.shape != target.shape:
        raise ValueError("prediction and target shapes differ")
    if mask.shape != pred.shape:
        mask = mask.expand_as(pred)
    valid = mask.bool()
    pred_encoded = pred.float() * float(scale)
    target_encoded = target.float() * float(scale)
    dims = (0, 2, 3, 4)
    out: list[dict[str, torch.Tensor | float]] = []
    for threshold in thresholds:
        p = pred_encoded >= float(threshold)
        t = target_encoded >= float(threshold)
        out.append(
            {
                "threshold": float(threshold),
                "hits": (p & t & valid).sum(dim=dims),
                "misses": ((~p) & t & valid).sum(dim=dims),
                "false_alarms": (p & (~t) & valid).sum(dim=dims),
            }
        )
    return out


def finalize_threshold_metrics(
    hits: Sequence[Sequence[float]],
    misses: Sequence[Sequence[float]],
    false_alarms: Sequence[Sequence[float]],
    thresholds: Sequence[float],
    lead_minutes: Sequence[int] | None = None,
) -> dict:
    """Turn per-threshold/per-lead count accumulators into official metrics."""
    n_thresholds = len(thresholds)
    n_leads = len(hits[0]) if n_thresholds else 0

    def _metrics(h: float, m: float, f: float) -> dict[str, float | None]:
        # Same 1e-6 smoothing convention as the official SEVIR metrics, but
        # undefined zero-support cases are reported as null rather than 1.
        return {
            "csi": None if h + m + f == 0 else (h + 1e-6) / (h + m + f + 1e-6),
            "pod": None if h + m == 0 else (h + 1e-6) / (h + m + 1e-6),
            "sucr": None if h + f == 0 else (h + 1e-6) / (h + f + 1e-6),
            "bias": None if h + m == 0 else (h + f + 1e-6) / (h + m + 1e-6),
        }

    per_lead = []
    for k in range(n_leads):
        lead = lead_minutes[k] if lead_minutes else 5 * (k + 1)
        entries = []
        for i, threshold in enumerate(thresholds):
            h, m, f = hits[i][k], misses[i][k], false_alarms[i][k]
            entry = {
                "threshold": float(threshold),
                "hits": h,
                "misses": m,
                "false_alarms": f,
            }
            entry.update(_metrics(h, m, f))
            entries.append(entry)
        per_lead.append(
            {
                "frame_index": k,
                "lead_minutes": int(lead),
                "metrics": entries,
            }
        )

    overall = []
    for i, threshold in enumerate(thresholds):
        h = sum(hits[i])
        m = sum(misses[i])
        f = sum(false_alarms[i])
        entry = {
            "threshold": float(threshold),
            "hits": h,
            "misses": m,
            "false_alarms": f,
        }
        entry.update(_metrics(h, m, f))
        overall.append(entry)
    return {"thresholds": [float(t) for t in thresholds], "overall": overall, "per_lead": per_lead}
