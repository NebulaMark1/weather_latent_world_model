#!/usr/bin/env python
"""Event-metric summary/pairwise bootstrap without signed requirement."""

from __future__ import annotations

import argparse
import itertools
import math
from pathlib import Path

import numpy as np
import pandas as pd

from paired_event_bootstrap import _read, _validate_event_groups


def _finite(rows: dict[str, dict], key: str) -> np.ndarray:
    values = []
    for event_id in sorted(rows):
        value = rows[event_id].get(key)
        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        ):
            values.append(float(value))
    return np.asarray(values, dtype=float)


def _composite(rows: dict[str, dict]) -> np.ndarray:
    values = []
    for event_id in sorted(rows):
        row = rows[event_id]
        parts = [
            row.get(f"analytic_crps_r{scale}")
            for scale in (8, 32, 64)
        ]
        if all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
            for value in parts
        ):
            values.append(float(sum(parts) / 3.0))
    return np.asarray(values, dtype=float)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--entry",
        action="append",
        required=True,
        help="label|event_metrics_jsonl",
    )
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--out-pairwise-csv", required=True)
    parser.add_argument("--n-bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    models = {}
    for value in args.entry:
        label, path = value.split("|", 1)
        models[label] = _read(Path(path))
    rows = []
    for label, events in models.items():
        composite = _composite(events)
        row = {
            "model": label,
            "n_events": len(events),
            "regional_crps_composite": float(composite.mean()),
        }
        for key in (
            "mse",
            "mae",
            "mixture_nll",
            "crps_ensemble",
        ):
            values = _finite(events, key)
            row[key] = float(values.mean()) if len(values) else None
        for scale in (8, 16, 32, 64, 128):
            values = _finite(events, f"analytic_crps_r{scale}")
            row[f"analytic_crps_r{scale}"] = (
                float(values.mean()) if len(values) else None
            )
            pvar = _finite(
                events, f"analytic_predictive_variance_r{scale}"
            )
            mse = _finite(
                events, f"analytic_squared_error_r{scale}"
            )
            row[f"root_spread_skill_r{scale}"] = (
                float(math.sqrt(pvar.mean() / mse.mean()))
                if len(pvar) and len(mse) and mse.mean() > 0
                else None
            )
            for level in (0.5, 0.8, 0.9, 0.95):
                values = _finite(
                    events, f"analytic_coverage_{level:g}_r{scale}"
                )
                row[f"coverage_{level:g}_r{scale}"] = (
                    float(values.mean()) if len(values) else None
                )
        rows.append(row)
    pd.DataFrame(rows).to_csv(args.out_csv, index=False)
    pairwise = []
    for first, second in itertools.combinations(models, 2):
        _validate_event_groups(models[first], models[second])
        a = _composite(models[first])
        b = _composite(models[second])
        if len(a) != len(b):
            continue
        delta = a - b
        rng = np.random.default_rng(args.seed)
        indices = rng.integers(
            0, len(delta), size=(args.n_bootstrap, len(delta))
        )
        means = delta[indices].mean(axis=1)
        pairwise.append(
            {
                "first": first,
                "second": second,
                "n_events": len(delta),
                "mean_first": float(a.mean()),
                "mean_second": float(b.mean()),
                "mean_delta_first_minus_second": float(delta.mean()),
                "ci95_low": float(np.percentile(means, 2.5)),
                "ci95_high": float(np.percentile(means, 97.5)),
            }
        )
    pd.DataFrame(pairwise).to_csv(args.out_pairwise_csv, index=False)
    print(f"wrote {len(rows)} model rows and {len(pairwise)} pairs")


if __name__ == "__main__":
    main()
