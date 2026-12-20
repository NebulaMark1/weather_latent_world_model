#!/usr/bin/env python
"""Paired event bootstrap for all 3 signed directions x 5 scales."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from paired_event_bootstrap import _read, _validate_event_groups


PROJECTIONS = (
    "left_minus_right",
    "top_minus_bottom",
    "center_minus_surround",
)
SCALES = (8, 16, 32, 64, 128)


def _holm(p_values: np.ndarray) -> np.ndarray:
    order = np.argsort(p_values)
    adjusted = np.empty_like(p_values, dtype=float)
    running = 0.0
    n = len(p_values)
    for rank, index in enumerate(order):
        value = min(1.0, float(p_values[index]) * (n - rank))
        running = max(running, value)
        adjusted[index] = running
    return adjusted


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", required=True)
    parser.add_argument("--second", required=True)
    parser.add_argument("--first-label", default="first")
    parser.add_argument("--second-label", default="second")
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--n-bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    first = _read(Path(args.first))
    second = _read(Path(args.second))
    _validate_event_groups(first, second)
    event_ids = sorted(
        event_id
        for event_id in first
        if not first[event_id].get("target_completely_missing", False)
        and not second[event_id].get("target_completely_missing", False)
    )
    n_events = len(event_ids)
    rng = np.random.default_rng(args.seed)
    indices = rng.integers(
        0, n_events, size=(args.n_bootstrap, n_events)
    )
    rows = []
    for projection in PROJECTIONS:
        for scale in SCALES:
            metric = f"{projection}_r{scale}_analytic_crps"
            first_values = []
            second_values = []
            used_events = []
            for event_id in event_ids:
                a = first[event_id].get(metric)
                b = second[event_id].get(metric)
                if (
                    isinstance(a, (int, float))
                    and not isinstance(a, bool)
                    and isinstance(b, (int, float))
                    and not isinstance(b, bool)
                    and math.isfinite(float(a))
                    and math.isfinite(float(b))
                ):
                    first_values.append(float(a))
                    second_values.append(float(b))
                    used_events.append(event_id)
            a_values = np.asarray(first_values, dtype=float)
            b_values = np.asarray(second_values, dtype=float)
            if not len(a_values):
                rows.append(
                    {
                        "projection": projection,
                        "scale": scale,
                        "metric": metric,
                        "n_events": 0,
                    }
                )
                continue
            delta = a_values - b_values
            if len(delta) == n_events:
                item_indices = indices
            else:
                item_rng = np.random.default_rng(args.seed + 1000)
                item_indices = item_rng.integers(
                    0, len(delta), size=(args.n_bootstrap, len(delta))
                )
            bootstrap_means = delta[item_indices].mean(axis=1)
            p_raw = min(
                1.0,
                2.0
                * min(
                    float(np.mean(bootstrap_means <= 0.0)),
                    float(np.mean(bootstrap_means >= 0.0)),
                ),
            )
            rows.append(
                {
                    "projection": projection,
                    "scale": scale,
                    "metric": metric,
                    "n_events": len(delta),
                    "mean_first": float(a_values.mean()),
                    "mean_second": float(b_values.mean()),
                    "mean_delta_first_minus_second": float(delta.mean()),
                    "ci95_low": float(
                        np.percentile(bootstrap_means, 2.5)
                    ),
                    "ci95_high": float(
                        np.percentile(bootstrap_means, 97.5)
                    ),
                    "event_win_rate_first_lower": float(
                        np.mean(delta < 0.0)
                    ),
                    "event_tie_rate": float(np.mean(delta == 0.0)),
                    "p_raw": p_raw,
                }
            )
    table = pd.DataFrame(rows)
    if "p_raw" in table:
        valid = table["p_raw"].notna()
        table.loc[valid, "p_holm"] = _holm(
            table.loc[valid, "p_raw"].to_numpy(dtype=float)
        )
    table["first_label"] = args.first_label
    table["second_label"] = args.second_label
    table["n_bootstrap"] = args.n_bootstrap
    table["seed"] = args.seed
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out_csv, index=False)
    print(f"wrote {args.out_csv} ({len(table)} items)")


if __name__ == "__main__":
    main()
