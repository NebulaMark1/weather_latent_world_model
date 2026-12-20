#!/usr/bin/env python
"""Paired event bootstrap for the global-sampling interaction."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from interaction_event_bootstrap import _read, _validate_four_groups


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-normal", required=True)
    parser.add_argument("--original-mean-only", required=True)
    parser.add_argument("--regional-normal", required=True)
    parser.add_argument("--regional-mean-only", required=True)
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--paired-csv", required=True)
    parser.add_argument("--n-bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--metrics", nargs="*", default=None)
    args = parser.parse_args()

    original_normal = _read(Path(args.original_normal))
    original_mean_only = _read(Path(args.original_mean_only))
    regional_normal = _read(Path(args.regional_normal))
    regional_mean_only = _read(Path(args.regional_mean_only))
    files = {
        "original_normal": original_normal,
        "original_mean_only": original_mean_only,
        "regional_normal": regional_normal,
        "regional_mean_only": regional_mean_only,
    }
    _validate_four_groups(files)
    excluded = {
        "event_id",
        "n_windows",
        "window_ids",
        "model_type",
        "shared_noise_rho",
        "correlation_length",
        "noise_config",
        "global_rho_per_scale",
        "target_completely_missing",
        "future_valid_pixels_total",
        "future_vil_missing_fraction",
        "missing_reason",
    }
    if args.metrics:
        metrics = list(args.metrics)
    else:
        common = None
        for rows in files.values():
            keys = set(rows[next(iter(rows))])
            common = keys if common is None else common & keys
        metrics = sorted((common or set()) - excluded)

    event_ids = sorted(set.intersection(*(set(rows) for rows in files.values())))
    paired_rows = []
    metric_values: dict[str, tuple[np.ndarray, ...]] = {}
    for metric in metrics:
        values = []
        used_events = []
        for event_id in event_ids:
            row_values = [
                original_normal[event_id].get(metric),
                original_mean_only[event_id].get(metric),
                regional_normal[event_id].get(metric),
                regional_mean_only[event_id].get(metric),
            ]
            if all(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(float(value))
                for value in row_values
            ):
                values.append([float(value) for value in row_values])
                used_events.append(event_id)
        if not values:
            continue
        arr = np.asarray(values, dtype=float)
        original_delta = arr[:, 1] - arr[:, 0]
        regional_delta = arr[:, 3] - arr[:, 2]
        interaction = regional_delta - original_delta
        metric_values[metric] = (
            arr[:, 0],
            arr[:, 1],
            arr[:, 2],
            arr[:, 3],
            original_delta,
            regional_delta,
            interaction,
        )
        for event_id, values_row, orig_delta, reg_delta, effect in zip(
            used_events,
            arr,
            original_delta,
            regional_delta,
            interaction,
        ):
            paired_rows.append(
                {
                    "event_id": event_id,
                    "metric": metric,
                    "original_normal": values_row[0],
                    "original_mean_only": values_row[1],
                    "regional_normal": values_row[2],
                    "regional_mean_only": values_row[3],
                    "original_sampling_effect": orig_delta,
                    "regional_sampling_effect": reg_delta,
                    "interaction": effect,
                }
            )

    rng = np.random.default_rng(args.seed)
    summary_rows = []
    for metric, values in metric_values.items():
        (
            original_normal_values,
            original_mean_values,
            regional_normal_values,
            regional_mean_values,
            original_delta,
            regional_delta,
            interaction,
        ) = values
        n = len(interaction)
        indices = rng.integers(0, n, size=(args.n_bootstrap, n))
        bootstrap_means = interaction[indices].mean(axis=1)
        low, high = np.percentile(bootstrap_means, [2.5, 97.5])
        summary_rows.append(
            {
                "metric": metric,
                "n_events": n,
                "mean_original_normal": float(original_normal_values.mean()),
                "mean_original_mean_only": float(original_mean_values.mean()),
                "mean_regional_normal": float(regional_normal_values.mean()),
                "mean_regional_mean_only": float(regional_mean_values.mean()),
                "mean_original_sampling_effect": float(original_delta.mean()),
                "mean_regional_sampling_effect": float(regional_delta.mean()),
                "mean_interaction": float(interaction.mean()),
                "ci95_low": float(low),
                "ci95_high": float(high),
                "n_bootstrap": int(args.n_bootstrap),
                "seed": int(args.seed),
            }
        )
    if not summary_rows:
        raise SystemExit("no finite metric values found")
    pd.DataFrame(summary_rows).to_csv(args.out_csv, index=False)
    pd.DataFrame(paired_rows).to_csv(args.paired_csv, index=False)
    print(f"wrote {args.out_csv} ({len(summary_rows)} metrics)")
    print(f"wrote {args.paired_csv} ({len(paired_rows)} rows)")


if __name__ == "__main__":
    main()
