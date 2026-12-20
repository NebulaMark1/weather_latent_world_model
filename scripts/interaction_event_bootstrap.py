#!/usr/bin/env python
"""Paired event-level bootstrap for a 2x2 regional-supervision interaction."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


def _read(path: Path) -> dict[str, dict]:
    rows = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                row = json.loads(line)
                event_id = str(row["event_id"])
                if event_id in rows:
                    raise SystemExit(
                        f"duplicate event_id {event_id!r} in {path}"
                    )
                if "n_windows" not in row or "window_ids" not in row:
                    raise SystemExit(
                        f"event {event_id!r} lacks n_windows/window_ids "
                        f"in {path}"
                    )
                if int(row["n_windows"]) != len(row["window_ids"]):
                    raise SystemExit(
                        f"event {event_id!r} n_windows={row['n_windows']} "
                        f"but has {len(row['window_ids'])} window_ids "
                        f"in {path}"
                    )
                rows[event_id] = row
    return rows


def _validate_four_groups(
    files: dict[str, dict[str, dict]],
) -> None:
    names = list(files)
    baseline = files[names[0]]
    for name in names[1:]:
        current = files[name]
        if set(current) != set(baseline):
            only_base = sorted(set(baseline) - set(current))
            only_cur = sorted(set(current) - set(baseline))
            raise SystemExit(
                f"event_id groups differ between {names[0]} and {name}; "
                f"only_base={only_base[:8]} ({len(only_base)}), "
                f"only_current={only_cur[:8]} ({len(only_cur)})"
            )
    for event_id in sorted(baseline):
        reference = sorted(
            str(value)
            for value in baseline[event_id].get("window_ids", [])
        )
        if not reference:
            raise SystemExit(
                f"event {event_id} is missing window_ids metadata"
            )
        for name in names[1:]:
            current = sorted(
                str(value)
                for value in files[name][event_id].get(
                    "window_ids", []
                )
            )
            if current != reference:
                raise SystemExit(
                    f"window_ids differ for event {event_id} between "
                    f"{names[0]} and {name}"
                )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--c-original", required=True)
    parser.add_argument("--c-region", required=True)
    parser.add_argument("--noload-original", required=True)
    parser.add_argument("--noload-region", required=True)
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--paired-csv", required=True)
    parser.add_argument("--n-bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--metrics", nargs="*", default=None)
    args = parser.parse_args()

    c_original = _read(Path(args.c_original))
    c_region = _read(Path(args.c_region))
    n_original = _read(Path(args.noload_original))
    n_region = _read(Path(args.noload_region))
    _validate_four_groups(
        {
            "c_original": c_original,
            "c_region": c_region,
            "noload_original": n_original,
            "noload_region": n_region,
        }
    )
    excluded = {"event_id", "n_windows", "window_ids", "model_type",
                "shared_noise_rho", "correlation_length", "noise_config",
                "global_rho_per_scale", "target_completely_missing",
                "future_valid_pixels_total", "future_vil_missing_fraction",
                "missing_reason"}
    if args.metrics:
        metrics = list(args.metrics)
    else:
        base = set(c_original[next(iter(c_original))])
        metrics = sorted(
            base
            & set(c_region[next(iter(c_region))])
            & set(n_original[next(iter(n_original))])
            & set(n_region[next(iter(n_region))])
            - excluded
        )

    paired_rows = []
    metric_values: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for metric in metrics:
        values = []
        event_ids = []
        for event_id in sorted(
            set(c_original)
            & set(c_region)
            & set(n_original)
            & set(n_region)
        ):
            row_values = [
                c_original[event_id].get(metric),
                c_region[event_id].get(metric),
                n_original[event_id].get(metric),
                n_region[event_id].get(metric),
            ]
            if all(
                isinstance(value, (int, float))
                and math.isfinite(float(value))
                for value in row_values
            ):
                values.append([float(value) for value in row_values])
                event_ids.append(event_id)
        if not values:
            continue
        arr = np.asarray(values, dtype=float)
        metric_values[metric] = (
            arr[:, 0],
            arr[:, 1],
            arr[:, 2],
            arr[:, 3],
        )
        for event_id, row in zip(event_ids, arr):
            paired_rows.append(
                {
                    "event_id": event_id,
                    "metric": metric,
                    "c_original": row[0],
                    "c_region": row[1],
                    "noload_original": row[2],
                    "noload_region": row[3],
                    "c_delta": row[1] - row[0],
                    "noload_delta": row[3] - row[2],
                    "interaction": (row[1] - row[0]) - (row[3] - row[2]),
                }
            )

    rng = np.random.default_rng(args.seed)
    summary_rows = []
    for metric, (c0, c1, n0, n1) in metric_values.items():
        interaction = (c1 - c0) - (n1 - n0)
        n = len(interaction)
        indices = rng.integers(0, n, size=(args.n_bootstrap, n))
        bootstrap_means = interaction[indices].mean(axis=1)
        low, high = np.percentile(bootstrap_means, [2.5, 97.5])
        summary_rows.append(
            {
                "metric": metric,
                "n_events": n,
                "mean_c_original": float(c0.mean()),
                "mean_c_region": float(c1.mean()),
                "mean_noload_original": float(n0.mean()),
                "mean_noload_region": float(n1.mean()),
                "mean_c_delta": float((c1 - c0).mean()),
                "mean_noload_delta": float((n1 - n0).mean()),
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
