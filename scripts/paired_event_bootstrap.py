#!/usr/bin/env python
"""Paired event-level bootstrap for two event-metric JSONL files."""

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
            if not line:
                continue
            row = json.loads(line)
            event_id = str(row["event_id"])
            if event_id in rows:
                raise SystemExit(
                    f"duplicate event_id {event_id!r} in {path}"
                )
            if "n_windows" not in row or "window_ids" not in row:
                raise SystemExit(
                    f"event {event_id!r} lacks n_windows/window_ids in {path}"
                )
            if int(row["n_windows"]) != len(row["window_ids"]):
                raise SystemExit(
                    f"event {event_id!r} n_windows={row['n_windows']} "
                    f"but has {len(row['window_ids'])} window_ids in {path}"
                )
            rows[event_id] = row
    return rows


def _validate_event_groups(
    first: dict[str, dict],
    second: dict[str, dict],
) -> None:
    if set(first) != set(second):
        only_first = sorted(set(first) - set(second))
        only_second = sorted(set(second) - set(first))
        raise SystemExit(
            "event_id groups differ; silent intersection is disabled. "
            f"only_first={only_first[:8]} ({len(only_first)}), "
            f"only_second={only_second[:8]} ({len(only_second)})"
        )
    for event_id in sorted(first):
        windows_first = sorted(
            str(value) for value in first[event_id].get("window_ids", [])
        )
        windows_second = sorted(
            str(value) for value in second[event_id].get("window_ids", [])
        )
        if not windows_first or not windows_second:
            raise SystemExit(
                f"event {event_id} is missing window_ids metadata"
            )
        if windows_first != windows_second:
            raise SystemExit(
                f"window_ids differ for event {event_id}: "
                f"{windows_first} vs {windows_second}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", required=True)
    parser.add_argument("--second", required=True)
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--paired-csv", required=True)
    parser.add_argument("--n-bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--metrics", nargs="*", default=None)
    args = parser.parse_args()

    first = _read(Path(args.first))
    second = _read(Path(args.second))
    _validate_event_groups(first, second)
    common = sorted(first)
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
        metrics = sorted(
            (set(first[common[0]]) & set(second[common[0]])) - excluded
        )

    paired_rows = []
    metric_values: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for metric in metrics:
        first_values = []
        second_values = []
        event_ids = []
        for event_id in common:
            a = first[event_id].get(metric)
            b = second[event_id].get(metric)
            if (
                a is None
                or b is None
                or not isinstance(a, (int, float))
                or not isinstance(b, (int, float))
                or not math.isfinite(float(a))
                or not math.isfinite(float(b))
            ):
                continue
            first_values.append(float(a))
            second_values.append(float(b))
            event_ids.append(event_id)
        if not first_values:
            continue
        a = np.asarray(first_values, dtype=float)
        b = np.asarray(second_values, dtype=float)
        metric_values[metric] = (a, b)
        for event_id, x, y in zip(event_ids, a, b):
            paired_rows.append(
                {
                    "event_id": event_id,
                    "metric": metric,
                    "first": x,
                    "second": y,
                    "delta_first_minus_second": x - y,
                }
            )

    rng = np.random.default_rng(args.seed)
    summary_rows = []
    for metric, (a, b) in metric_values.items():
        delta = a - b
        n = len(delta)
        indices = rng.integers(0, n, size=(args.n_bootstrap, n))
        bootstrap_means = delta[indices].mean(axis=1)
        low, high = np.percentile(bootstrap_means, [2.5, 97.5])
        summary_rows.append(
            {
                "metric": metric,
                "n_events": n,
                "mean_first": float(a.mean()),
                "mean_second": float(b.mean()),
                "mean_delta_first_minus_second": float(delta.mean()),
                "ci95_low": float(low),
                "ci95_high": float(high),
                "n_bootstrap": int(args.n_bootstrap),
                "seed": int(args.seed),
            }
        )
    if not summary_rows:
        raise SystemExit("no finite metric values found")
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(args.out_csv, index=False)
    pd.DataFrame(paired_rows).to_csv(args.paired_csv, index=False)
    print(f"wrote {args.out_csv} ({len(summary)} metrics)")
    print(f"wrote {args.paired_csv} ({len(paired_rows)} rows)")


if __name__ == "__main__":
    main()
