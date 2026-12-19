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
            rows[str(row["event_id"])] = row
    return rows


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
    common = sorted(set(first) & set(second))
    if not common:
        raise SystemExit("no common event_id values")
    excluded = {"event_id", "n_windows", "window_ids"}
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
