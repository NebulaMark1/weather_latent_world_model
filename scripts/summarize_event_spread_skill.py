#!/usr/bin/env python
"""Summarize per-event spread-skill with root-of-mean diagnostics."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


def _read(path: Path) -> list[dict]:
    rows = []
    seen = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            event_id = str(row["event_id"])
            if event_id in seen:
                raise SystemExit(
                    f"duplicate event_id {event_id!r} in {path}"
                )
            seen.add(event_id)
            rows.append(row)
    return rows


def _finite_values(rows: list[dict], key: str) -> np.ndarray:
    values = []
    for row in rows:
        value = row.get(key)
        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        ):
            values.append(float(value))
    return np.asarray(values, dtype=float)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--entry",
        action="append",
        required=True,
        help="label|event_metrics_jsonl",
    )
    parser.add_argument(
        "--scales", nargs="+", type=int, default=[8, 16, 32, 64, 128]
    )
    parser.add_argument("--out-csv", required=True)
    args = parser.parse_args()
    rows = []
    for entry in args.entry:
        label, path = entry.split("|", 1)
        data = _read(Path(path))
        for scale in args.scales:
            empirical = _finite_values(
                data, f"spread_skill_ratio_r{scale}"
            )
            analytic = _finite_values(
                data, f"analytic_spread_skill_ratio_r{scale}"
            )
            empirical_variance = _finite_values(
                data, f"total_variance_r{scale}"
            )
            empirical_mse = _finite_values(data, f"mse_r{scale}")
            analytic_variance = _finite_values(
                data, f"analytic_predictive_variance_r{scale}"
            )
            analytic_mse = _finite_values(
                data, f"analytic_squared_error_r{scale}"
            )
            empirical_root = (
                math.sqrt(
                    float(empirical_variance.mean())
                    / float(empirical_mse.mean())
                )
                if len(empirical_variance) and len(empirical_mse)
                and empirical_mse.mean() > 0
                else None
            )
            analytic_root = (
                math.sqrt(
                    float(analytic_variance.mean())
                    / float(analytic_mse.mean())
                )
                if len(analytic_variance) and len(analytic_mse)
                and analytic_mse.mean() > 0
                else None
            )
            rows.append(
                {
                    "model": label,
                    "scale": int(scale),
                    "n_events": len(data),
                    "n_valid_empirical": int(len(empirical)),
                    "mean_event_spread_skill_ratio": (
                        float(empirical.mean()) if len(empirical) else None
                    ),
                    "median_event_spread_skill_ratio": (
                        float(np.median(empirical))
                        if len(empirical)
                        else None
                    ),
                    "root_mean_variance_over_mean_mse": empirical_root,
                    "n_valid_analytic": int(len(analytic)),
                    "mean_event_analytic_spread_skill_ratio": (
                        float(analytic.mean()) if len(analytic) else None
                    ),
                    "median_event_analytic_spread_skill_ratio": (
                        float(np.median(analytic))
                        if len(analytic)
                        else None
                    ),
                    "root_mean_predictive_variance_over_mean_mse": (
                        analytic_root
                    ),
                }
            )
    pd.DataFrame(rows).to_csv(args.out_csv, index=False)
    print(f"wrote {args.out_csv} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
