#!/usr/bin/env python
"""Summarize mean and uncertainty contributions for signed projections."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd


PROJECTIONS = (
    "left_minus_right",
    "top_minus_bottom",
    "center_minus_surround",
)
SCALES = (8, 16, 32, 64, 128)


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


def _mean(rows: list[dict], key: str) -> tuple[float | None, int]:
    values = []
    for row in rows:
        value = row.get(key)
        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        ):
            values.append(float(value))
    return ((sum(values) / len(values), len(values)) if values else (None, 0))


def _mean_diff(
    rows: list[dict], first_key: str, second_key: str
) -> tuple[float | None, int]:
    values = []
    for row in rows:
        first = row.get(first_key)
        second = row.get(second_key)
        if (
            isinstance(first, (int, float))
            and isinstance(second, (int, float))
            and not isinstance(first, bool)
            and not isinstance(second, bool)
            and math.isfinite(float(first))
            and math.isfinite(float(second))
        ):
            values.append(float(first) - float(second))
    return ((sum(values) / len(values), len(values)) if values else (None, 0))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--entry",
        action="append",
        required=True,
        help="label|signed_events_jsonl",
    )
    parser.add_argument("--out-csv", required=True)
    args = parser.parse_args()
    rows = []
    for entry in args.entry:
        label, path = entry.split("|", 1)
        data = _read(Path(path))
        for projection in PROJECTIONS:
            for scale in SCALES:
                prefix = f"{projection}_r{scale}"
                mae, n_mae = _mean(data, f"{prefix}_analytic_mae")
                mse, n_mse = _mean(data, f"{prefix}_analytic_mse")
                crps, n_crps = _mean(data, f"{prefix}_analytic_crps")
                variance, n_var = _mean(
                    data, f"{prefix}_analytic_predictive_variance"
                )
                cov90, n_cov90 = _mean(
                    data, f"{prefix}_analytic_coverage_0.9"
                )
                cov50, n_cov50 = _mean(
                    data, f"{prefix}_analytic_coverage_0.5"
                )
                gain, n_gain = _mean_diff(
                    data,
                    f"{prefix}_analytic_mae",
                    f"{prefix}_analytic_crps",
                )
                rows.append(
                    {
                        "model": label,
                        "projection": projection,
                        "scale": scale,
                        "n_events": len(data),
                        "n_valid_mae": n_mae,
                        "mean_analytic_mae": mae,
                        "n_valid_mse": n_mse,
                        "mean_analytic_mse": mse,
                        "n_valid_crps": n_crps,
                        "mean_analytic_crps": crps,
                        "n_valid_predictive_variance": n_var,
                        "mean_analytic_predictive_variance": variance,
                        "n_valid_coverage_0.9": n_cov90,
                        "mean_analytic_coverage_0.9": cov90,
                        "n_valid_coverage_0.5": n_cov50,
                        "mean_analytic_coverage_0.5": cov50,
                        "n_valid_mae_minus_crps": n_gain,
                        "mean_mae_minus_analytic_crps": gain,
                    }
                )
    pd.DataFrame(rows).to_csv(args.out_csv, index=False)
    print(f"wrote {args.out_csv} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
