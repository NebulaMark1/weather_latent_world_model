#!/usr/bin/env python
"""Summarize all signed-projection metrics per direction and scale."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd


PROJECTIONS = (
    "mean",
    "left_minus_right",
    "top_minus_bottom",
    "center_minus_surround",
)
SCALES = (8, 16, 32, 64, 128)
BASE_FIELDS = (
    "analytic_nll",
    "analytic_crps",
    "analytic_mae",
    "analytic_mse",
    "analytic_predictive_variance",
    "analytic_coverage_0.5",
    "analytic_coverage_0.8",
    "analytic_coverage_0.9",
    "analytic_coverage_0.95",
    "analytic_interval_width_0.5",
    "analytic_interval_width_0.8",
    "analytic_interval_width_0.9",
    "analytic_interval_width_0.95",
    "spread_skill_ratio",
)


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
    return (
        (sum(values) / len(values), len(values))
        if values
        else (None, 0)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--entry",
        action="append",
        required=True,
        help="label|signed_events_jsonl",
    )
    parser.add_argument("--out-csv", required=True)
    parser.add_argument(
        "--projections",
        nargs="+",
        default=list(PROJECTIONS),
    )
    args = parser.parse_args()
    projections = tuple(args.projections)
    rows = []
    for entry in args.entry:
        label, path = entry.split("|", 1)
        data = _read(Path(path))
        for projection in projections:
            for scale in SCALES:
                prefix = f"{projection}_r{scale}"
                output = {
                    "model": label,
                    "projection": projection,
                    "scale": scale,
                    "n_events_total": len(data),
                    "n_events_target_valid": sum(
                        1
                        for row in data
                        if not bool(
                            row.get("target_completely_missing", False)
                        )
                    ),
                }
                for field in BASE_FIELDS:
                    key = f"{prefix}_{field}"
                    value, n_valid = _mean(data, key)
                    output[f"n_valid_{field}"] = n_valid
                    output[f"mean_{field}"] = value
                mae = output["mean_analytic_mae"]
                crps = output["mean_analytic_crps"]
                output["mean_mae_minus_crps"] = (
                    mae - crps
                    if mae is not None and crps is not None
                    else None
                )
                rows.append(output)
    pd.DataFrame(rows).to_csv(args.out_csv, index=False)
    print(f"wrote {args.out_csv} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
