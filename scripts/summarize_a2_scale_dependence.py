#!/usr/bin/env python
"""Summarize A2 mean-projection metrics across noise scales and rho values."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rho-file",
        action="append",
        nargs=2,
        metavar=("RHO", "PATH"),
        required=True,
    )
    parser.add_argument(
        "--scales", nargs="+", type=int, default=[8, 16, 32, 64, 128]
    )
    parser.add_argument("--out-csv", required=True)
    args = parser.parse_args()
    rows = []
    for rho, path in args.rho_file:
        data = _read(Path(path))
        for scale in args.scales:
            prefix = f"mean_r{scale}"
            crps = []
            coverage = []
            spread = []
            for row in data:
                value = row.get(f"{prefix}_analytic_crps")
                cov = row.get(f"{prefix}_analytic_coverage_0.9")
                sp = row.get(f"{prefix}_spread_skill_ratio")
                if (
                    isinstance(value, (int, float))
                    and math.isfinite(float(value))
                    and isinstance(cov, (int, float))
                    and math.isfinite(float(cov))
                    and isinstance(sp, (int, float))
                    and math.isfinite(float(sp))
                ):
                    crps.append(float(value))
                    coverage.append(float(cov))
                    spread.append(float(sp))
            rows.append(
                {
                    "rho": float(rho),
                    "scale": int(scale),
                    "n_events": len(data),
                    "n_valid": len(crps),
                    "mean_analytic_crps": (
                        sum(crps) / len(crps) if crps else None
                    ),
                    "mean_analytic_coverage_0.9": (
                        sum(coverage) / len(coverage)
                        if coverage
                        else None
                    ),
                    "mean_analytic_spread_skill": (
                        sum(spread) / len(spread) if spread else None
                    ),
                }
            )
    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
