#!/usr/bin/env python
"""Select shared-noise rho on calibration files by mean regional CRPS."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-dir", required=True)
    parser.add_argument("--scales", nargs="+", type=int, default=[8, 32, 64])
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    rows = []
    candidates = [
        path
        for path in Path(args.calibration_dir).glob("rho*.json")
        if "selection" not in path.stem
    ]
    for path in sorted(
        candidates,
        key=lambda path: float(path.stem[3:]),
    ):
        rho = float(path.stem[3:])
        data = json.loads(path.read_text(encoding="utf-8"))
        pm = data["probabilistic_metrics"]
        regional = []
        coverage = []
        spread = []
        for scale in args.scales:
            analytic = pm["regional_analytic"]["results"][str(scale)][
                "full"
            ]["overall"]
            regional.append(float(analytic["analytic_crps"]))
            coverage.append(float(analytic["analytic_coverage_0.9"]))
            spread.append(
                float(analytic.get("analytic_spread_skill_ratio", "nan"))
            )
        rows.append(
            {
                "rho": rho,
                "mean_analytic_crps": sum(regional) / len(regional),
                "r64_analytic_crps": regional[-1],
                "r64_analytic_coverage_0.9": coverage[-1],
                "r64_analytic_spread_skill": spread[-1],
                "n_windows": data.get("n_windows"),
            }
        )
    if not rows:
        raise SystemExit("no calibration files found")
    rows.sort(key=lambda row: row["mean_analytic_crps"])
    selected = rows[0]
    import pandas as pd

    pd.DataFrame(rows).to_csv(args.out_csv, index=False)
    Path(args.out_json).write_text(
        json.dumps(
            {
                "selection_criterion": (
                    "minimum mean analytic regional CRPS over scales "
                    f"{args.scales}"
                ),
                "selected": selected,
                "candidates": rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(selected, indent=2))


if __name__ == "__main__":
    main()
