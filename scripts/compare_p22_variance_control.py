#!/usr/bin/env python
"""Compare P2.1 spatial vs the per-scale variance-matched global control."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from paired_event_bootstrap import _read


SIGNED = (
    "left_minus_right",
    "top_minus_bottom",
    "center_minus_surround",
)
SCALES = (8, 16, 32, 64, 128)


def _metrics(rows: dict[str, dict]) -> dict[str, dict[str, float]]:
    output = {}
    for scale in SCALES:
        regional_crps = []
        regional_pvar = []
        regional_cov = {level: [] for level in (0.5, 0.8, 0.9, 0.95)}
        signed_crps = []
        signed_pvar = []
        signed_cov = {level: [] for level in (0.5, 0.8, 0.9, 0.95)}
        for row in rows.values():
            value = row.get(f"mean_r{scale}_analytic_crps")
            if isinstance(value, (int, float)):
                regional_crps.append(float(value))
                regional_pvar.append(
                    float(row[f"mean_r{scale}_analytic_predictive_variance"])
                )
                for level in regional_cov:
                    regional_cov[level].append(
                        float(
                            row[
                                f"mean_r{scale}_analytic_coverage_{level:g}"
                            ]
                        )
                    )
            crps_values = []
            pvar_values = []
            cov_values = {level: [] for level in signed_cov}
            for projection in SIGNED:
                crps_values.append(
                    float(
                        row[
                            f"{projection}_r{scale}_analytic_crps"
                        ]
                    )
                )
                pvar_values.append(
                    float(
                        row[
                            f"{projection}_r{scale}_analytic_predictive_variance"
                        ]
                    )
                )
                for level in signed_cov:
                    cov_values[level].append(
                        float(
                            row[
                                f"{projection}_r{scale}_analytic_coverage_{level:g}"
                            ]
                        )
                    )
            if crps_values:
                signed_crps.append(float(np.mean(crps_values)))
                signed_pvar.append(float(np.mean(pvar_values)))
                for level in signed_cov:
                    signed_cov[level].append(
                        float(np.mean(cov_values[level]))
                    )
        output[f"r{scale}"] = {
            "regional_crps": regional_crps,
            "regional_pvar": regional_pvar,
            **{
                f"regional_coverage_{level:g}": regional_cov[level]
                for level in regional_cov
            },
            "signed_crps": signed_crps,
            "signed_pvar": signed_pvar,
            **{
                f"signed_coverage_{level:g}": signed_cov[level]
                for level in signed_cov
            },
        }
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--availability-csv", required=True)
    parser.add_argument("--spatial-signed", required=True)
    parser.add_argument("--global-signed", required=True)
    parser.add_argument("--spatial-label", default="P21_spatial")
    parser.add_argument("--global-label", default="variance_matched_global")
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--n-bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    availability = pd.read_csv(args.availability_csv)
    valid_ids = {
        str(event_id)
        for event_id, group in availability.groupby("event_id")
        if not bool(group["target_completely_missing"].astype(bool).all())
    }
    spatial = {
        str(event_id): row
        for event_id, row in _read(Path(args.spatial_signed)).items()
        if str(event_id) in valid_ids
    }
    global_rows = {
        str(event_id): row
        for event_id, row in _read(Path(args.global_signed)).items()
        if str(event_id) in valid_ids
    }
    if set(spatial) != set(global_rows):
        raise SystemExit("spatial/global event sets differ after filtering")
    spatial_metrics = _metrics(spatial)
    global_metrics = _metrics(global_rows)
    rng = np.random.default_rng(args.seed)
    event_ids = sorted(spatial)
    indices = rng.integers(
        0, len(event_ids), size=(args.n_bootstrap, len(event_ids))
    )
    rows = []
    detail = {}
    for scale in SCALES:
        key = f"r{scale}"
        detail[key] = {}
        for metric in (
            "regional_crps",
            "regional_pvar",
            "signed_crps",
            "signed_pvar",
            "regional_coverage_0.5",
            "regional_coverage_0.8",
            "regional_coverage_0.9",
            "regional_coverage_0.95",
            "signed_coverage_0.5",
            "signed_coverage_0.8",
            "signed_coverage_0.9",
            "signed_coverage_0.95",
        ):
            first = np.asarray(spatial_metrics[key][metric], dtype=float)
            second = np.asarray(global_metrics[key][metric], dtype=float)
            delta = first - second
            boot = delta[indices].mean(axis=1)
            row = {
                "scale": scale,
                "metric": metric,
                "n_events": len(delta),
                "spatial_mean": float(first.mean()),
                "global_mean": float(second.mean()),
                "spatial_minus_global": float(delta.mean()),
                "ci95_low": float(np.percentile(boot, 2.5)),
                "ci95_high": float(np.percentile(boot, 97.5)),
            }
            rows.append(row)
            detail[key][metric] = row
    pd.DataFrame(rows).to_csv(args.out_csv, index=False)
    Path(args.out_json).write_text(
        json.dumps(
            {
                "spatial_label": args.spatial_label,
                "global_label": args.global_label,
                "n_events": len(event_ids),
                "n_bootstrap": args.n_bootstrap,
                "seed": args.seed,
                "details": detail,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote {args.out_csv}")


if __name__ == "__main__":
    main()
