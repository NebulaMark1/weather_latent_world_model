#!/usr/bin/env python
"""Summarize the strict per-region variance-matching diagnostic."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


SIGNED = (
    "left_minus_right",
    "top_minus_bottom",
    "center_minus_surround",
)


def _bootstrap(
    delta: np.ndarray,
    rng: np.random.RandomState,
    n_bootstrap: int,
) -> tuple[float, float]:
    delta = np.asarray(delta, dtype=float)
    valid = np.isfinite(delta)
    delta = delta[valid]
    if not len(delta):
        return float("nan"), float("nan")
    indices = rng.randint(0, len(delta), size=(n_bootstrap, len(delta)))
    means = delta[indices].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events-csv", required=True)
    parser.add_argument("--rho-csv", required=True)
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-rho-csv", required=True)
    parser.add_argument("--n-bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    events = pd.read_csv(args.events_csv)
    rho = pd.read_csv(args.rho_csv)
    rng = np.random.RandomState(args.seed)
    rows = []
    details = {}
    for scale, group in events.groupby("scale"):
        pivot = group.pivot_table(
            index="event_id",
            columns=["projection", "variant"],
            values=[
                "crps",
                "predictive_variance",
                "coverage_0.5",
                "coverage_0.9",
            ],
            aggfunc="mean",
        )
        details[f"r{int(scale)}"] = {}
        # Composite signed metric: average over the three directions.
        for metric in (
            "crps",
            "predictive_variance",
            "coverage_0.5",
            "coverage_0.9",
        ):
            spatial = np.mean(
                [
                    pivot[(metric, projection, "spatial")]
                    for projection in SIGNED
                ],
                axis=0,
            )
            global_values = np.mean(
                [
                    pivot[
                        (
                            metric,
                            projection,
                            "region_matched_global",
                        )
                    ]
                    for projection in SIGNED
                ],
                axis=0,
            )
            delta = spatial - global_values
            lower, upper = _bootstrap(delta, rng, args.n_bootstrap)
            details[f"r{int(scale)}"][f"signed_{metric}"] = {
                "n_events": int(np.isfinite(delta).sum()),
                "spatial_mean": float(np.nanmean(spatial)),
                "global_mean": float(np.nanmean(global_values)),
                "spatial_minus_global": float(np.nanmean(delta)),
                "ci95_low": lower,
                "ci95_high": upper,
            }
            rows.append(
                {
                    "scale": int(scale),
                    "projection": "signed_composite",
                    "metric": metric,
                    **details[f"r{int(scale)}"][f"signed_{metric}"],
                }
            )
        for projection in SIGNED:
            for metric in (
                "crps",
                "predictive_variance",
                "coverage_0.5",
                "coverage_0.9",
            ):
                spatial = pivot[
                    (metric, projection, "spatial")
                ]
                global_values = pivot[
                    (
                        metric,
                        projection,
                        "region_matched_global",
                    )
                ]
                delta = spatial - global_values
                lower, upper = _bootstrap(
                    delta, rng, args.n_bootstrap
                )
                rows.append(
                    {
                        "scale": int(scale),
                        "projection": projection,
                        "metric": metric,
                        "n_events": int(np.isfinite(delta).sum()),
                        "spatial_mean": float(np.nanmean(spatial)),
                        "global_mean": float(np.nanmean(global_values)),
                        "spatial_minus_global": float(np.nanmean(delta)),
                        "ci95_low": lower,
                        "ci95_high": upper,
                    }
                )
    out = pd.DataFrame(rows)
    out.to_csv(args.out_csv, index=False)
    rho_summary = (
        rho.groupby("scale")
        .agg(
            n_events=("event_id", "count"),
            rho_mean=("rho_mean", "mean"),
            rho_min=("rho_min", "min"),
            rho_max=("rho_max", "max"),
            rho_q25=("rho_mean", lambda values: float(np.quantile(values, 0.25))),
            rho_median=("rho_mean", "median"),
            rho_q75=("rho_mean", lambda values: float(np.quantile(values, 0.75))),
            bad_components=("bad_components", "sum"),
            metric_valid_regions=("metric_valid_regions", "sum"),
        )
        .reset_index()
    )
    rho_summary.to_csv(args.out_rho_csv, index=False)
    payload = {
        "n_bootstrap": args.n_bootstrap,
        "seed": args.seed,
        "details": details,
        "rho_by_scale": rho_summary.to_dict(orient="records"),
        "note": (
            "Per-region rho is computed from regional-mean conditional "
            "variances, then reused for the three signed projections. This "
            "is a diagnostic control, not a single unified generative model."
        ),
    }
    Path(args.out_json).write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {args.out_csv}")


if __name__ == "__main__":
    main()
