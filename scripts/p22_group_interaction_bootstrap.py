#!/usr/bin/env python
"""Paired event bootstrap for intensity and lead-group CRPS interactions."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _bootstrap_ci(
    values: np.ndarray,
    *,
    n_bootstrap: int,
    seed: int,
) -> tuple[float, float, float]:
    if not len(values):
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    indices = rng.integers(
        0, len(values), size=(n_bootstrap, len(values))
    )
    means = values[indices].mean(axis=1)
    return (
        float(values.mean()),
        float(np.percentile(means, 2.5)),
        float(np.percentile(means, 97.5)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-event-csv", required=True)
    parser.add_argument("--first-label", required=True)
    parser.add_argument("--second-label", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--n-bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    table = pd.read_csv(args.per_event_csv)
    first = table[table["config"] == args.first_label]
    second = table[table["config"] == args.second_label]
    if first.empty or second.empty:
        raise SystemExit("missing config label in per-event diagnostics")
    merged = first.merge(
        second,
        on=["event_id", "scale", "intensity_label"],
        suffixes=("_first", "_second"),
    )
    if merged.empty:
        raise SystemExit("no paired rows across configs")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lead_rows = []
    for scale, group in merged.groupby("scale"):
        for lead_index in range(3):
            metric = f"crps_lead_{lead_index}"
            if f"{metric}_first" not in group or f"{metric}_second" not in group:
                continue
            first_values = group[f"{metric}_first"].to_numpy(
                dtype=float
            )
            second_values = group[f"{metric}_second"].to_numpy(
                dtype=float
            )
            complete = np.isfinite(first_values) & np.isfinite(
                second_values
            )
            delta = first_values[complete] - second_values[complete]
            if not len(delta):
                continue
            mean, low, high = _bootstrap_ci(
                delta,
                n_bootstrap=args.n_bootstrap,
                seed=args.seed + int(scale) * 10 + lead_index,
            )
            lead_rows.append(
                {
                    "scope": "lead_group",
                    "scale": int(scale),
                    "group": f"lead_{lead_index + 1}_{(lead_index + 1) * 4}",
                    "n_events": int(len(delta)),
                    "mean_delta_first_minus_second": mean,
                    "ci95_low": low,
                    "ci95_high": high,
                    "first_better_frequency": float(np.mean(delta < 0.0)),
                }
            )
    intensity_rows = []
    for scale, group in merged.groupby("scale"):
        for label in ("high_intensity", "low_intensity"):
            subset = group[group["intensity_label"] == label]
            if subset.empty:
                continue
            delta = (
                subset["crps_first"].to_numpy(dtype=float)
                - subset["crps_second"].to_numpy(dtype=float)
            )
            mean, low, high = _bootstrap_ci(
                delta,
                n_bootstrap=args.n_bootstrap,
                seed=args.seed + int(scale) * 10 + (0 if label == "high_intensity" else 1),
            )
            intensity_rows.append(
                {
                    "scope": "intensity_group",
                    "scale": int(scale),
                    "group": label,
                    "n_events": int(len(delta)),
                    "mean_delta_first_minus_second": mean,
                    "ci95_low": low,
                    "ci95_high": high,
                    "first_better_frequency": float(np.mean(delta < 0.0)),
                }
            )
        high = group[group["intensity_label"] == "high_intensity"]
        low = group[group["intensity_label"] == "low_intensity"]
        if not high.empty and not low.empty:
            high_delta = (
                high["crps_first"].to_numpy(dtype=float)
                - high["crps_second"].to_numpy(dtype=float)
            )
            low_delta = (
                low["crps_first"].to_numpy(dtype=float)
                - low["crps_second"].to_numpy(dtype=float)
            )
            rng = np.random.default_rng(args.seed + int(scale) * 10 + 2)
            n_boot = args.n_bootstrap
            high_boot = high_delta[
                rng.integers(
                    0, len(high_delta), size=(n_boot, len(high_delta))
                )
            ].mean(axis=1)
            low_boot = low_delta[
                rng.integers(
                    0, len(low_delta), size=(n_boot, len(low_delta))
                )
            ].mean(axis=1)
            diff = high_boot - low_boot
            intensity_rows.append(
                {
                    "scope": "intensity_difference",
                    "scale": int(scale),
                    "group": "high_minus_low",
                    "n_events": int(len(high_delta) + len(low_delta)),
                    "mean_delta_first_minus_second": float(
                        high_delta.mean() - low_delta.mean()
                    ),
                    "ci95_low": float(np.percentile(diff, 2.5)),
                    "ci95_high": float(np.percentile(diff, 97.5)),
                    "first_better_frequency": float("nan"),
                }
            )
    pd.DataFrame(lead_rows).to_csv(
        out_dir / "lead_group_delta.csv", index=False
    )
    pd.DataFrame(intensity_rows).to_csv(
        out_dir / "intensity_group_delta.csv", index=False
    )
    print(
        f"wrote {len(lead_rows)} lead rows and "
        f"{len(intensity_rows)} intensity rows"
    )


if __name__ == "__main__":
    main()
