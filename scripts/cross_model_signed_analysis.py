#!/usr/bin/env python
"""Cross-model signed-composite and signed-projection CRPS analysis."""

from __future__ import annotations

import argparse
import itertools
import math
from pathlib import Path

import numpy as np
import pandas as pd

from paired_event_bootstrap import _read


PROJECTIONS = (
    "left_minus_right",
    "top_minus_bottom",
    "center_minus_surround",
)
SCALES = (8, 16, 32, 64, 128)
SIGNED_CRPS = tuple(
    f"{projection}_r{scale}_analytic_crps"
    for projection in PROJECTIONS
    for scale in SCALES
)


def _values(rows: dict[str, dict], metric: str) -> np.ndarray:
    values = []
    for event_id in sorted(rows):
        value = rows[event_id].get(metric)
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
        help="label|composite_jsonl|signed_events_jsonl",
    )
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--n-bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    models = {}
    for entry in args.entry:
        label, composite_path, signed_path = entry.split("|")
        composite_rows = _read(Path(composite_path))
        signed_rows = _read(Path(signed_path))
        if set(composite_rows) != set(signed_rows):
            raise SystemExit(
                f"event sets differ for {label}: composite vs signed"
            )
        for event_id in composite_rows:
            if sorted(composite_rows[event_id]["window_ids"]) != sorted(
                signed_rows[event_id]["window_ids"]
            ):
                raise SystemExit(
                    f"window_ids differ for {label} event {event_id}"
                )
        models[label] = {
            "composite": composite_rows,
            "signed": signed_rows,
        }
    baseline_label = next(iter(models))
    baseline_events = set(models[baseline_label]["composite"])
    baseline_windows = {
        event_id: sorted(models[baseline_label]["composite"][event_id]["window_ids"])
        for event_id in baseline_events
    }
    for label, data in models.items():
        events = set(data["composite"])
        if events != baseline_events:
            raise SystemExit(f"event set differs for {label}")
        for event_id in baseline_events:
            if sorted(data["composite"][event_id]["window_ids"]) != baseline_windows[event_id]:
                raise SystemExit(
                    f"window_ids differ for {label} event {event_id}"
                )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    absolute_rows = []
    for label, data in models.items():
        values = _values(data["composite"], "signed_composite_analytic_crps")
        n = len(values)
        indices = rng.integers(0, n, size=(args.n_bootstrap, n))
        means = values[indices].mean(axis=1)
        absolute_rows.append(
            {
                "model": label,
                "n_events": n,
                "mean_signed_composite_analytic_crps": float(values.mean()),
                "ci95_low": float(np.percentile(means, 2.5)),
                "ci95_high": float(np.percentile(means, 97.5)),
                "n_bootstrap": int(args.n_bootstrap),
                "seed": int(args.seed),
            }
        )

    crps_rows = []
    for label, data in models.items():
        for metric in SIGNED_CRPS:
            values = _values(data["signed"], metric)
            crps_rows.append(
                {
                    "model": label,
                    "metric": metric,
                    "n_events": len(values),
                    "mean_analytic_crps": (
                        float(values.mean()) if len(values) else None
                    ),
                }
            )

    pairwise_rows = []
    for first, second in itertools.combinations(models, 2):
        for metric in ("signed_composite_analytic_crps",) + SIGNED_CRPS:
            first_rows = models[first]["composite" if metric == "signed_composite_analytic_crps" else "signed"]
            second_rows = models[second]["composite" if metric == "signed_composite_analytic_crps" else "signed"]
            a_values = []
            b_values = []
            for event_id in sorted(baseline_events):
                a = first_rows[event_id].get(metric)
                b = second_rows[event_id].get(metric)
                if (
                    isinstance(a, (int, float))
                    and isinstance(b, (int, float))
                    and not isinstance(a, bool)
                    and not isinstance(b, bool)
                    and math.isfinite(float(a))
                    and math.isfinite(float(b))
                ):
                    a_values.append(float(a))
                    b_values.append(float(b))
            if not a_values:
                continue
            a = np.asarray(a_values, dtype=float)
            b = np.asarray(b_values, dtype=float)
            delta = a - b
            n = len(delta)
            indices = rng.integers(0, n, size=(args.n_bootstrap, n))
            means = delta[indices].mean(axis=1)
            pairwise_rows.append(
                {
                    "first": first,
                    "second": second,
                    "metric": metric,
                    "n_events": n,
                    "mean_first": float(a.mean()),
                    "mean_second": float(b.mean()),
                    "mean_delta_first_minus_second": float(delta.mean()),
                    "ci95_low": float(np.percentile(means, 2.5)),
                    "ci95_high": float(np.percentile(means, 97.5)),
                    "n_bootstrap": int(args.n_bootstrap),
                    "seed": int(args.seed),
                }
            )

    pd.DataFrame(absolute_rows).to_csv(
        out_dir / "cross_model_signed_composite_absolute.csv", index=False
    )
    pd.DataFrame(crps_rows).to_csv(
        out_dir / "cross_model_signed_crps_means.csv", index=False
    )
    pd.DataFrame(pairwise_rows).to_csv(
        out_dir / "cross_model_signed_pairwise.csv", index=False
    )
    print(
        f"wrote {len(absolute_rows)} absolute rows, "
        f"{len(crps_rows)} CRPS rows, {len(pairwise_rows)} pairwise rows"
    )


if __name__ == "__main__":
    main()
