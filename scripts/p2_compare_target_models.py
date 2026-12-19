#!/usr/bin/env python
"""Paired target comparison for P2 shared-noise evaluation."""

from __future__ import annotations

import argparse
import itertools
import math
from pathlib import Path

import numpy as np
import pandas as pd

from paired_event_bootstrap import _read


EVENT_METRICS = (
    "mse",
    "mae",
    "mixture_nll",
    "crps_ensemble",
    *(f"analytic_crps_r{scale}" for scale in (8, 16, 32, 64, 128)),
    *(
        f"analytic_coverage_{level:g}_r{scale}"
        for level in (0.5, 0.8, 0.9, 0.95)
        for scale in (8, 16, 32, 64, 128)
    ),
    *(
        f"analytic_spread_skill_ratio_r{scale}"
        for scale in (8, 16, 32, 64, 128)
    ),
    *(
        f"analytic_predictive_variance_r{scale}"
        for scale in (8, 16, 32, 64, 128)
    ),
)
SIGNED_METRICS = (
    "signed_composite_analytic_crps",
    "signed_composite_analytic_mae",
    "signed_composite_g",
)
REGIONAL_COMPOSITE_SCALES = (8, 32, 64)
REGIONAL_COMPOSITE_KEY = "regional_crps_composite"


def _finite_values(rows: dict[str, dict], metric: str) -> np.ndarray:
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


def _root_ratio(
    rows: dict[str, dict], scale: int
) -> float | None:
    variance = _finite_values(
        rows, f"analytic_predictive_variance_r{scale}"
    )
    mse = _finite_values(rows, f"analytic_squared_error_r{scale}")
    if not len(variance) or not len(mse) or mse.mean() <= 0:
        return None
    return float(math.sqrt(variance.mean() / mse.mean()))


def _paired_values(
    first: dict[str, dict],
    second: dict[str, dict],
    metric: str,
) -> tuple[np.ndarray, np.ndarray]:
    first_values = []
    second_values = []
    for event_id in sorted(set(first) & set(second)):
        a = first[event_id].get(metric)
        b = second[event_id].get(metric)
        if (
            isinstance(a, (int, float))
            and isinstance(b, (int, float))
            and not isinstance(a, bool)
            and not isinstance(b, bool)
            and math.isfinite(float(a))
            and math.isfinite(float(b))
        ):
            first_values.append(float(a))
            second_values.append(float(b))
    return (
        np.asarray(first_values, dtype=float),
        np.asarray(second_values, dtype=float),
    )


def _regional_composite_values(
    rows: dict[str, dict],
) -> np.ndarray:
    values = []
    for event_id in sorted(rows):
        scale_values = []
        for scale in REGIONAL_COMPOSITE_SCALES:
            value = rows[event_id].get(f"analytic_crps_r{scale}")
            if value is not None:
                scale_values.append(value)
        if len(scale_values) != len(REGIONAL_COMPOSITE_SCALES):
            continue
        if all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
            for value in scale_values
        ):
            values.append(float(sum(scale_values) / len(scale_values)))
    return np.asarray(values, dtype=float)


def _bootstrap_mean(
    values: np.ndarray,
    *,
    n_bootstrap: int,
    seed: int,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(values)
    indices = rng.integers(0, n, size=(n_bootstrap, n))
    means = values[indices].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--entry",
        action="append",
        required=True,
        help="label|events_jsonl|signed_events_jsonl|composite_jsonl",
    )
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--n-bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    models = {}
    for entry in args.entry:
        label, event_path, signed_path, composite_path = entry.split("|")
        events = _read(Path(event_path))
        signed = _read(Path(signed_path))
        composite = _read(Path(composite_path))
        event_ids = set(events)
        if set(signed) != event_ids or set(composite) != event_ids:
            raise SystemExit(f"event sets differ for {label}")
        reference_windows = {
            event_id: sorted(events[event_id]["window_ids"])
            for event_id in event_ids
        }
        for name, rows in (
            ("signed", signed),
            ("composite", composite),
        ):
            if set(rows) != event_ids:
                raise SystemExit(f"{name} event set differs for {label}")
            for event_id in event_ids:
                if sorted(rows[event_id]["window_ids"]) != reference_windows[event_id]:
                    raise SystemExit(
                        f"{name} window_ids differ for {label} {event_id}"
                    )
        models[label] = {
            "events": events,
            "signed": signed,
            "composite": composite,
        }

    baseline_label = next(iter(models))
    baseline_ids = set(models[baseline_label]["events"])
    baseline_windows = {
        event_id: sorted(
            models[baseline_label]["events"][event_id]["window_ids"]
        )
        for event_id in baseline_ids
    }
    for label, data in models.items():
        if set(data["events"]) != baseline_ids:
            raise SystemExit(f"event set differs for {label}")
        for event_id in baseline_ids:
            if sorted(data["events"][event_id]["window_ids"]) != baseline_windows[event_id]:
                raise SystemExit(
                    f"window_ids differ for {label} event {event_id}"
                )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    for label, data in models.items():
        events = data["events"]
        summary = {
            "model": label,
            "n_events_total": len(events),
            "n_events_target_valid": sum(
                1
                for row in events.values()
                if not bool(row.get("target_completely_missing", False))
            ),
        }
        for metric in EVENT_METRICS:
            values = _finite_values(events, metric)
            summary[metric] = (
                float(values.mean()) if len(values) else None
            )
        for scale in (8, 16, 32, 64, 128):
            summary[f"root_mean_predictive_variance_over_mean_mse_r{scale}"] = (
                _root_ratio(events, scale)
            )
        for metric in SIGNED_METRICS:
            values = _finite_values(data["composite"], metric)
            summary[f"{metric}_mean"] = (
                float(values.mean()) if len(values) else None
            )
            low, high = _bootstrap_mean(
                values,
                n_bootstrap=args.n_bootstrap,
                seed=args.seed,
            )
            summary[f"{metric}_ci95_low"] = low
            summary[f"{metric}_ci95_high"] = high
        composite_values = _regional_composite_values(events)
        summary[REGIONAL_COMPOSITE_KEY] = (
            float(composite_values.mean())
            if len(composite_values)
            else None
        )
        summary[f"{REGIONAL_COMPOSITE_KEY}_n_valid"] = int(
            len(composite_values)
        )
        summary_rows.append(summary)
    pd.DataFrame(summary_rows).to_csv(
        out_dir / "p2_model_summary.csv", index=False
    )

    event_metric_choices = EVENT_METRICS
    pairwise_rows = []
    for first, second in itertools.combinations(models, 2):
        for metric in event_metric_choices:
            a, b = _paired_values(
                models[first]["events"],
                models[second]["events"],
                metric,
            )
            if not len(a):
                continue
            n = len(a)
            delta = a - b
            rng = np.random.default_rng(args.seed)
            indices = rng.integers(0, n, size=(args.n_bootstrap, n))
            means = delta[indices].mean(axis=1)
            pairwise_rows.append(
                {
                    "source": "event_metrics",
                    "first": first,
                    "second": second,
                    "metric": metric,
                    "n_events_total": len(baseline_ids),
                    "n_events_target_valid": n,
                    "mean_first": float(a.mean()),
                    "mean_second": float(b.mean()),
                    "mean_delta_first_minus_second": float(delta.mean()),
                    "ci95_low": float(np.percentile(means, 2.5)),
                    "ci95_high": float(np.percentile(means, 97.5)),
                }
            )
        a_values = _regional_composite_values(models[first]["events"])
        b_values = _regional_composite_values(models[second]["events"])
        if len(a_values) and len(b_values) == len(a_values):
            delta = a_values - b_values
            n = len(delta)
            rng = np.random.default_rng(args.seed)
            indices = rng.integers(0, n, size=(args.n_bootstrap, n))
            means = delta[indices].mean(axis=1)
            pairwise_rows.append(
                {
                    "source": "event_metrics",
                    "first": first,
                    "second": second,
                    "metric": REGIONAL_COMPOSITE_KEY,
                    "n_events_total": len(baseline_ids),
                    "n_events_target_valid": n,
                    "mean_first": float(a_values.mean()),
                    "mean_second": float(b_values.mean()),
                    "mean_delta_first_minus_second": float(delta.mean()),
                    "ci95_low": float(np.percentile(means, 2.5)),
                    "ci95_high": float(np.percentile(means, 97.5)),
                }
            )
        for metric in SIGNED_METRICS:
            a, b = _paired_values(
                models[first]["composite"],
                models[second]["composite"],
                metric,
            )
            if not len(a):
                continue
            n = len(a)
            delta = a - b
            rng = np.random.default_rng(args.seed)
            indices = rng.integers(0, n, size=(args.n_bootstrap, n))
            means = delta[indices].mean(axis=1)
            pairwise_rows.append(
                {
                    "source": "signed_composite",
                    "first": first,
                    "second": second,
                    "metric": metric,
                    "n_events_total": len(baseline_ids),
                    "n_events_target_valid": n,
                    "mean_first": float(a.mean()),
                    "mean_second": float(b.mean()),
                    "mean_delta_first_minus_second": float(delta.mean()),
                    "ci95_low": float(np.percentile(means, 2.5)),
                    "ci95_high": float(np.percentile(means, 97.5)),
                }
            )
    pd.DataFrame(pairwise_rows).to_csv(
        out_dir / "p2_pairwise_bootstrap.csv", index=False
    )
    print(
        f"wrote {len(summary_rows)} model rows and "
        f"{len(pairwise_rows)} pairwise rows"
    )


if __name__ == "__main__":
    main()
