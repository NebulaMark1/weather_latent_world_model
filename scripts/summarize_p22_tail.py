#!/usr/bin/env python
"""Pooled spread-skill, tail error, and high-error diagnostics for P2.2."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from paired_event_bootstrap import _read, _validate_event_groups


def _finite_values(rows: dict[str, dict], key: str) -> np.ndarray:
    values = []
    for event_id in sorted(rows):
        value = rows[event_id].get(key)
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
        help="label|event_metrics_jsonl|signed_events_jsonl",
    )
    parser.add_argument("--baseline-label", default=None)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-csv", required=True)
    args = parser.parse_args()
    models = {}
    for value in args.entry:
        label, event_path, signed_path = value.split("|")
        events = _read(Path(event_path))
        signed = _read(Path(signed_path))
        _validate_event_groups(events, signed)
        models[label] = {"events": events, "signed": signed}
    baseline_label = args.baseline_label or next(iter(models))
    baseline_events = models[baseline_label]["events"]
    ids = sorted(
        event_id
        for event_id, row in baseline_events.items()
        if not row.get("target_completely_missing", False)
        and isinstance(row.get("analytic_crps_r128"), (int, float))
    )
    baseline_tail = np.asarray(
        [
            float(baseline_events[event_id]["analytic_crps_r128"])
            for event_id in ids
        ],
        dtype=float,
    )
    threshold = float(np.percentile(baseline_tail, 75))
    high_ids = {
        event_id
        for event_id, value in zip(ids, baseline_tail)
        if value >= threshold
    }
    rows = []
    detail = {
        "baseline_label": baseline_label,
        "high_error_definition": (
            "top quartile of baseline event-level analytic_crps_r128"
        ),
        "high_error_threshold": threshold,
        "high_error_event_ids": sorted(high_ids),
        "n_high_error_events": len(high_ids),
        "n_events": len(ids),
        "models": {},
    }
    for label, data in models.items():
        events = data["events"]
        signed = data["signed"]
        for scale in (8, 16, 32, 64, 128):
            pvar = _finite_values(
                events, f"analytic_predictive_variance_r{scale}"
            )
            mse = _finite_values(
                events, f"analytic_squared_error_r{scale}"
            )
            rows.append(
                {
                    "model": label,
                    "scope": "regional",
                    "name": f"r{scale}",
                    "pooled_spread_skill_ratio": (
                        math.sqrt(pvar.mean() / mse.mean())
                        if len(pvar) and len(mse) and mse.mean() > 0
                        else None
                    ),
                    "n_events": min(len(pvar), len(mse)),
                }
            )
        for projection in (
            "left_minus_right",
            "top_minus_bottom",
            "center_minus_surround",
        ):
            pvar_values = []
            mse_values = []
            for scale in (8, 16, 32, 64, 128):
                pvar_values.extend(
                    _finite_values(
                        signed,
                        f"{projection}_r{scale}_analytic_predictive_variance",
                    ).tolist()
                )
                mse_values.extend(
                    _finite_values(
                        signed,
                        f"{projection}_r{scale}_analytic_mse",
                    ).tolist()
                )
            pvar_values = np.asarray(pvar_values)
            mse_values = np.asarray(mse_values)
            rows.append(
                {
                    "model": label,
                    "scope": "signed_direction",
                    "name": projection,
                    "pooled_spread_skill_ratio": (
                        math.sqrt(
                            pvar_values.mean() / mse_values.mean()
                        )
                        if len(pvar_values)
                        and len(mse_values)
                        and mse_values.mean() > 0
                        else None
                    ),
                    "n_events": len(pvar_values),
                }
            )
        model_detail = {
            "high_error": {},
            "tail_quantiles": {},
        }
        for scale in (64, 128):
            crps = _finite_values(events, f"analytic_crps_r{scale}")
            model_detail["tail_quantiles"][f"r{scale}"] = {
                "q50": float(np.percentile(crps, 50)),
                "q90": float(np.percentile(crps, 90)),
                "q95": float(np.percentile(crps, 95)),
                "max": float(crps.max()),
            }
            for subset_name, subset_ids in (
                ("high_error", high_ids),
                ("other", set(ids) - high_ids),
            ):
                values = []
                for event_id in subset_ids:
                    value = events[event_id].get(
                        f"analytic_crps_r{scale}"
                    )
                    if isinstance(value, (int, float)) and math.isfinite(
                        float(value)
                    ):
                        values.append(float(value))
                model_detail["high_error"].setdefault(
                    subset_name, {}
                )[f"r{scale}_crps"] = (
                    float(np.mean(values)) if values else None
                )
                for coverage in (0.5, 0.8, 0.9, 0.95):
                    cov_values = []
                    for event_id in subset_ids:
                        value = events[event_id].get(
                            f"analytic_coverage_{coverage:g}_r{scale}"
                        )
                        if isinstance(
                            value, (int, float)
                        ) and math.isfinite(float(value)):
                            cov_values.append(float(value))
                    model_detail["high_error"].setdefault(
                        subset_name, {}
                    )[f"r{scale}_coverage_{coverage:g}"] = (
                        float(np.mean(cov_values))
                        if cov_values
                        else None
                    )
        detail["models"][label] = model_detail
    pd.DataFrame(rows).to_csv(args.out_csv, index=False)
    Path(args.out_json).write_text(
        json.dumps(detail, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {args.out_csv} and {args.out_json}")


if __name__ == "__main__":
    main()
