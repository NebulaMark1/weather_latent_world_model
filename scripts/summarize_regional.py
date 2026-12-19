#!/usr/bin/env python
"""Summarize multi-scale regional diagnostics and plot scale curves."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def _sampling_label(record: dict[str, Any]) -> str:
    sampling = record.get("sampling", {})
    global_flag = sampling.get("sample_global")
    local_flag = bool(sampling.get("sample_local", True))
    history = bool(sampling.get("global_mean_history", False))
    future = bool(sampling.get("global_mean_future", False))
    if global_flag is None:
        return "normal" if local_flag else "local_mean_only"
    global_flag = bool(global_flag)
    if not global_flag and local_flag:
        base = "global_mean_only"
    elif global_flag and not local_flag:
        base = "local_mean_only"
    elif not global_flag and not local_flag:
        base = "all_mean"
    else:
        base = "normal"
    if history or future:
        phases = []
        if history:
            phases.append("history")
        if future:
            phases.append("future")
        base += "_" + "_".join(phases) + "_mean"
    return base


def _load_records(paths: list[Path]) -> list[tuple[Path, dict[str, Any]]]:
    records: list[tuple[Path, dict[str, Any]]] = []
    for path in paths:
        try:
            with open(path, encoding="utf-8") as f:
                record = json.load(f)
        except (json.JSONDecodeError, OSError) as exc:
            print(f"skip {path}: {exc}")
            continue
        if "regional" not in record.get("probabilistic_metrics", {}):
            print(f"skip {path}: no regional metrics")
            continue
        records.append((path, record))
    return records


def _rows(
    path: Path, record: dict[str, Any]
) -> list[dict[str, Any]]:
    regional = record["probabilistic_metrics"]["regional"]
    results = regional.get("results", {})
    base = {
        "run": path.parent.name,
        "eval_file": path.name,
        "checkpoint": record.get("checkpoint"),
        "model_type": record.get("model_type"),
        "sampling": _sampling_label(record),
        "n_windows": record.get("n_windows"),
        "mc_samples": record.get("mc_samples"),
        "seed": record.get("seed"),
        "strong_threshold_raw_vil": regional.get(
            "strong_threshold_raw_vil"
        ),
    }
    rows: list[dict[str, Any]] = []
    for scale, categories in results.items():
        for category, payload in categories.items():
            per_lead = payload.get("per_lead", {})
            overall = payload.get("overall", {})
            metric_keys = sorted(
                set(per_lead) | set(overall)
            )
            n_leads = max(
                (
                    len(values)
                    for values in per_lead.values()
                    if isinstance(values, list)
                ),
                default=0,
            )
            for lead in range(n_leads):
                row = {
                    **base,
                    "scale": int(scale),
                    "category": category,
                    "lead": lead,
                }
                for key in metric_keys:
                    values = per_lead.get(key)
                    row[key] = (
                        values[lead]
                        if isinstance(values, list)
                        and lead < len(values)
                        else None
                    )
                rows.append(row)
            overall_row = {
                **base,
                "scale": int(scale),
                "category": category,
                "lead": "overall",
            }
            for key in metric_keys:
                overall_row[key] = overall.get(key)
            rows.append(overall_row)
    return rows


def _plot_curves(
    records: list[tuple[Path, dict[str, Any]]],
    out_dir: Path,
) -> None:
    for category in (
        "full",
        "valid_echo",
        "strong_echo",
        "strong_echo_history",
        "strong_echo_history_any",
    ):
        values: dict[str, dict[str, list[tuple[int, float]]]] = {}
        for path, record in records:
            label = f"{path.parent.name}/{path.stem}"
            regional = record["probabilistic_metrics"]["regional"]
            for scale, categories in regional.get("results", {}).items():
                payload = categories.get(category)
                if not payload:
                    continue
                overall = payload.get("overall", {})
                for metric in (
                    "latent_variance",
                    "decoder_variance",
                    "total_variance",
                    "latent_fraction",
                    "mse",
                    "crps",
                    "coverage_0.9",
                    "interval_width_0.9",
                ):
                    value = overall.get(metric)
                    if value is None:
                        continue
                    values.setdefault(label, {}).setdefault(metric, []).append(
                        (int(scale), float(value))
                    )
        if not values:
            continue
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        variance_axes = [
            axes[0, 0],
            axes[0, 1],
            axes[1, 0],
            axes[1, 1],
        ]
        for ax, metric in zip(
            variance_axes,
            (
                "latent_variance",
                "decoder_variance",
                "total_variance",
                "latent_fraction",
            ),
        ):
            for label, metrics in values.items():
                points = sorted(metrics.get(metric, []))
                if points:
                    ax.plot(
                        [p[0] for p in points],
                        [p[1] for p in points],
                        marker="o",
                        label=label,
                    )
            ax.set_title(metric)
            ax.set_xscale("log", base=2)
            ax.set_xlabel("region size r")
            ax.grid(alpha=0.3)
        axes[0, 0].legend(fontsize=7)
        fig.suptitle(f"Regional variance decomposition: {category}")
        fig.tight_layout()
        fig.savefig(out_dir / f"regional_variance_{category}.png", dpi=160)
        plt.close(fig)

        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        metric_axes = [
            axes[0, 0],
            axes[0, 1],
            axes[1, 0],
            axes[1, 1],
        ]
        for ax, metric in zip(
            metric_axes,
            (
                "mse",
                "crps",
                "coverage_0.9",
                "interval_width_0.9",
            ),
        ):
            for label, metrics in values.items():
                points = sorted(metrics.get(metric, []))
                if points:
                    ax.plot(
                        [p[0] for p in points],
                        [p[1] for p in points],
                        marker="o",
                        label=label,
                    )
            ax.set_title(metric)
            ax.set_xscale("log", base=2)
            ax.set_xlabel("region size r")
            ax.grid(alpha=0.3)
        axes[0, 0].legend(fontsize=7)
        fig.suptitle(f"Regional mean metrics: {category}")
        fig.tight_layout()
        fig.savefig(out_dir / f"regional_metrics_{category}.png", dpi=160)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", help="evaluation JSON files")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--out-csv", default=None)
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records = _load_records([Path(p) for p in args.inputs])
    if not records:
        raise SystemExit("no regional evaluation JSON files found")
    rows: list[dict[str, Any]] = []
    for path, record in records:
        rows.extend(_rows(path, record))
    frame = pd.DataFrame(rows)
    csv_path = (
        Path(args.out_csv)
        if args.out_csv
        else out_dir / "regional_summary.csv"
    )
    frame.to_csv(csv_path, index=False)
    _plot_curves(records, out_dir)
    print(f"wrote {csv_path} ({len(frame)} rows)")
    print(f"wrote curves to {out_dir}")


if __name__ == "__main__":
    main()
