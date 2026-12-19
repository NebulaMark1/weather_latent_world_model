#!/usr/bin/env python
"""Summarize analytic regional Gaussian-mixture diagnostics and PIT histograms."""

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


def _records(paths: list[Path]) -> list[tuple[Path, dict[str, Any]]]:
    out = []
    for path in paths:
        try:
            with open(path, encoding="utf-8") as f:
                record = json.load(f)
        except (json.JSONDecodeError, OSError) as exc:
            print(f"skip {path}: {exc}")
            continue
        if "regional_analytic" not in record.get("probabilistic_metrics", {}):
            continue
        out.append((path, record))
    return out


def _rows(
    path: Path, record: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    probabilistic = record["probabilistic_metrics"]
    analytic = probabilistic["regional_analytic"]
    regional = probabilistic.get("regional", {}).get("results", {})
    base = {
        "run": path.parent.name,
        "eval_file": path.name,
        "model_type": record.get("model_type"),
        "sampling": _sampling_label(record),
        "n_windows": record.get("n_windows"),
        "mc_samples": record.get("mc_samples"),
        "seed": record.get("seed"),
    }
    rows: list[dict[str, Any]] = []
    pit_rows: list[dict[str, Any]] = []
    for scale, categories in analytic.get("results", {}).items():
        for category, payload in categories.items():
            per_lead = payload.get("per_lead", {})
            overall = payload.get("overall", {})
            metric_keys = sorted(
                k
                for k in set(per_lead) | set(overall)
                if k not in {"pit_hist", "pit_hist_normalized"}
            )
            n_leads = max(
                (
                    len(values)
                    for values in per_lead.values()
                    if isinstance(values, list)
                ),
                default=0,
            )
            regional_payload = (
                regional.get(scale, {}).get(category, {})
                if regional
                else {}
            )
            regional_per_lead = regional_payload.get("per_lead", {})
            regional_overall = regional_payload.get("overall", {})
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
                        if isinstance(values, list) and lead < len(values)
                        else None
                    )
                for key in (
                    "rmse",
                    "spread_skill_ratio",
                    "mean_bias",
                    "residual_variance",
                    "sample_variance",
                    "latent_fraction_mean",
                    "latent_fraction_ratio_of_means",
                ):
                    values = regional_per_lead.get(key)
                    row[key] = (
                        values[lead]
                        if isinstance(values, list) and lead < len(values)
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
            for key in (
                "rmse",
                "spread_skill_ratio",
                "mean_bias",
                "residual_variance",
                "sample_variance",
                "latent_fraction_mean",
                "latent_fraction_ratio_of_means",
            ):
                overall_row[key] = regional_overall.get(key)
            rows.append(overall_row)
            hist = overall.get("pit_hist") or []
            hist_norm = overall.get("pit_hist_normalized") or []
            for index, count in enumerate(hist):
                pit_rows.append(
                    {
                        **base,
                        "scale": int(scale),
                        "category": category,
                        "pit_bin": index,
                        "count": count,
                        "normalized": (
                            hist_norm[index]
                            if index < len(hist_norm)
                            else None
                        ),
                    }
                )
    return rows, pit_rows


def _plot_curves(
    records: list[tuple[Path, dict[str, Any]]], out_dir: Path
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
            analytic = record["probabilistic_metrics"]["regional_analytic"]
            regional = record["probabilistic_metrics"].get("regional", {})
            for scale, categories in analytic.get("results", {}).items():
                payload = categories.get(category)
                if not payload:
                    continue
                overall = payload.get("overall", {})
                regional_overall = (
                    regional.get("results", {})
                    .get(scale, {})
                    .get(category, {})
                    .get("overall", {})
                )
                for metric in (
                    "analytic_nll",
                    "analytic_crps",
                    "analytic_coverage_0.9",
                    "analytic_interval_width_0.9",
                    "spread_skill_ratio",
                ):
                    if metric == "spread_skill_ratio":
                        value = regional_overall.get(metric)
                    else:
                        value = overall.get(metric)
                    if value is None:
                        continue
                    values.setdefault(label, {}).setdefault(metric, []).append(
                        (int(scale), float(value))
                    )
        if not values:
            continue
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        panels = [
            ("analytic_crps", axes[0, 0]),
            ("analytic_coverage_0.9", axes[0, 1]),
            ("analytic_interval_width_0.9", axes[1, 0]),
            ("spread_skill_ratio", axes[1, 1]),
        ]
        for metric, ax in panels:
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
        axes[0, 0].legend(fontsize=6)
        fig.suptitle(f"Analytic regional diagnostics: {category}")
        fig.tight_layout()
        fig.savefig(out_dir / f"analytic_curves_{category}.png", dpi=160)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", help="evaluation JSON files")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--out-csv", default=None)
    parser.add_argument("--pit-csv", default=None)
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records = _records([Path(p) for p in args.inputs])
    if not records:
        raise SystemExit("no analytic regional evaluation JSON files found")
    rows: list[dict[str, Any]] = []
    pit_rows: list[dict[str, Any]] = []
    for path, record in records:
        new_rows, new_pit = _rows(path, record)
        rows.extend(new_rows)
        pit_rows.extend(new_pit)
    frame = pd.DataFrame(rows)
    csv_path = (
        Path(args.out_csv)
        if args.out_csv
        else out_dir / "analytic_summary.csv"
    )
    frame.to_csv(csv_path, index=False)
    pit_frame = pd.DataFrame(pit_rows)
    pit_path = (
        Path(args.pit_csv)
        if args.pit_csv
        else out_dir / "pit_histogram.csv"
    )
    pit_frame.to_csv(pit_path, index=False)
    _plot_curves(records, out_dir)
    print(f"wrote {csv_path} ({len(frame)} rows)")
    print(f"wrote {pit_path} ({len(pit_frame)} rows)")
    print(f"wrote analytic curves to {out_dir}")


if __name__ == "__main__":
    main()
