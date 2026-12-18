#!/usr/bin/env python
"""Collect deterministic/probabilistic eval JSONs into one comparison table."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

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


def _overall(frame_metric: Any) -> Any:
    if isinstance(frame_metric, dict):
        return frame_metric.get("overall")
    return None


def _threshold_rows(record: dict[str, Any]) -> dict[str, Any]:
    entries = record.get("threshold_metrics", {}).get("overall", [])
    row: dict[str, Any] = {}
    if isinstance(entries, list):
        for entry in entries:
            threshold = entry.get("threshold")
            if threshold is None:
                continue
            label = f"{float(threshold):g}"
            for name in ("csi", "pod", "sucr", "bias"):
                row[f"{name}_{label}"] = entry.get(name)
    return row


def _load_one(path: Path) -> dict[str, Any] | None:
    with open(path, encoding="utf-8") as f:
        record = json.load(f)
    if "deterministic_metrics" not in record and "metrics" not in record:
        return None
    row: dict[str, Any] = {
        "run": path.parent.name,
        "eval_file": path.name,
        "format": (
            "probabilistic"
            if "deterministic_metrics" in record
            else "deterministic"
        ),
        "model_type": record.get("model_type"),
        "split": record.get("split"),
        "dropped_modalities": record.get("dropped_modalities"),
        "missing_modality_fill": record.get("missing_modality_fill"),
        "n_windows": record.get("n_windows"),
        "mc_samples": record.get("mc_samples"),
        "checkpoint": record.get("checkpoint"),
        "sampling": _sampling_label(record),
    }
    if "deterministic_metrics" in record:
        metrics = record["deterministic_metrics"].get("overall", {})
        probabilistic = record.get("probabilistic_metrics", {})
        nll = probabilistic.get("nll", {})
        crps = probabilistic.get("crps", {})
        coverage = probabilistic.get("coverage", {})
        variogram = probabilistic.get("variogram", {}).get("score", {})
        variogram_norm = probabilistic.get(
            "variogram_normalized", {}
        ).get("bands", {})
        decomposition = probabilistic.get(
            "predictive_variance_decomposition", {}
        )
        row.update(
            {
                "mse": metrics.get("mse"),
                "mae": metrics.get("mae"),
                "nll_mixture": _overall(nll.get("mixture")),
                "nll_component": _overall(nll.get("mean_component")),
                "crps_ensemble": _overall(crps.get("ensemble")),
                "crps_gaussian_mean": _overall(crps.get("gaussian_mean")),
                "variogram": variogram.get("overall"),
                "variogram_norm_near": variogram_norm.get("near", {})
                .get("score", {})
                .get("overall"),
                "variogram_norm_medium": variogram_norm.get("medium", {})
                .get("score", {})
                .get("overall"),
                "variogram_norm_far": variogram_norm.get("far", {})
                .get("score", {})
                .get("overall"),
                "variogram_norm_all": variogram_norm.get("all", {})
                .get("score", {})
                .get("overall"),
                "energy_score": probabilistic.get("energy_score", {}).get("overall"),
                "energy_score_p": probabilistic.get("energy_score", {}).get("p"),
                "predictive_std": _overall(probabilistic.get("predictive_std")),
                "predictive_variance": _overall(
                    probabilistic.get("predictive_variance")
                ),
                "predictive_latent_variance": _overall(
                    decomposition.get("latent")
                ),
                "predictive_decoder_variance": _overall(
                    decomposition.get("decoder")
                ),
                "predictive_total_variance": _overall(
                    decomposition.get("total")
                ),
                "pearson_uncertainty_error": probabilistic.get(
                    "uncertainty_error", {}
                ).get("pearson_overall"),
                "kl_total_per_dim": record.get("kl", {}).get("kl_total_per_dim"),
            }
        )
        for level in sorted(
            coverage, key=lambda key: float(key)
        ):
            row[f"coverage_{level}"] = _overall(coverage[level])
    else:
        metrics = record["metrics"].get("overall", {})
        gaussian_nll = record.get("gaussian_nll", {})
        row.update(
            {
                "mse": metrics.get("mse"),
                "mae": metrics.get("mae"),
                "nll_single": gaussian_nll.get("overall"),
                "kl_total_per_dim": record.get("kl", {}).get("kl_total_per_dim"),
            }
        )
    row.update(_threshold_rows(record))
    return row


def _format_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs",
        nargs="+",
        help="evaluation JSON files or directories containing them",
    )
    parser.add_argument("--out-csv", default=None)
    parser.add_argument("--out-md", default=None)
    args = parser.parse_args()

    paths: list[Path] = []
    for raw in args.inputs:
        path = Path(raw)
        if path.is_dir():
            paths.extend(sorted(path.rglob("*.json")))
        else:
            paths.append(path)
    rows = []
    seen = set()
    for path in paths:
        if path in seen:
            continue
        seen.add(path)
        try:
            row = _load_one(path)
        except (json.JSONDecodeError, OSError) as exc:
            print(f"skip {path}: {exc}")
            continue
        if row is not None:
            rows.append(row)
    if not rows:
        raise SystemExit("no evaluation JSON files found")
    frame = pd.DataFrame(rows)
    sort_columns = [c for c in ("run", "eval_file") if c in frame.columns]
    if sort_columns:
        frame = frame.sort_values(sort_columns).reset_index(drop=True)
    base_order = [
        "run",
        "eval_file",
        "format",
        "model_type",
        "split",
        "dropped_modalities",
        "missing_modality_fill",
        "n_windows",
        "mc_samples",
        "checkpoint",
        "sampling",
        "mse",
        "mae",
        "nll_mixture",
        "nll_component",
        "nll_single",
        "kl_total_per_dim",
        "crps_ensemble",
        "crps_gaussian_mean",
        "variogram",
        "variogram_norm_near",
        "variogram_norm_medium",
        "variogram_norm_far",
        "variogram_norm_all",
        "energy_score",
        "energy_score_p",
        "predictive_std",
        "predictive_variance",
        "predictive_latent_variance",
        "predictive_decoder_variance",
        "predictive_total_variance",
        "pearson_uncertainty_error",
    ]
    coverage_columns = sorted(
        [c for c in frame.columns if c.startswith("coverage_")],
        key=lambda c: float(c.split("_", 1)[1]),
    )
    threshold_columns = sorted(
        [
            c
            for c in frame.columns
            if c.split("_", 1)[0] in {"csi", "pod", "sucr", "bias"}
        ],
        key=lambda c: (
            float(c.split("_", 1)[1]),
            ["csi", "pod", "sucr", "bias"].index(c.split("_", 1)[0]),
        ),
    )
    ordered = base_order + coverage_columns + threshold_columns
    frame = frame[[c for c in ordered if c in frame.columns]]
    if args.out_csv:
        frame.to_csv(args.out_csv, index=False)
        print(f"wrote {args.out_csv}")
    markdown = ["| " + " | ".join(frame.columns) + " |"]
    markdown.append("| " + " | ".join("---" for _ in frame.columns) + " |")
    for _, row in frame.iterrows():
        markdown.append(
            "| " + " | ".join(_format_value(value) for value in row) + " |"
        )
    markdown_text = "\n".join(markdown)
    if args.out_md:
        Path(args.out_md).write_text(markdown_text + "\n", encoding="utf-8")
        print(f"wrote {args.out_md}")
    print(markdown_text)


if __name__ == "__main__":
    main()
