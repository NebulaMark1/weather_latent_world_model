#!/usr/bin/env python
"""CPU audit of P2.0/P2.1 calibration and evaluator discrepancies."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sevir_hwlm.data.datamodule import create_dataset  # noqa: E402
from sevir_hwlm.metrics.probabilistic import regional_mean  # noqa: E402
from sevir_hwlm.trainers.checkpoint import load_torch_state  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--calibration-manifest", required=True)
    parser.add_argument("--p21-per-event", required=True)
    parser.add_argument("--p20-rho-csv", required=True)
    parser.add_argument("--p21-candidates-csv", required=True)
    parser.add_argument("--p21-target-summary", required=True)
    parser.add_argument("--p21-signed-full", required=True)
    parser.add_argument("--p21-pairwise", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-csv", required=True)
    args = parser.parse_args()
    checkpoint = load_torch_state(args.checkpoint)
    dataset = create_dataset(
        checkpoint["config"],
        "val",
        manifest_path=args.calibration_manifest,
        seed=0,
    )
    npz = np.load(args.p21_per_event, allow_pickle=True)
    event_ids = [str(value) for value in npz["event_ids"]]
    scales = [int(value) for value in npz["scales"]]
    candidate_names = [str(value) for value in npz["candidate_names"]]
    crps = npz["per_event_crps"]
    counts = np.zeros((len(event_ids), len(scales)), dtype=np.int64)
    for index in range(len(dataset)):
        item = dataset[index]
        event_id = str(item["event_id"])
        event_index = event_ids.index(event_id)
        mask = item["vil_target_mask"].unsqueeze(0).permute(
            0, 2, 1, 3, 4
        ).bool()
        for scale_index, scale in enumerate(scales):
            _, count = regional_mean(mask.float(), mask, scale)
            counts[event_index, scale_index] = int(count.sum())
    global_index = candidate_names.index("global_rho=0.25")
    p20 = pd.read_csv(args.p20_rho_csv).set_index("rho").loc[0.25]
    rows = []
    for scale_index, scale in enumerate(scales):
        equal = float(crps[:, scale_index, global_index].mean())
        weighted = float(
            (
                crps[:, scale_index, global_index]
                * counts[:, scale_index]
            ).sum()
            / counts[:, scale_index].sum()
        )
        rows.append(
            {
                "scale": scale,
                "equal_event_mean": equal,
                "valid_region_weighted_mean": weighted,
                "p20_published": float(
                    p20[f"analytic_crps_r{scale}"]
                ),
                "equal_minus_p20": equal
                - float(p20[f"analytic_crps_r{scale}"]),
                "weighted_minus_p20": weighted
                - float(p20[f"analytic_crps_r{scale}"]),
            }
        )
    counts_by_event = counts.max(axis=1) - counts.min(axis=1)
    candidates = pd.read_csv(args.p21_candidates_csv)
    pairwise = pd.read_csv(args.p21_pairwise)
    r64 = pairwise[
        pairwise["first"].str.contains("global rho=0.3", na=False)
        & pairwise["second"].str.contains(
            "finite length=16", na=False
        )
        & (pairwise["metric"] == "analytic_crps_r64")
    ].iloc[0]
    target_summary = pd.read_csv(args.p21_target_summary)
    signed_full = pd.read_csv(args.p21_signed_full)
    event_mean = signed_full[signed_full["projection"] == "mean"]
    signed_diffs = []
    for _, row in target_summary.iterrows():
        model = str(row["model"])
        for scale in (8, 16, 32, 64, 128):
            signed_row = event_mean[
                (event_mean["model"] == model)
                & (event_mean["scale"] == scale)
            ]
            if signed_row.empty:
                continue
            signed_diffs.append(
                {
                    "model": model,
                    "scale": scale,
                    "event_metrics_crps": float(
                        row[f"analytic_crps_r{scale}"]
                    ),
                    "signed_mean_projection_crps": float(
                        signed_row.iloc[0]["mean_analytic_crps"]
                    ),
                    "difference_event_minus_signed": float(
                        row[f"analytic_crps_r{scale}"]
                        - signed_row.iloc[0]["mean_analytic_crps"]
                    ),
                }
            )
    payload = {
        "p21_candidate_count": int(len(candidates)),
        "p21_candidate_families": {
            str(key): int(value)
            for key, value in candidates["family"].value_counts().items()
        },
        "p20_p21_global_rho025": rows,
        "event_region_count_range": {
            "min": int(counts.min()),
            "max": int(counts.max()),
            "max_minus_min": int(counts_by_event.max()),
            "n_unique_per_scale": [
                int(len(set(counts[:, i]))) for i in range(len(scales))
            ],
        },
        "p21_r64_pairwise": {
            "mean_global_minus_finite": float(
                r64["mean_delta_first_minus_second"]
            ),
            "ci95_global_minus_finite": [
                float(r64["ci95_low"]),
                float(r64["ci95_high"]),
            ],
            "finite_minus_global": {
                "mean": float(
                    r64["mean_second"] - r64["mean_first"]
                ),
                "ci95": [
                    -float(r64["ci95_high"]),
                    -float(r64["ci95_low"]),
                ],
            },
        },
        "signed_mean_vs_event": signed_diffs,
    }
    Path(args.out_json).write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    pd.DataFrame(rows).to_csv(args.out_csv, index=False)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
