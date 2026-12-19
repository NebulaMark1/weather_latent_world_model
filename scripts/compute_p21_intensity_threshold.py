#!/usr/bin/env python
"""Compute the calibration historical-VIL intensity threshold for P2.1."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sevir_hwlm.data.datamodule import collate_batch, create_dataset  # noqa: E402
from sevir_hwlm.trainers.checkpoint import load_torch_state  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest-csv", required=True)
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()
    cfg = load_torch_state(args.checkpoint)["config"]
    dataset = create_dataset(
        cfg,
        "val",
        manifest_path=args.manifest_csv,
        seed=0,
    )
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_batch,
    )
    rows = []
    for batch in loader:
        input_values = batch["vil_input"][:, :, -1]
        input_mask = batch["vil_input_mask"][:, :, -1].bool()
        valid = input_mask.sum()
        if valid > 0:
            intensity = float(
                (input_values[input_mask]).mean().item()
            )
        else:
            intensity = 0.0
        rows.append(
            {
                "event_id": str(batch["event_id"][0]),
                "window_id": str(batch["window_id"][0]),
                "historical_last_frame_mean_vil": intensity,
                "valid_pixels": int(valid.item()),
            }
        )
    values = [row["historical_last_frame_mean_vil"] for row in rows]
    median = float(torch.tensor(values).median().item())
    payload = {
        "definition": (
            "mean normalized VIL over valid pixels of the final observable "
            "input frame (frame 13)"
        ),
        "manifest_csv": str(args.manifest_csv),
        "n_windows": len(rows),
        "median_threshold": median,
        "quantiles": {
            "q25": float(torch.tensor(values).quantile(0.25).item()),
            "q50": median,
            "q75": float(torch.tensor(values).quantile(0.75).item()),
        },
    }
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out_csv, index=False)
    Path(args.out_json).write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
