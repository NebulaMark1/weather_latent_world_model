#!/usr/bin/env python
"""Audit future-target validity and VIL missingness for event windows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-csv", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out-jsonl", required=True)
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--out-summary", required=True)
    args = parser.parse_args()

    manifest = pd.read_csv(args.manifest_csv)
    rows = []
    for _, row in manifest.iterrows():
        event_id = str(row["event_id"])
        window_id = str(row["window_id"])
        start = int(row["start_frame"])
        relative_file = str(row["vil_file"])
        index = int(row["vil_index"])
        path = Path(args.data_root) / relative_file
        with h5py.File(path, "r") as handle:
            raw = handle["vil"][index, :, :, start : start + 25]
        raw = np.ascontiguousarray(np.asarray(raw).transpose(2, 0, 1))
        input_frames = raw[:13]
        target_frames = raw[13:25]
        target_valid = target_frames != 255
        input_valid = input_frames != 255
        per_frame_valid = [
            int(value) for value in target_valid.reshape(12, -1).sum(axis=1)
        ]
        per_frame_missing = [
            int(value) for value in (~target_valid).reshape(12, -1).sum(axis=1)
        ]
        total_pixels = int(target_valid.size)
        valid_pixels = int(target_valid.sum())
        missing_pixels = total_pixels - valid_pixels
        row_out = {
            "event_id": event_id,
            "window_id": window_id,
            "start_frame": start,
            "target_frames": 12,
            "future_valid_pixels_per_frame": per_frame_valid,
            "future_missing_pixels_per_frame": per_frame_missing,
            "future_valid_pixels_total": valid_pixels,
            "future_missing_pixels_total": missing_pixels,
            "future_vil_missing_fraction": (
                missing_pixels / total_pixels if total_pixels else None
            ),
            "input_valid_pixels_total": int(input_valid.sum()),
            "input_vil_missing_fraction": float(
                1.0 - input_valid.mean()
            ),
            "target_completely_missing": valid_pixels == 0,
        }
        rows.append(row_out)
    out_jsonl = Path(args.out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    pd.DataFrame(rows).to_csv(args.out_csv, index=False)
    completely_missing = [
        row["event_id"] for row in rows if row["target_completely_missing"]
    ]
    summary = {
        "n_windows": len(rows),
        "n_events": int(len({row["event_id"] for row in rows})),
        "target_completely_missing_events": completely_missing,
        "n_target_completely_missing": len(completely_missing),
        "n_any_target_missing": sum(
            1 for row in rows if row["future_missing_pixels_total"] > 0
        ),
    }
    Path(args.out_summary).write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
