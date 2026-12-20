#!/usr/bin/env python
"""Offline unified target-validity correction for event-level evaluation JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


METADATA_KEYS = {
    "event_id",
    "n_windows",
    "window_ids",
    "model_type",
    "shared_noise_rho",
    "correlation_length",
    "noise_config",
    "global_rho_per_scale",
    "sampling",
}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    seen = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            event_id = str(row["event_id"])
            if event_id in seen:
                raise SystemExit(
                    f"duplicate event_id {event_id!r} in {path}"
                )
            seen.add(event_id)
            rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--availability-csv", required=True)
    parser.add_argument("--input", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    availability = pd.read_csv(args.availability_csv)
    by_event: dict[str, dict[str, Any]] = {}
    for event_id, group in availability.groupby("event_id"):
        event_id = str(event_id)
        by_event[event_id] = {
            "target_completely_missing": bool(
                group["target_completely_missing"].astype(bool).all()
            ),
            "future_valid_pixels_total": int(
                group["future_valid_pixels_total"].sum()
            ),
            "future_vil_missing_fraction": float(
                group["future_vil_missing_fraction"].mean()
            ),
        }
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in args.input:
        path = Path(name)
        rows = _read_jsonl(path)
        corrected = []
        for row in rows:
            event_id = str(row["event_id"])
            info = by_event.get(event_id)
            if info is None:
                raise SystemExit(
                    f"event {event_id} absent from availability CSV"
                )
            row["target_completely_missing"] = info[
                "target_completely_missing"
            ]
            row["future_valid_pixels_total"] = info[
                "future_valid_pixels_total"
            ]
            row["future_vil_missing_fraction"] = info[
                "future_vil_missing_fraction"
            ]
            if info["target_completely_missing"]:
                row["missing_reason"] = "target_completely_missing"
                for key in list(row):
                    if key in METADATA_KEYS or key in {
                        "target_completely_missing",
                        "future_valid_pixels_total",
                        "future_vil_missing_fraction",
                        "missing_reason",
                    }:
                        continue
                    if isinstance(row[key], (int, float)):
                        row[key] = None
            corrected.append(row)
        output = out_dir / path.name
        with open(output, "w", encoding="utf-8") as f:
            for row in corrected:
                f.write(json.dumps(row) + "\n")
        print(f"wrote {output} ({len(corrected)} events)")


if __name__ == "__main__":
    main()
