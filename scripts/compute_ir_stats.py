#!/usr/bin/env python
"""Compute training-split IR mean/std over valid pixels (in degrees C)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sevir_hwlm.config import load_config  # noqa: E402
from sevir_hwlm.data.preprocessing import IR_DEFAULT_SCALE, IR_MISSING  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--manifest", default=None, help="events.csv")
    parser.add_argument("--split", default="train")
    parser.add_argument(
        "--modalities", nargs="+", default=["ir069", "ir107"], choices=["ir069", "ir107"]
    )
    parser.add_argument("--max-events", type=int, default=None)
    parser.add_argument(
        "--present-only",
        action="store_true",
        help="skip events whose IR files are not on disk yet",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    data = cfg["data"]
    manifest_path = Path(args.manifest or Path(data["manifest_dir"]) / "events.csv")
    events = pd.read_csv(manifest_path, parse_dates=["time_utc"])
    events = events[events["split"] == args.split].reset_index(drop=True)
    root = Path(data["root"])
    if args.present_only:
        present = pd.Series(True, index=events.index)
        for m in args.modalities:
            present &= events[f"{m}_file"].astype(str).map(
                lambda rel: (root / rel).is_file()
            )
        events = events[present].reset_index(drop=True)
    if args.max_events is not None and len(events) > args.max_events:
        events = events.sample(n=args.max_events, random_state=args.seed).reset_index(drop=True)
    if len(events) == 0:
        raise ValueError(f"no events for split={args.split!r} in {manifest_path}")

    scale = float(data.get("ir_scale", IR_DEFAULT_SCALE))
    acc = {m: {"count": 0, "sum": 0.0, "sum_sq": 0.0} for m in args.modalities}
    handles: dict[str, h5py.File] = {}
    try:
        for i, row in events.iterrows():
            for m in args.modalities:
                rel = str(row[f"{m}_file"])
                if rel not in handles:
                    handles[rel] = h5py.File(root / rel, "r")
                raw = np.asarray(handles[rel][m][int(row[f"{m}_index"])])
                valid = raw != IR_MISSING
                vals = raw[valid].astype(np.float64) * scale
                a = acc[m]
                a["count"] += int(vals.size)
                a["sum"] += float(vals.sum())
                a["sum_sq"] += float(np.square(vals).sum())
            if (i + 1) % 50 == 0 or i + 1 == len(events):
                print(f"{args.split}: {i + 1}/{len(events)} events", flush=True)
    finally:
        for h in handles.values():
            h.close()

    stats = {}
    for m, a in acc.items():
        if a["count"] == 0:
            raise ValueError(f"no valid {m} pixels found")
        mean = a["sum"] / a["count"]
        var = max(a["sum_sq"] / a["count"] - mean * mean, 0.0)
        stats[m] = {"mean": mean, "std": float(np.sqrt(var)), "count": a["count"]}
    out = Path(args.out or data["ir_stats_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
