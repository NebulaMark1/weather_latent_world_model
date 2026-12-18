#!/usr/bin/env python
"""Create a tiny synthetic SEVIR-layout dataset for end-to-end smoke tests."""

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

from sevir_hwlm.data.catalog import (  # noqa: E402
    build_event_table,
    build_window_table,
    summarize_manifest,
    write_manifest,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="/data4/liaozheyu/data/sevir")
    parser.add_argument("--name", default="_smoke")
    parser.add_argument("--events-per-split", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    out_dir = data_root / args.name
    if out_dir.exists() and not args.force:
        raise SystemExit(
            f"{out_dir} already exists; pass --force to overwrite the smoke files"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    times = {
        "train": ["2018-06-01 00:00:00", "2018-06-02 00:00:00"],
        "val": ["2019-02-01 00:00:00", "2019-02-02 00:00:00"],
        "test": ["2019-07-01 00:00:00", "2019-07-02 00:00:00"],
    }
    n_per_split = int(args.events_per_split)
    event_specs = []
    for split, stamps in times.items():
        for i in range(n_per_split):
            stamp = stamps[i % len(stamps)]
            # Keep unique timestamps when more than len(stamps) events are requested.
            if i >= len(stamps):
                ts = pd.Timestamp(stamp) + pd.Timedelta(minutes=10 * i)
                stamp = str(ts)
            event_specs.append(
                {"event_id": f"SMOKE_{split}_{i:03d}", "time_utc": stamp}
            )
    n_events = len(event_specs)

    modalities = ("vil", "ir069", "ir107")
    catalog_rows = []
    for modality in modalities:
        rel = f"{args.name}/{modality}.h5"
        if modality == "vil":
            data = rng.integers(
                0, 255, size=(n_events, 384, 384, 49), dtype=np.uint8
            )
            data[:, 0:4, 0:4, 0:13] = 255
            with h5py.File(out_dir / "vil.h5", "w") as h5:
                h5.create_dataset("vil", data=data)
        else:
            data = rng.integers(
                -7000, -4000, size=(n_events, 192, 192, 49), dtype=np.int16
            )
            data[:, 0:4, 0:4, 0:13] = np.iinfo(np.int16).min
            with h5py.File(out_dir / f"{modality}.h5", "w") as h5:
                h5.create_dataset(modality, data=data)
            valid = data != np.iinfo(np.int16).min
            values = data[valid].astype(np.float64) * 0.01
            stats = {
                "mean": float(values.mean()),
                "std": float(values.std()),
                "count": int(values.size),
            }
            with open(out_dir / f"{modality}_stats.json", "w", encoding="utf-8") as f:
                json.dump(stats, f, indent=2)
        for i, spec in enumerate(event_specs):
            catalog_rows.append(
                {
                    "id": spec["event_id"],
                    "file_name": rel,
                    "file_index": i,
                    "img_type": modality,
                    "time_utc": spec["time_utc"],
                    "pct_missing": 0.0,
                    "event_type": "",
                }
            )
    catalog = pd.DataFrame(catalog_rows)
    events, _ = build_event_table(catalog)
    windows = build_window_table(events)
    summary = summarize_manifest(events, windows)
    manifest_dir = out_dir / "manifests"
    write_manifest(events, windows, summary, manifest_dir)

    # Merge per-modality IR stats into the single file expected by the trainer.
    ir_stats = {}
    for modality in ("ir069", "ir107"):
        with open(out_dir / f"{modality}_stats.json", "r", encoding="utf-8") as f:
            ir_stats[modality] = json.load(f)
    with open(manifest_dir / "ir_stats.json", "w", encoding="utf-8") as f:
        json.dump(ir_stats, f, indent=2)
    with open(out_dir / "CATALOG.csv", "w", encoding="utf-8") as f:
        catalog.to_csv(f, index=False)
    print(summary)
    print(f"wrote smoke data under {out_dir}")


if __name__ == "__main__":
    main()
