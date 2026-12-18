#!/usr/bin/env python
"""Build and validate the staged 2018-train / 2019-val pilot manifest."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument(
        "--source-manifest-dir",
        default="/data4/liaozheyu/data/sevir/manifests",
    )
    parser.add_argument(
        "--out-dir",
        default="/data4/liaozheyu/data/sevir/manifests/dev_official_pilot",
    )
    parser.add_argument(
        "--include",
        nargs="+",
        default=["2018_0101_0430", "2019_0101_0630"],
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    make_cmd = [
        sys.executable,
        str(ROOT / "scripts" / "make_subset_manifest.py"),
        "--config",
        args.config,
        "--manifest-dir",
        args.source_manifest_dir,
        "--out-dir",
        str(out_dir),
        "--present",
        "--include",
        *args.include,
    ]
    subprocess.run(make_cmd, check=True)

    events = pd.read_csv(out_dir / "events.csv")
    windows = pd.read_csv(out_dir / "windows.csv")
    counts = events["split"].value_counts().to_dict()
    print(f"selected events by split: {counts}")
    train = events[events["split"] == "train"]
    val = events[events["split"] == "val"]
    print(
        "train time:",
        train["time_utc"].min(),
        "->",
        train["time_utc"].max(),
    )
    print(
        "val time:",
        val["time_utc"].min(),
        "->",
        val["time_utc"].max(),
    )
    if len(train) == 0 or len(val) == 0:
        raise SystemExit(
            "pilot manifest is not complete yet: both train and val events "
            "(with all three raw files present) are required"
        )
    stats_cmd = [
        sys.executable,
        str(ROOT / "scripts" / "compute_ir_stats.py"),
        "--config",
        args.config,
        "--manifest",
        str(out_dir / "events.csv"),
        "--split",
        "train",
        "--present-only",
        "--out",
        str(out_dir / "ir_stats.json"),
    ]
    subprocess.run(stats_cmd, check=True)
    print(
        f"pilot data ready: {len(events)} events / {len(windows)} windows -> {out_dir}"
    )


if __name__ == "__main__":
    main()
