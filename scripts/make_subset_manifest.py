#!/usr/bin/env python
"""Filter the manifest to available files / a time block for staged experiments."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sevir_hwlm.config import load_config  # noqa: E402
from sevir_hwlm.data.catalog import (  # noqa: E402
    DEFAULT_MODALITIES,
    summarize_manifest,
    write_manifest,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--manifest-dir", default=None)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--present", action="store_true", help="require raw files on disk")
    parser.add_argument("--include", nargs="+", default=None)
    parser.add_argument("--exclude", nargs="+", default=None)
    parser.add_argument("--split", nargs="+", default=None)
    parser.add_argument("--max-events-per-split", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cfg = load_config(args.config)
    data = cfg["data"]
    manifest_dir = Path(args.manifest_dir or data["manifest_dir"])
    events = pd.read_csv(manifest_dir / "events.csv")
    windows = pd.read_csv(manifest_dir / "windows.csv")
    modalities = tuple(data.get("manifest_modalities", DEFAULT_MODALITIES))

    keep = pd.Series(True, index=events.index)
    if args.split:
        keep &= events["split"].isin(args.split)
    file_cols = [f"{m}_file" for m in modalities if f"{m}_file" in events.columns]
    if args.include:
        patterns = tuple(args.include)
        mask = pd.Series(False, index=events.index)
        for col in file_cols:
            mask |= events[col].astype(str).map(
                lambda x: any(pattern in x for pattern in patterns)
            )
        keep &= mask
    if args.exclude:
        patterns = tuple(args.exclude)
        mask = pd.Series(False, index=events.index)
        for col in file_cols:
            mask |= events[col].astype(str).map(
                lambda x: any(pattern in x for pattern in patterns)
            )
        keep &= ~mask
    if args.present:
        root = Path(data["root"])
        present = pd.Series(True, index=events.index)
        for col in file_cols:
            present &= events[col].astype(str).map(
                lambda x: (root / x).is_file()
            )
        keep &= present
    events = events[keep].reset_index(drop=True)

    if args.max_events_per_split is not None:
        parts = []
        for split, group in events.groupby("split", sort=False):
            if len(group) > args.max_events_per_split:
                group = group.sample(
                    n=args.max_events_per_split, random_state=args.seed
                )
            parts.append(group)
        events = (
            pd.concat(parts).sort_values(["split", "time_utc", "event_id"]).reset_index(drop=True)
            if parts
            else events.iloc[0:0]
        )
    if len(events) == 0:
        raise SystemExit("no events selected")
    windows = windows[windows["event_id"].isin(events["event_id"])].reset_index(drop=True)
    summary = summarize_manifest(events, windows, modalities=modalities)
    paths = write_manifest(events, windows, summary, args.out_dir)
    print(
        f"selected {len(events)} events and {len(windows)} windows "
        f"-> {args.out_dir}"
    )
    print(paths)


if __name__ == "__main__":
    main()
