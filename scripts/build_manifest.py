#!/usr/bin/env python
"""Build event/window manifests from CATALOG.csv."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sevir_hwlm.config import load_config  # noqa: E402
from sevir_hwlm.data.catalog import (  # noqa: E402
    DEFAULT_MODALITIES,
    build_event_table,
    build_window_table,
    load_catalog,
    summarize_manifest,
    write_manifest,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--catalog", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument(
        "--split-mode",
        default=None,
        choices=["three_way", "official"],
        help="override data.split_mode",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    data = cfg["data"]
    catalog_path = args.catalog or data["catalog"]
    modalities = tuple(data.get("manifest_modalities", DEFAULT_MODALITIES))
    split_mode = args.split_mode or data.get("split_mode", "three_way")
    events, filter_stats = build_event_table(
        load_catalog(catalog_path),
        modalities=modalities,
        split_dates=data.get("split_dates", {}),
        split_mode=split_mode,
        drop_duplicate_ids=bool(data.get("drop_duplicate_ids", True)),
    )
    windows = build_window_table(
        events,
        input_frames=int(data.get("input_frames", 13)),
        forecast_frames=int(data.get("forecast_frames", 12)),
        window_starts=data.get("window_starts") if data.get("window_mode") != "all" else None,
        window_mode=data.get("window_mode", "official3"),
        event_frames=int(data.get("event_frames", 49)),
    )
    summary = summarize_manifest(
        events,
        windows,
        catalog=load_catalog(catalog_path),
        modalities=modalities,
        filter_stats=filter_stats,
    )
    out_dir = Path(args.out_dir or data["manifest_dir"])
    paths = write_manifest(events, windows, summary, out_dir)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"wrote {paths['events']} ({len(events)} events)")
    print(f"wrote {paths['windows']} ({len(windows)} windows)")
    print(f"wrote {paths['summary']}")


if __name__ == "__main__":
    main()
