#!/usr/bin/env python
"""Download raw SEVIR files required by the current window manifest.

Files are ordered train -> val -> test.  Downloads are resumable through the
``.parts`` directory created by :mod:`s3_download`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from s3_download import download  # noqa: E402
from sevir_hwlm.config import load_config  # noqa: E402

DEFAULT_BASE_URL = "https://sevir.s3.us-west-2.amazonaws.com/"
SPLIT_ORDER = {"train": 0, "val": 1, "test": 2}


def _required_files(events: pd.DataFrame, modalities: list[str]) -> dict[str, set[str]]:
    info: dict[str, set[str]] = {}
    for modality in modalities:
        col = f"{modality}_file"
        if col not in events:
            continue
        pairs = events[[col, "split"]].drop_duplicates()
        for rel, group in pairs.groupby(col):
            info.setdefault(str(rel), set()).update(group["split"].astype(str))
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--manifest", default=None, help="events.csv")
    parser.add_argument("--dest", default=None, help="root directory for raw files")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--chunk", type=int, default=1 << 20)
    parser.add_argument("--part-timeout", type=float, default=180.0)
    parser.add_argument(
        "--only-splits", nargs="+", choices=["train", "val", "test"], default=None
    )
    parser.add_argument(
        "--include",
        nargs="+",
        default=None,
        help="only files whose relative name contains one of these substrings",
    )
    parser.add_argument("--exclude", nargs="+", default=None)
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data = cfg["data"]
    manifest_path = Path(args.manifest or Path(data["manifest_dir"]) / "events.csv")
    events = pd.read_csv(manifest_path)
    modalities = list(data.get("manifest_modalities", ("vil", "ir069", "ir107")))
    files = _required_files(events, modalities)

    selected: list[tuple[int, str, set[str]]] = []
    for rel, splits in files.items():
        if args.only_splits and not splits.intersection(args.only_splits):
            continue
        if args.include and not any(p in rel for p in args.include):
            continue
        if args.exclude and any(p in rel for p in args.exclude):
            continue
        priority = min(SPLIT_ORDER[s] for s in splits)
        selected.append((priority, rel, splits))
    selected.sort(key=lambda x: (x[0], x[1]))
    if args.max_files is not None:
        selected = selected[: args.max_files]

    dest = Path(args.dest or data["root"])
    base_url = args.base_url.rstrip("/") + "/"
    if not selected:
        raise SystemExit("no files selected")

    total_expected = 0
    for _, rel, splits in selected:
        url = base_url + "data/" + rel
        head = requests.head(url, timeout=30)
        head.raise_for_status()
        size = int(head.headers["Content-Length"])
        total_expected += size
        out = dest / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        status = "have"
        if not (out.exists() and out.stat().st_size == size):
            status = "get"
        print(
            f"[{status}] {rel} ({size / 1e9:.2f} GB) splits={sorted(splits)}",
            flush=True,
        )
        if args.dry_run or status == "have":
            continue
        if out.exists():
            print(
                f"warning: {out} exists with size {out.stat().st_size} != {size}; "
                "skipping (inspect manually)",
                flush=True,
            )
            continue
        download(
            url,
            str(out),
            chunk=args.chunk,
            workers=args.workers,
            part_timeout=args.part_timeout,
        )

    print(f"selected {len(selected)} files, {total_expected / 1e9:.1f} GB total", flush=True)


if __name__ == "__main__":
    main()
