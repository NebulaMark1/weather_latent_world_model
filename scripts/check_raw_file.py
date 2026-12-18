#!/usr/bin/env python
"""Quick structural/value check of one raw SEVIR HDF5 file."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sevir_hwlm.data.preprocessing import VIL_MISSING, IR_MISSING  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    parser.add_argument("--modality", choices=["vil", "ir069", "ir107"], required=True)
    parser.add_argument("--events", type=int, default=16)
    parser.add_argument("--catalog", default=None)
    parser.add_argument("--data-root", default="/data4/liaozheyu/data/sevir")
    parser.add_argument("--file-name", default=None)
    args = parser.parse_args()

    path = Path(args.path)
    catalog_rows = None
    catalog_file_name = args.file_name
    if args.catalog:
        if catalog_file_name is None:
            catalog_file_name = str(path.resolve().relative_to(Path(args.data_root).resolve()))
        catalog = pd.read_csv(args.catalog, low_memory=False)
        catalog_rows = (
            catalog[catalog["file_name"] == catalog_file_name]
            .sort_values("file_index")
            .reset_index(drop=True)
        )
        print(
            f"catalog rows for {catalog_file_name}: {len(catalog_rows)}; "
            f"unique ids: {catalog_rows['id'].nunique()}"
        )
    with h5py.File(path, "r") as h5:
        print("path:", path)
        print("root keys:", list(h5.keys()))
        if args.modality not in h5:
            raise SystemExit(f"missing dataset {args.modality!r}")
        data = h5[args.modality]
        print(
            "dataset:", args.modality,
            "shape:", data.shape,
            "dtype:", data.dtype,
            "chunks:", data.chunks,
            "compression:", data.compression,
        )
        n_events = data.shape[0]
        n_check = min(n_events, args.events)
        missing_sentinel = VIL_MISSING if args.modality == "vil" else IR_MISSING
        n_total = 0
        n_missing = 0
        lo = None
        hi = None
        max_pct_missing_diff = 0.0
        for i in range(n_check):
            arr = np.asarray(data[i])
            if arr.ndim != 3:
                raise SystemExit(
                    f"event {i} has shape {arr.shape}; expected (H, W, 49)"
                )
            mask = arr == missing_sentinel
            valid = arr[~mask]
            n_total += arr.size
            n_missing += int(mask.sum())
            if catalog_rows is not None and i < len(catalog_rows):
                expected = catalog_rows.loc[i, "pct_missing"]
                if pd.notna(expected):
                    max_pct_missing_diff = max(
                        max_pct_missing_diff, abs(float(expected) - float(mask.mean()))
                    )
            if valid.size:
                vlo, vhi = valid.min(), valid.max()
                lo = vlo if lo is None else min(lo, vlo)
                hi = vhi if hi is None else max(hi, vhi)
        print(
            f"checked {n_check}/{n_events} events; "
            f"missing={n_missing}/{n_total} ({n_missing / max(n_total, 1):.2e}); "
            f"value range=[{lo}, {hi}]"
        )
        if args.modality == "vil":
            print("expected VIL: uint8, 0..254 valid, 255 missing")
            if hi is not None and hi > 254:
                print("WARNING: valid VIL value above 254")
        else:
            print(
                "expected IR: int16, min-int16 missing; "
                f"range in degrees C ~= [{None if lo is None else lo * 0.01}, "
                f"{None if hi is None else hi * 0.01}]"
            )
        if catalog_rows is not None:
            n_rows = len(catalog_rows)
            print("catalog event count matches dataset:", n_rows == n_events)
            if n_rows:
                expected_indices = np.arange(n_rows)
                print(
                    "catalog file_index is 0..N-1:",
                    bool(np.array_equal(catalog_rows["file_index"].to_numpy(), expected_indices)),
                )
            if "id" in h5:
                ids = h5["id"][:]
                ids = [
                    x.decode() if isinstance(x, (bytes, bytearray)) else str(x)
                    for x in ids
                ]
                if len(ids) == n_rows:
                    print(
                        "HDF5 id order matches catalog:",
                        ids == catalog_rows["id"].astype(str).tolist(),
                    )
                else:
                    print("WARNING: id dataset length differs from catalog")
            print(
                f"max |catalog pct_missing - measured pct_missing| over "
                f"{n_check} events: {max_pct_missing_diff:.3g}"
            )


if __name__ == "__main__":
    main()
