#!/usr/bin/env python
"""Quick structural/value check of one raw SEVIR HDF5 file."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sevir_hwlm.data.preprocessing import VIL_MISSING, IR_MISSING  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    parser.add_argument("--modality", choices=["vil", "ir069", "ir107"], required=True)
    parser.add_argument("--events", type=int, default=16)
    args = parser.parse_args()

    path = Path(args.path)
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


if __name__ == "__main__":
    main()
