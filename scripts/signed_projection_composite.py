#!/usr/bin/env python
"""Add equal-weight signed-projection CRPS, MAE, and G diagnostics."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


PROJECTIONS = (
    "left_minus_right",
    "top_minus_bottom",
    "center_minus_surround",
)
SCALES = (8, 16, 32, 64, 128)
COMPOSITE_CRPS_KEY = "signed_composite_analytic_crps"
COMPOSITE_MAE_KEY = "signed_composite_analytic_mae"
COMPOSITE_G_KEY = "signed_composite_g"


def _read(path: Path) -> list[dict]:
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
            if int(row.get("n_windows", -1)) != len(row.get("window_ids", [])):
                raise SystemExit(
                    f"n_windows/window_ids mismatch for event {event_id} "
                    f"in {path}"
                )
            rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary-json", required=True)
    args = parser.parse_args()
    rows = _read(Path(args.input))
    required_crps = [
        f"{projection}_r{scale}_analytic_crps"
        for projection in PROJECTIONS
        for scale in SCALES
    ]
    required_mae = [
        f"{projection}_r{scale}_analytic_mae"
        for projection in PROJECTIONS
        for scale in SCALES
    ]
    required_all = required_crps + required_mae
    missing_by_event = {}
    output_rows = []
    for row in rows:
        missing = []
        for key in required_all:
            value = row.get(key)
            if not (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(float(value))
            ):
                missing.append(key)
        if missing:
            missing_by_event[row["event_id"]] = missing
            row[COMPOSITE_CRPS_KEY] = None
            row[COMPOSITE_MAE_KEY] = None
            row[COMPOSITE_G_KEY] = None
            row["signed_composite_missing_components"] = missing
        else:
            row[COMPOSITE_CRPS_KEY] = sum(
                float(row[key]) for key in required_crps
            ) / float(len(required_crps))
            row[COMPOSITE_MAE_KEY] = sum(
                float(row[key]) for key in required_mae
            ) / float(len(required_mae))
            row[COMPOSITE_G_KEY] = (
                row[COMPOSITE_MAE_KEY] - row[COMPOSITE_CRPS_KEY]
            )
            row["signed_composite_missing_components"] = []
        output_rows.append(row)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for row in output_rows:
            f.write(json.dumps(row) + "\n")
    summary = {
        "input": args.input,
        "output": args.output,
        "composite_keys": {
            "crps": COMPOSITE_CRPS_KEY,
            "mae": COMPOSITE_MAE_KEY,
            "g": COMPOSITE_G_KEY,
        },
        "definition": (
            "equal-weight mean over "
            "left_minus_right/top_minus_bottom/center_minus_surround "
            "and scales [8,16,32,64,128]; G = composite MAE - composite CRPS"
        ),
        "n_events": len(output_rows),
        "n_events_with_complete_components": len(output_rows)
        - len(missing_by_event),
        "n_events_missing_components": len(missing_by_event),
        "missing_by_event": missing_by_event,
    }
    Path(args.summary_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary_json).write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"wrote {out_path}: {summary['n_events_with_complete_components']}/"
        f"{summary['n_events']} complete"
    )


if __name__ == "__main__":
    main()
