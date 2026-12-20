#!/usr/bin/env python
"""Audit formal evaluation outputs against an independent window manifest."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd


META_KEYS = {
    "event_id",
    "n_windows",
    "window_ids",
    "model_type",
    "shared_noise_rho",
    "correlation_length",
    "noise_config",
    "global_rho_per_scale",
    "target_completely_missing",
    "future_valid_pixels_total",
    "future_vil_missing_fraction",
    "missing_reason",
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
            if "n_windows" not in row or "window_ids" not in row:
                raise SystemExit(
                    f"event {event_id!r} lacks n_windows/window_ids in {path}"
                )
            if int(row["n_windows"]) != len(row["window_ids"]):
                raise SystemExit(
                    f"event {event_id!r} n_windows/window_ids mismatch "
                    f"in {path}"
                )
            rows.append(row)
    return rows


def _check_groups(
    rows: list[dict[str, Any]],
    expected: dict[str, set[str]],
    path: Path,
) -> dict[str, Any]:
    actual_events = {str(row["event_id"]) for row in rows}
    expected_events = set(expected)
    missing_events = sorted(expected_events - actual_events)
    extra_events = sorted(actual_events - expected_events)
    window_mismatches = []
    for row in rows:
        event_id = str(row["event_id"])
        actual_windows = sorted(str(w) for w in row["window_ids"])
        expected_windows = sorted(expected.get(event_id, set()))
        if set(actual_windows) != set(expected_windows):
            window_mismatches.append(
                {
                    "event_id": event_id,
                    "actual": actual_windows,
                    "expected": expected_windows,
                }
            )
    if missing_events or extra_events or window_mismatches:
        raise SystemExit(
            f"formal event/window mismatch for {path}: "
            f"missing_events={missing_events[:8]} "
            f"({len(missing_events)}), "
            f"extra_events={extra_events[:8]} ({len(extra_events)}), "
            f"window_mismatches={window_mismatches[:3]} "
            f"({len(window_mismatches)})"
        )
    return {
        "n_events": len(actual_events),
        "n_expected_events": len(expected_events),
        "event_ids_match": True,
        "window_ids_match": True,
        "n_windows_total": int(sum(len(row["window_ids"]) for row in rows)),
    }


def _metric_audit(rows: list[dict[str, Any]]) -> dict[str, Any]:
    keys: set[str] = set()
    for row in rows:
        keys.update(row)
    metric_keys = sorted(
        key
        for key in keys
        if key not in META_KEYS
        and all(
            not isinstance(row.get(key), (list, dict))
            for row in rows[: min(5, len(rows))]
        )
    )
    summary = {}
    for key in metric_keys:
        missing = {"missing_key": [], "null": [], "non_numeric": [], "nonfinite": []}
        valid = 0
        for row in rows:
            event_id = str(row["event_id"])
            if key not in row:
                missing["missing_key"].append(event_id)
                continue
            value = row[key]
            if value is None:
                missing["null"].append(event_id)
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                missing["non_numeric"].append(event_id)
                continue
            if not math.isfinite(float(value)):
                missing["nonfinite"].append(event_id)
                continue
            valid += 1
        n_missing = len(rows) - valid
        reasons = {
            name: {
                "count": len(ids),
                "examples": ids[:5],
            }
            for name, ids in missing.items()
            if ids
        }
        summary[key] = {
            "n_events": len(rows),
            "n_valid": valid,
            "n_missing": n_missing,
            "missing_reasons": reasons,
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-csv", required=True)
    parser.add_argument("--jsonl", nargs="+", default=[])
    parser.add_argument("--json", nargs="+", default=[])
    parser.add_argument("--report-json", required=True)
    parser.add_argument("--report-csv", required=True)
    args = parser.parse_args()

    manifest = pd.read_csv(args.manifest_csv)
    expected: dict[str, set[str]] = {}
    for event_id, group in manifest.groupby("event_id"):
        expected[str(event_id)] = {
            str(value) for value in group["window_id"].tolist()
        }
    reports = []
    for name in args.jsonl:
        path = Path(name)
        rows = _read_jsonl(path)
        reports.append(
            {
                "path": str(path),
                "kind": "event_jsonl",
                "groups": _check_groups(rows, expected, path),
                "metrics": _metric_audit(rows),
            }
        )
    for name in args.json:
        path = Path(name)
        record = json.loads(path.read_text(encoding="utf-8"))
        if "event_ids" in record and "window_ids" in record:
            actual_events = {str(v) for v in record["event_ids"]}
            actual_windows = {str(v) for v in record["window_ids"]}
            expected_events = set(expected)
            expected_windows = {
                window
                for windows in expected.values()
                for window in windows
            }
            if actual_events != expected_events or actual_windows != expected_windows:
                raise SystemExit(
                    f"aggregate event/window mismatch for {path}: "
                    f"missing_events={sorted(expected_events - actual_events)[:8]}, "
                    f"extra_events={sorted(actual_events - expected_events)[:8]}, "
                    f"missing_windows={sorted(expected_windows - actual_windows)[:8]}, "
                    f"extra_windows={sorted(actual_windows - expected_windows)[:8]}"
                )
            reports.append(
                {
                    "path": str(path),
                    "kind": "aggregate_json",
                    "groups": {
                        "n_events": len(actual_events),
                        "n_expected_events": len(expected_events),
                        "event_ids_match": True,
                        "window_ids_match": True,
                        "n_windows_total": len(actual_windows),
                    },
                }
            )
        else:
            raise SystemExit(
                f"aggregate JSON lacks event_ids/window_ids: {path}"
            )
    report = {
        "manifest_csv": args.manifest_csv,
        "expected_events": len(expected),
        "expected_windows": int(
            sum(len(windows) for windows in expected.values())
        ),
        "inputs": reports,
    }
    Path(args.report_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report_json).write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    rows = []
    for entry in reports:
        if entry["kind"] != "event_jsonl":
            continue
        path = entry["path"]
        for metric, summary in entry["metrics"].items():
            rows.append(
                {
                    "path": path,
                    "metric": metric,
                    "n_events": summary["n_events"],
                    "n_valid": summary["n_valid"],
                    "n_missing": summary["n_missing"],
                    "missing_reasons": json.dumps(
                        summary["missing_reasons"],
                        ensure_ascii=False,
                    ),
                }
            )
    pd.DataFrame(rows).to_csv(args.report_csv, index=False)
    print(
        f"audited {len(reports)} outputs; "
        f"expected {len(expected)} events / "
        f"{sum(len(w) for w in expected.values())} windows"
    )


if __name__ == "__main__":
    main()
