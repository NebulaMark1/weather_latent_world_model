#!/usr/bin/env python
"""Build event-disjoint selection/calibration/independent evaluation subsets."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--selection-windows", type=int, default=256)
    parser.add_argument("--legacy-eval-windows", type=int, default=128)
    parser.add_argument("--calibration-fraction", type=float, default=1.0 / 3.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    manifest_dir = Path(args.manifest_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    windows = pd.read_csv(manifest_dir / "windows.csv")
    split_windows = windows[windows["split"] == args.split].reset_index(drop=True)
    if split_windows.empty:
        raise SystemExit(f"split {args.split!r} is empty")

    # This exactly reproduces SEVIRWindowDataset(max_windows=256, seed=0):
    # pandas sample with random_state=seed after filtering/reset_index.
    selection_windows = split_windows.sample(
        n=min(int(args.selection_windows), len(split_windows)),
        random_state=args.seed,
    ).reset_index(drop=True)
    selection_events = sorted(selection_windows["event_id"].astype(str).unique())
    remaining = split_windows[
        ~split_windows["event_id"].astype(str).isin(selection_events)
    ]
    remaining_events = sorted(remaining["event_id"].astype(str).unique())
    rng = random.Random(args.seed)
    shuffled_events = remaining_events.copy()
    rng.shuffle(shuffled_events)
    n_calibration = int(len(shuffled_events) * float(args.calibration_fraction))
    calibration_events = sorted(shuffled_events[:n_calibration])
    independent_events = sorted(shuffled_events[n_calibration:])
    calibration_windows = remaining[
        remaining["event_id"].astype(str).isin(calibration_events)
    ].reset_index(drop=True)
    independent_windows = remaining[
        remaining["event_id"].astype(str).isin(independent_events)
    ].reset_index(drop=True)

    def _one_window_per_event(frame: pd.DataFrame) -> pd.DataFrame:
        rng = random.Random(args.seed)
        start_counts: dict[int, int] = {}
        sampled = []
        for _, group in frame.sort_values(
            ["event_id", "window_id"]
        ).groupby("event_id", sort=False):
            available = sorted(
                {int(value) for value in group["start_frame"].tolist()}
            )
            # Balanced assignment across events, with persistent-RNG
            # tie-breaking.  This avoids the group-local reset that made
            # every event select the same window position.
            least = min(start_counts.get(value, 0) for value in available)
            choices = [
                value
                for value in available
                if start_counts.get(value, 0) == least
            ]
            chosen_start = rng.choice(choices)
            start_counts[chosen_start] = (
                start_counts.get(chosen_start, 0) + 1
            )
            candidates = group[
                group["start_frame"].astype(int) == chosen_start
            ]
            sampled.append(
                candidates.iloc[[rng.randrange(len(candidates))]]
            )
        if not sampled:
            return frame.iloc[0:0].copy()
        return pd.concat(sampled).reset_index(drop=True)

    calibration_windows_one = _one_window_per_event(calibration_windows)
    independent_windows_one = _one_window_per_event(independent_windows)

    # Audit the old exploratory 128-window evaluation.
    legacy_windows = split_windows.sample(
        n=min(int(args.legacy_eval_windows), len(split_windows)),
        random_state=args.seed,
    ).reset_index(drop=True)
    legacy_events = set(legacy_windows["event_id"].astype(str))
    selection_set = set(selection_events)
    calibration_set = set(calibration_events)
    independent_set = set(independent_events)

    def _write(name: str, frame: pd.DataFrame) -> None:
        path = out_dir / name
        frame.to_csv(path, index=False)

    _write("selection_windows.csv", selection_windows)
    _write(
        "selection_events.csv",
        pd.DataFrame({"event_id": selection_events}),
    )
    _write("calibration_windows.csv", calibration_windows)
    _write(
        "calibration_windows_one_per_event.csv",
        calibration_windows_one,
    )
    _write(
        "calibration_events.csv",
        pd.DataFrame({"event_id": calibration_events}),
    )
    _write("independent_eval_windows.csv", independent_windows)
    _write(
        "independent_eval_windows_one_per_event.csv",
        independent_windows_one,
    )
    _write(
        "independent_eval_events.csv",
        pd.DataFrame({"event_id": independent_events}),
    )
    assignment = []
    for event_id in sorted(split_windows["event_id"].astype(str).unique()):
        assignment.append(
            {
                "event_id": event_id,
                "subset": (
                    "selection"
                    if event_id in selection_set
                    else "calibration"
                    if event_id in calibration_set
                    else "independent"
                    if event_id in independent_set
                    else "unassigned"
                ),
            }
        )
    _write("event_assignment.csv", pd.DataFrame(assignment))

    audit = {
        "split": args.split,
        "seed": int(args.seed),
        "selection_windows_requested": int(args.selection_windows),
        "legacy_eval_windows_requested": int(args.legacy_eval_windows),
        "counts": {
            "split_windows": int(len(split_windows)),
            "split_events": int(split_windows["event_id"].nunique()),
            "selection_windows": int(len(selection_windows)),
            "selection_events": int(len(selection_events)),
            "calibration_windows": int(len(calibration_windows)),
            "calibration_windows_one_per_event": int(
                len(calibration_windows_one)
            ),
            "calibration_events": int(len(calibration_events)),
            "independent_windows": int(len(independent_windows)),
            "independent_windows_one_per_event": int(
                len(independent_windows_one)
            ),
            "independent_events": int(len(independent_events)),
            "legacy_eval_windows": int(len(legacy_windows)),
            "legacy_eval_events": int(len(legacy_events)),
        },
        "one_per_event_start_frame_counts": {
            "calibration": {
                str(key): int(value)
                for key, value in calibration_windows_one[
                    "start_frame"
                ].value_counts().sort_index().items()
            },
            "independent": {
                str(key): int(value)
                for key, value in independent_windows_one[
                    "start_frame"
                ].value_counts().sort_index().items()
            },
        },
        "intersections": {
            "selection_calibration_events": len(
                selection_set & calibration_set
            ),
            "selection_independent_events": len(
                selection_set & independent_set
            ),
            "calibration_independent_events": len(
                calibration_set & independent_set
            ),
            "legacy_eval_selection_events": len(
                legacy_events & selection_set
            ),
            "legacy_eval_selection_windows": int(
                legacy_windows["window_id"].isin(
                    selection_windows["window_id"]
                ).sum()
            ),
        },
        "window_id_fields": [
            "window_id",
            "event_id",
            "split",
            "start_frame",
        ],
    }
    (out_dir / "subset_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
