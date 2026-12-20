#!/usr/bin/env python
"""Select the P2.2 signed auxiliary configuration on its calibration shortlist."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _read(path: str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regional-selection-json", required=True)
    parser.add_argument("--regional-candidates-csv", required=True)
    parser.add_argument("--signed-shortlist-json", required=True)
    parser.add_argument("--signed-per-event", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--shortlist-note", default=None)
    args = parser.parse_args()
    regional = _read(args.regional_selection_json)
    shortlist = _read(args.signed_shortlist_json)
    npz = np.load(args.signed_per_event, allow_pickle=True)
    regional_table = pd.read_csv(args.regional_candidates_csv)
    regional_map = {
        str(row["name"]): float(row["mean_analytic_crps"])
        for _, row in regional_table.iterrows()
    }
    signed_names = [str(value) for value in npz["candidate_names"]]
    signed_per_event = np.asarray(
        npz["per_event_signed_composite"], dtype=np.float64
    )
    signed_means = signed_per_event.mean(axis=1)
    signed_map = {
        name: float(signed_means[index])
        for index, name in enumerate(signed_names)
    }
    m1_name = str(regional["m1_reference"]["name"])
    if m1_name not in regional_map or m1_name not in signed_map:
        raise SystemExit(
            f"M1 reference {m1_name!r} is missing from calibration maps"
        )
    regional_m1 = regional_map[m1_name]
    signed_m1 = signed_map[m1_name]
    rows = []
    for candidate in shortlist["candidates"]:
        name = str(candidate["name"])
        if name not in regional_map:
            raise SystemExit(
                f"shortlist candidate {name!r} missing from regional results"
            )
        if name not in signed_map:
            raise SystemExit(
                f"shortlist candidate {name!r} missing from signed results"
            )
        regional_s = regional_map[name]
        signed_s = signed_map[name]
        joint = 0.5 * (regional_s / regional_m1) + 0.5 * (
            signed_s / signed_m1
        )
        rows.append(
            {
                "family": candidate["family"],
                "name": name,
                "weights": json.dumps(candidate["weights"]),
                "regional_s": regional_s,
                "signed_s": signed_s,
                "regional_ratio_to_M1": regional_s / regional_m1,
                "signed_ratio_to_M1": signed_s / signed_m1,
                "joint_score": joint,
            }
        )
    table = pd.DataFrame(rows).sort_values("joint_score")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "joint_candidates.csv", index=False)
    selected = table.iloc[0].to_dict()
    payload = {
        "criterion": (
            "minimum S_joint = 0.5*S_regional/S_regional_M1 + "
            "0.5*S_signed/S_signed_M1, on the predeclared signed shortlist"
        ),
        "regional_M1_name": m1_name,
        "regional_M1_s": regional_m1,
        "signed_M1_s": signed_m1,
        "n_candidates_signed": len(rows),
        "n_regional_total": int(regional["n_candidates_total"]),
        "selected": selected,
        "shortlist_note": args.shortlist_note
        or "signed evaluation restricted to the calibration regional shortlist; "
        "see signed_shortlist.json",
        "candidates_csv": "joint_candidates.csv",
    }
    (out_dir / "joint_selection.json").write_text(
        json.dumps(payload, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, indent=2, default=str))


if __name__ == "__main__":
    main()
