#!/usr/bin/env python
"""Create unique P2.2 target configurations from calibration selections."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from generate_p22_candidates import _candidate


def _key(candidate: dict) -> tuple:
    weights = candidate["weights"]
    return (
        round(float(weights["independent"]), 8),
        round(float(weights["global_shared"]), 8),
        tuple(
            sorted(
                (str(length), round(float(value), 8))
                for length, value in weights["finite"].items()
            )
        ),
    )


def _weights(value):
    return json.loads(value) if isinstance(value, str) else value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regional-selection-json", required=True)
    parser.add_argument("--joint-selection-json", required=True)
    parser.add_argument(
        "--p21-spatial-config-json",
        default="outputs/p22-diagnostics/calibration/p21_spatial_l16_rho0.5.json",
    )
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    regional = json.loads(
        Path(args.regional_selection_json).read_text(encoding="utf-8")
    )
    joint = json.loads(
        Path(args.joint_selection_json).read_text(encoding="utf-8")
    )
    p21_config = json.loads(
        Path(args.p21_spatial_config_json).read_text(encoding="utf-8")
    )
    p21_weights = {
        "independent": float(p21_config.get("independent", 0.0)),
        "finite": {
            f"{float(item['length']):g}": float(item["weight"])
            for item in p21_config.get("finite", [])
        },
        "global_shared": float(p21_config.get("global_shared", 0.0)),
    }
    targets: list[dict] = []
    seen: dict[tuple, dict] = {}

    def add(label: str, family: str, weights: dict, source: str) -> None:
        candidate = {
            "family": family,
            "name": label,
            "weights": weights,
            "family_components": [
                "independent",
                *sorted(weights.get("finite", {}).keys(), key=float),
                "global_shared",
            ],
            "source": source,
        }
        key = _key(candidate)
        if key in seen:
            seen[key]["aliases"].append(label)
            return
        seen[key] = candidate
        candidate["aliases"] = []
        targets.append(candidate)

    for family_row in regional["family_winners"]:
        add(
            str(family_row["family"]),
            str(family_row["family"]),
            _weights(family_row["weights"]),
            "regional_family_winner",
        )
    add(
        "P22_regional_best",
        str(regional["selected"]["family"]),
        _weights(regional["selected"]["weights"]),
        "regional_selected",
    )
    add(
        "P22_joint_best",
        str(joint["selected"]["family"]),
        _weights(joint["selected"]["weights"]),
        "joint_selected",
    )
    add(
        "P21_spatial_l16_rho0.5",
        "P21_spatial",
        p21_weights,
        "P2.1 canonical spatial",
    )
    out_dir = Path(args.out_dir)
    config_dir = out_dir / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    for candidate in targets:
        config = {
            "independent": candidate["weights"]["independent"],
            "finite": [
                {"length": float(length), "weight": float(weight)}
                for length, weight in sorted(
                    candidate["weights"]["finite"].items(),
                    key=lambda item: float(item[0]),
                )
            ],
            "global_shared": candidate["weights"]["global_shared"],
        }
        candidate["config_path"] = str(config_dir / f"{candidate['name']}.json")
        (config_dir / f"{candidate['name']}.json").write_text(
            json.dumps(config, indent=2) + "\n", encoding="utf-8"
        )
    (out_dir / "targets.json").write_text(
        json.dumps(
            {
                "regional_selected": regional["selected"]["name"],
                "joint_selected": joint["selected"]["name"],
                "n_unique": len(targets),
                "targets": targets,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"n_unique": len(targets)}, indent=2))


if __name__ == "__main__":
    main()
