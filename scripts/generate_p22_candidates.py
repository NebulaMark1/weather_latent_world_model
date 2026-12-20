#!/usr/bin/env python
"""Generate P2.2 multi-scale simplex candidates (coarse or local refinement)."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Iterable

import pandas as pd


M1_LENGTHS = (4, 8, 12, 16, 20, 24, 32, 48, 64, 96, 128)
M1_RHOS = (0.25, 0.375, 0.5, 0.625, 0.75, 1.0)


def _finite_weights(lengths: Iterable[float], units: dict[float, int], total: int) -> dict[str, float]:
    return {
        f"{length:g}": units[length] / total
        for length in lengths
    }


def _candidate(
    family: str,
    name: str,
    *,
    independent: float,
    finite: dict[str, float],
    global_shared: float,
    family_components: list[str],
) -> dict[str, object]:
    return {
        "family": family,
        "name": name,
        "weights": {
            "independent": float(independent),
            "finite": {key: float(value) for key, value in finite.items()},
            "global_shared": float(global_shared),
        },
        "family_components": list(family_components),
    }


def _name(
    family: str,
    components: list[str],
    weights: dict[str, float],
) -> str:
    pieces = [family]
    for component in components:
        if component == "independent":
            pieces.append(f"ind{weights['independent']:.3f}")
        elif component == "global_shared":
            pieces.append(f"g{weights['global_shared']:.3f}")
        else:
            pieces.append(
                f"l{component}{weights['finite'][component]:.3f}"
            )
    return "_".join(pieces)


def _simplex(
    components: list[str],
    *,
    step: float,
    family: str,
) -> list[dict[str, object]]:
    total = int(round(1.0 / step))
    rows = []
    # Integer compositions of `total` over the components; at most 1001 rows.
    for prefix in itertools.product(range(total + 1), repeat=len(components) - 1):
        if sum(prefix) > total:
            continue
        units = list(prefix) + [total - sum(prefix)]
        weights = {
            "independent": 0.0,
            "finite": {},
            "global_shared": 0.0,
        }
        finite_lengths = []
        for component, unit in zip(components, units):
            value = unit / float(total)
            if component == "independent":
                weights["independent"] = value
            elif component == "global_shared":
                weights["global_shared"] = value
            else:
                length = float(component)
                finite_lengths.append(length)
                weights["finite"][f"{length:g}"] = value
        name = _name(family, components, weights)
        rows.append(
            _candidate(
                family,
                name,
                independent=weights["independent"],
                finite=weights["finite"],
                global_shared=weights["global_shared"],
                family_components=components,
            )
        )
    return rows


def coarse_candidates() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = [
        _candidate(
            "M0_global",
            "M0_global_rho0.25",
            independent=0.75,
            finite={},
            global_shared=0.25,
            family_components=["independent", "global_shared"],
        )
    ]
    for length in M1_LENGTHS:
        for rho in M1_RHOS:
            rows.append(
                _candidate(
                    "M1_spatial",
                    f"M1_spatial_l{length:g}_rho{rho:g}",
                    independent=1.0 - rho,
                    finite={f"{length:g}": rho},
                    global_shared=0.0,
                    family_components=["independent", f"{length:g}"],
                )
            )
    rows.extend(
        _simplex(
            ["independent", "16", "global_shared"],
            step=0.1,
            family="M2_ind16_global",
        )
    )
    rows.extend(
        _simplex(
            ["independent", "16", "64"],
            step=0.1,
            family="M3_ind16_l64",
        )
    )
    rows.extend(
        _simplex(
            ["independent", "16", "64", "global_shared"],
            step=0.1,
            family="M4_ind16_l64_global",
        )
    )
    rows.extend(
        _simplex(
            ["independent", "4", "16", "64", "global_shared"],
            step=0.1,
            family="M5_ind4_l16_l64_global",
        )
    )
    return rows


def _weights_from_candidate(candidate: dict[str, object]) -> dict[str, object]:
    return candidate["weights"]  # type: ignore[return-value]


def local_candidates(
    coarse_path: str,
    metrics_csv: str,
) -> list[dict[str, object]]:
    payload = json.loads(Path(coarse_path).read_text(encoding="utf-8"))
    coarse = {row["name"]: row for row in payload["candidates"]}
    table = pd.read_csv(metrics_csv)
    if table["family"].nunique() < 2:
        raise SystemExit("coarse metrics do not contain all families")
    local: list[dict[str, object]] = []
    for family in (
        "M2_ind16_global",
        "M3_ind16_l64",
        "M4_ind16_l64_global",
        "M5_ind4_l16_l64_global",
    ):
        subset = table[table["family"] == family]
        if subset.empty:
            raise SystemExit(f"no coarse candidates for {family}")
        best_name = str(
            subset.loc[subset["mean_analytic_crps"].idxmin(), "name"]
        )
        best = coarse[best_name]
        weights = _weights_from_candidate(best)
        components = list(best["family_components"])
        # Local +/-0.05 neighborhood with 0.025 spacing, projected to the simplex.
        free_components = components[:-1]
        allowed = []
        for component in free_components:
            if component == "independent":
                center = float(weights["independent"])
            elif component == "global_shared":
                center = float(weights["global_shared"])
            else:
                center = float(weights["finite"][component])
            values = []
            for step in range(-2, 3):
                value = center + 0.025 * step
                if 0.0 <= value <= 1.0:
                    values.append(round(value, 6))
            allowed.append(sorted(set(values)))
        seen = {
            tuple(
                [name, row["weights"]["independent"],
                 row["weights"]["global_shared"],
                 tuple(sorted(row["weights"]["finite"].items()))]
            )
            for name, row in coarse.items()
            if row["family"] == family
        }
        for values in itertools.product(*allowed):
            remaining = 1.0 - sum(values)
            if remaining < -1e-9 or remaining > 1.0 + 1e-9:
                continue
            candidate_weights = {
                "independent": 0.0,
                "finite": {},
                "global_shared": 0.0,
            }
            for component, value in zip(free_components, values):
                if component == "independent":
                    candidate_weights["independent"] = value
                elif component == "global_shared":
                    candidate_weights["global_shared"] = value
                else:
                    candidate_weights["finite"][component] = value
            last = components[-1]
            if last == "independent":
                candidate_weights["independent"] = remaining
            elif last == "global_shared":
                candidate_weights["global_shared"] = remaining
            else:
                candidate_weights["finite"][last] = remaining
            # Ensure all family members are present, including zero weights.
            for component in components:
                if component == "independent":
                    candidate_weights["independent"] = float(
                        candidate_weights["independent"]
                    )
                elif component == "global_shared":
                    candidate_weights["global_shared"] = float(
                        candidate_weights["global_shared"]
                    )
                else:
                    candidate_weights["finite"].setdefault(component, 0.0)
            # Keep the local neighborhood constraint for the last component.
            last_center = (
                float(weights["independent"])
                if last == "independent"
                else float(weights["global_shared"])
                if last == "global_shared"
                else float(weights["finite"][last])
            )
            last_value = (
                float(candidate_weights["independent"])
                if last == "independent"
                else float(candidate_weights["global_shared"])
                if last == "global_shared"
                else float(candidate_weights["finite"][last])
            )
            if abs(last_value - last_center) > 0.05 + 1e-8:
                continue
            candidate = _candidate(
                family,
                _name(family, components, candidate_weights),
                independent=candidate_weights["independent"],
                finite=candidate_weights["finite"],
                global_shared=candidate_weights["global_shared"],
                family_components=components,
            )
            key = (
                candidate["name"],
                candidate["weights"]["independent"],
                candidate["weights"]["global_shared"],
                tuple(
                    sorted(candidate["weights"]["finite"].items())
                ),
            )
            if key in seen:
                continue
            seen.add(key)
            local.append(candidate)
    return local


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["coarse", "local"], required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--coarse-json", default=None)
    parser.add_argument("--coarse-metrics-csv", default=None)
    args = parser.parse_args()
    if args.stage == "coarse":
        candidates = coarse_candidates()
    else:
        if args.coarse_json is None or args.coarse_metrics_csv is None:
            raise SystemExit(
                "local stage requires --coarse-json and --coarse-metrics-csv"
            )
        candidates = local_candidates(
            args.coarse_json, args.coarse_metrics_csv
        )
    payload = {
        "stage": args.stage,
        "step": 0.1 if args.stage == "coarse" else 0.025,
        "local_radius": None if args.stage == "coarse" else 0.05,
        "n_candidates": len(candidates),
        "candidates": candidates,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"stage": args.stage, "n_candidates": len(candidates)}, indent=2))


if __name__ == "__main__":
    main()
