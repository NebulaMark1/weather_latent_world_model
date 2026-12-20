#!/usr/bin/env python
"""Analyze P2.2 regional calibration and build a signed shortlist."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


FAMILY_ORDER = (
    "M0_global",
    "M1_spatial",
    "M2_ind16_global",
    "M3_ind16_l64",
    "M4_ind16_l64_global",
    "M5_ind4_l16_l64_global",
)
COMPLEXITY = {family: index for index, family in enumerate(FAMILY_ORDER)}
SCALES = (8, 32, 64)


def _load_json(path: str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _weight_vector(
    candidate: dict[str, Any],
    components: list[str],
) -> np.ndarray:
    weights = candidate["weights"]
    values = []
    for component in components:
        if component == "independent":
            values.append(float(weights["independent"]))
        elif component == "global_shared":
            values.append(float(weights["global_shared"]))
        else:
            values.append(float(weights["finite"].get(component, 0.0)))
    return np.asarray(values, dtype=float)


def _weights_equal(first: dict[str, Any], second: dict[str, Any]) -> bool:
    if abs(
        float(first["independent"]) - float(second["independent"])
    ) > 1e-8:
        return False
    if abs(
        float(first["global_shared"]) - float(second["global_shared"])
    ) > 1e-8:
        return False
    first_finite = first.get("finite", {})
    second_finite = second.get("finite", {})
    if set(first_finite) != set(second_finite):
        return False
    return all(
        abs(float(first_finite[key]) - float(second_finite[key])) <= 1e-8
        for key in first_finite
    )


def _canonical_components(candidates: list[dict[str, Any]]) -> list[str]:
    components: list[str] = []
    for candidate in candidates:
        for component in candidate["family_components"]:
            if component not in components:
                components.append(component)
    return components


def _bootstrap_noise(
    per_event_s: np.ndarray,
    families: np.ndarray,
    *,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    n_candidates, n_windows = per_event_s.shape
    rng = np.random.default_rng(seed)
    indices = rng.integers(
        0, n_windows, size=(n_bootstrap, n_windows)
    )
    family_names = list(FAMILY_ORDER)
    overall_counts = {family: 0 for family in family_names}
    family_selected = {
        family: [] for family in family_names
    }
    single_vs_multi = []
    for sample in range(n_bootstrap):
        means = per_event_s[:, indices[sample]].mean(axis=1)
        best = int(np.argmin(means))
        best_family = str(families[best])
        overall_counts[best_family] += 1
        for family in family_names:
            family_idx = np.where(families == family)[0]
            family_selected[family].append(
                int(family_idx[np.argmin(means[family_idx])])
            )
        single_idx = np.where(
            np.isin(families, ["M0_global", "M1_spatial"])
        )[0]
        multi_idx = np.where(
            np.isin(
                families,
                [
                    "M2_ind16_global",
                    "M3_ind16_l64",
                    "M4_ind16_l64_global",
                    "M5_ind4_l16_l64_global",
                ],
            )
        )[0]
        single_vs_multi.append(
            float(
                means[single_idx].min()
                - means[multi_idx].min()
            )
        )
    return {
        "overall_family_counts": overall_counts,
        "family_selected_indices": family_selected,
        "single_minus_multiscale": np.asarray(single_vs_multi),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coarse-json", required=True)
    parser.add_argument("--local-json", required=True)
    parser.add_argument("--coarse-per-event", required=True)
    parser.add_argument("--local-per-event", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--n-bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--simplicity-tolerance",
        type=float,
        default=1e-4,
        help="predeclared practical tolerance for preferring simpler families",
    )
    parser.add_argument("--shortlist-top", type=int, default=10)
    parser.add_argument("--shortlist-per-family", type=int, default=2)
    args = parser.parse_args()

    coarse_payload = _load_json(args.coarse_json)
    local_payload = _load_json(args.local_json)
    candidates = (
        list(coarse_payload["candidates"])
        + list(local_payload["candidates"])
    )
    all_names = [candidate["name"] for candidate in candidates]
    seen: dict[str, dict[str, Any]] = {}
    keep: list[int] = []
    unique_candidates = []
    for index, candidate in enumerate(candidates):
        name = str(candidate["name"])
        if name in seen:
            if not _weights_equal(
                seen[name]["weights"], candidate["weights"]
            ):
                raise SystemExit(
                    f"duplicate candidate name with different weights: {name}"
                )
            continue
        seen[name] = candidate
        keep.append(index)
        unique_candidates.append(candidate)
    candidates = unique_candidates
    names = [candidate["name"] for candidate in candidates]
    coarse_npz = np.load(args.coarse_per_event, allow_pickle=True)
    local_npz = np.load(args.local_per_event, allow_pickle=True)
    if not np.array_equal(coarse_npz["event_ids"], local_npz["event_ids"]):
        raise SystemExit("coarse/local event order differs")
    if not np.array_equal(coarse_npz["scales"], local_npz["scales"]):
        raise SystemExit("coarse/local scales differ")
    if list(map(str, coarse_npz["scales"])) != [str(scale) for scale in SCALES]:
        raise SystemExit("unexpected calibration scales")
    crps_all = np.concatenate(
        [coarse_npz["per_event_crps"], local_npz["per_event_crps"]],
        axis=2,
    )
    pvar_all = np.concatenate(
        [
            coarse_npz["per_event_predictive_variance"],
            local_npz["per_event_predictive_variance"],
        ],
        axis=2,
    )
    keep_array = np.asarray(keep, dtype=int)
    crps = crps_all[:, :, keep_array]
    pvar = pvar_all[:, :, keep_array]
    if "valid_counts" in coarse_npz and "valid_counts" in local_npz:
        if not np.array_equal(
            coarse_npz["valid_counts"], local_npz["valid_counts"]
        ):
            raise SystemExit("coarse/local valid counts differ")
        valid_counts = coarse_npz["valid_counts"]
    else:
        valid_counts = None
    per_event_s = crps.mean(axis=1).T
    scale_means = crps.mean(axis=0).T
    pvar_means = pvar.mean(axis=0).T
    event_ids = [str(value) for value in coarse_npz["event_ids"]]
    families = np.asarray([candidate["family"] for candidate in candidates])
    if set(map(str, families)) != set(FAMILY_ORDER):
        raise SystemExit("missing model family in calibration candidates")
    candidate_rows = []
    for index, candidate in enumerate(candidates):
        row = {
            "family": candidate["family"],
            "name": candidate["name"],
            "weights": json.dumps(candidate["weights"]),
            "n_windows": len(event_ids),
            "mean_analytic_crps": float(per_event_s[index].mean()),
        }
        for scale_index, scale in enumerate(SCALES):
            row[f"analytic_crps_r{scale}"] = float(
                scale_means[index, scale_index]
            )
            row[f"predictive_variance_r{scale}"] = float(
                pvar_means[index, scale_index]
            )
        candidate_rows.append(row)
    table = pd.DataFrame(candidate_rows)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "regional_candidates.csv", index=False)
    family_rows = []
    for family in FAMILY_ORDER:
        family_idx = np.where(families == family)[0]
        best = int(family_idx[np.argmin(table.loc[family_idx, "mean_analytic_crps"].to_numpy())])
        family_rows.append(
            {
                "family": family,
                "name": candidates[best]["name"],
                "weights": json.dumps(candidates[best]["weights"]),
                "n_components": len(candidates[best]["family_components"]),
                "mean_analytic_crps": float(per_event_s[best].mean()),
                "r8": float(scale_means[best, 0]),
                "r32": float(scale_means[best, 1]),
                "r64": float(scale_means[best, 2]),
            }
        )
    family_table = pd.DataFrame(family_rows)
    family_table.to_csv(out_dir / "regional_family_winners.csv", index=False)
    raw_best = min(
        range(len(candidates)),
        key=lambda index: float(per_event_s[index].mean()),
    )
    best_value = float(per_event_s[raw_best].mean())
    # Simplicity preference: among candidates within the predeclared tolerance,
    # keep the family with the fewest bases / lowest complexity rank.
    eligible = [
        index
        for index in range(len(candidates))
        if float(per_event_s[index].mean()) <= best_value + args.simplicity_tolerance
    ]
    eligible.sort(
        key=lambda index: (
            COMPLEXITY[str(families[index])],
            float(per_event_s[index].mean()),
        )
    )
    selected = eligible[0]
    bootstrap = _bootstrap_noise(
        per_event_s,
        families,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )
    stability_rows = []
    family_weights = {}
    for family in FAMILY_ORDER:
        family_candidates = [
            candidate
            for candidate in candidates
            if candidate["family"] == family
        ]
        components = _canonical_components(family_candidates)
        selected_indices = bootstrap["family_selected_indices"][family]
        weight_matrix = np.asarray(
            [
                _weight_vector(candidates[index], components)
                for index in selected_indices
            ]
        )
        family_weights[family] = {
            "components": components,
            "median": np.median(weight_matrix, axis=0).tolist(),
            "q25": np.percentile(weight_matrix, 25, axis=0).tolist(),
            "q75": np.percentile(weight_matrix, 75, axis=0).tolist(),
            "nonzero_frequency": (
                (weight_matrix > 0.0).mean(axis=0).tolist()
            ),
        }
        for component_index, component in enumerate(components):
            stability_rows.append(
                {
                    "family": family,
                    "component": component,
                    "median_weight": family_weights[family]["median"][
                        component_index
                    ],
                    "q25": family_weights[family]["q25"][component_index],
                    "q75": family_weights[family]["q75"][component_index],
                    "nonzero_frequency": family_weights[family][
                        "nonzero_frequency"
                    ][component_index],
                    "n_bootstrap": args.n_bootstrap,
                    "seed": args.seed,
                }
            )
    pd.DataFrame(stability_rows).to_csv(
        out_dir / "regional_selector_weight_stability.csv",
        index=False,
    )
    # Signed shortlist: all family winners, the regional-selected candidate,
    # top overall candidates, and top candidates per family.
    order = np.argsort(per_event_s.mean(axis=1))
    shortlist: list[int] = []
    for family_row in family_rows:
        index = names.index(family_row["name"])
        if index not in shortlist:
            shortlist.append(index)
    for index in map(int, order[: args.shortlist_top]):
        if index not in shortlist:
            shortlist.append(index)
    for family in FAMILY_ORDER:
        family_idx = np.where(families == family)[0]
        family_order = family_idx[
            np.argsort(per_event_s.mean(axis=1)[family_idx])
        ]
        for index in map(int, family_order[: args.shortlist_per_family]):
            if index not in shortlist:
                shortlist.append(index)
    shortlist_payload = {
        "note": (
            "signed auxiliary search is restricted to this regional shortlist; "
            "no independent data are used"
        ),
        "n_shortlist": len(shortlist),
        "n_candidates_total": len(candidates),
        "candidates": [candidates[index] for index in shortlist],
    }
    (out_dir / "signed_shortlist.json").write_text(
        json.dumps(shortlist_payload, indent=2) + "\n",
        encoding="utf-8",
    )
    selection_payload = {
        "criterion": "minimum equal-weight event-mean analytic regional CRPS at r8/r32/r64",
        "n_events": len(event_ids),
        "scales": list(SCALES),
        "n_candidates_total": len(candidates),
        "simplicity_tolerance": float(args.simplicity_tolerance),
        "raw_best": {
            "name": candidates[raw_best]["name"],
            "family": candidates[raw_best]["family"],
            "mean_analytic_crps": best_value,
        },
        "selected": {
            "name": candidates[selected]["name"],
            "family": candidates[selected]["family"],
            "weights": candidates[selected]["weights"],
            "mean_analytic_crps": float(per_event_s[selected].mean()),
        },
        "m1_reference": next(
            row for row in family_rows if row["family"] == "M1_spatial"
        ),
        "family_winners": family_rows,
        "bootstrap": {
            "n_bootstrap": args.n_bootstrap,
            "seed": args.seed,
            "overall_family_frequency": {
                family: count / args.n_bootstrap
                for family, count in bootstrap["overall_family_counts"].items()
            },
            "single_minus_multiscale": {
                "mean": float(
                    bootstrap["single_minus_multiscale"].mean()
                ),
                "q25": float(
                    np.percentile(
                        bootstrap["single_minus_multiscale"], 25
                    )
                ),
                "q50": float(
                    np.percentile(
                        bootstrap["single_minus_multiscale"], 50
                    )
                ),
                "q75": float(
                    np.percentile(
                        bootstrap["single_minus_multiscale"], 75
                    )
                ),
                "multiscale_better_frequency": float(
                    (
                        bootstrap["single_minus_multiscale"] > 0
                    ).mean()
                ),
            },
            "family_weights": family_weights,
        },
        "signed_shortlist": {
            "n_shortlist": len(shortlist),
            "path": "signed_shortlist.json",
        },
        "valid_counts_present": valid_counts is not None,
        "event_ids": event_ids,
    }
    (out_dir / "regional_selection.json").write_text(
        json.dumps(selection_payload, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "raw_best": selection_payload["raw_best"],
                "selected": selection_payload["selected"],
                "n_shortlist": len(shortlist),
            },
            indent=2,
            default=str,
        )
    )


if __name__ == "__main__":
    main()
