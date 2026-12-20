#!/usr/bin/env python
"""Oracle Gap analysis for the controlled P2.3A candidate library."""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from sevir_hwlm.evaluation.p23a_candidates import (
    subset_for_spatial_rhos,
)


REGIONAL_SCALES = (8, 32, 64)
SIGNED_SCALES = (8, 32, 64)
LEAD_GROUPS = ((0, 4), (4, 8), (8, 12))


def _nanmean(values: np.ndarray, axis=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(values, axis=axis)


def _nanargmin(values: np.ndarray) -> int | None:
    finite = np.isfinite(values)
    if not bool(finite.any()):
        return None
    return int(np.nanargmin(values))


def _objectives(npz, candidate_indices: list[int]) -> dict[str, np.ndarray]:
    scales = [int(value) for value in npz["scales"]]
    projections = [str(value) for value in npz["projections"]]
    crps = npz["crps"][:, :, :, :, :]
    scale_idx = [scales.index(scale) for scale in scales]
    mean_idx = projections.index("mean")
    signed_idx = [
        projections.index(name)
        for name in (
            "left_minus_right",
            "top_minus_bottom",
            "center_minus_surround",
        )
    ]
    crps = crps[..., candidate_indices]
    regional = _nanmean(
        crps[:, :, [scales.index(s) for s in REGIONAL_SCALES], mean_idx, :],
        axis=2,
    )
    signed = _nanmean(
        crps[:, :, [scales.index(s) for s in SIGNED_SCALES], :, :][
            :, :, :, signed_idx, :
        ],
        axis=(2, 3),
    )
    return {
        "regional": regional,
        "signed": signed,
        "mean_scale": crps[:, :, :, mean_idx, :],
        "signed_scale": _nanmean(
            crps[:, :, :, signed_idx, :], axis=3
        ),
    }


def _oracle_scores(loss: np.ndarray, fixed_index: int) -> dict[str, float]:
    # loss: [event, lead, candidate]
    fixed = float(_nanmean(loss[:, :, fixed_index]))
    n_events, n_leads, n_candidates = loss.shape
    lead_choices = []
    for lead in range(n_leads):
        lead_choices.append(
            _nanargmin(_nanmean(loss[:, lead, :], axis=0))
        )
    lead_values = np.full((n_events, n_leads), np.nan)
    for lead, candidate in enumerate(lead_choices):
        if candidate is not None:
            lead_values[:, lead] = loss[:, lead, candidate]
    lead_only = float(_nanmean(lead_values))
    event_values = np.full((n_events, n_leads), np.nan)
    event_choices = []
    for event in range(n_events):
        candidate = _nanargmin(
            _nanmean(loss[event, :, :], axis=0)
        )
        event_choices.append(candidate)
        if candidate is not None:
            event_values[event, :] = loss[event, :, candidate]
    event_only = float(_nanmean(event_values))
    group_values = np.full((n_events, n_leads), np.nan)
    for event in range(n_events):
        for start, end in LEAD_GROUPS:
            if start >= n_leads:
                continue
            end = min(end, n_leads)
            candidate = _nanargmin(
                _nanmean(loss[event, start:end, :], axis=0)
            )
            if candidate is not None:
                group_values[event, start:end] = loss[
                    event, start:end, candidate
                ]
    event_lead_group = float(_nanmean(group_values))
    return {
        "fixed": fixed,
        "lead_only": lead_only,
        "event_only": event_only,
        "event_lead_group": event_lead_group,
        "gap_lead_only": fixed - lead_only,
        "gap_event_only": fixed - event_only,
        "gap_event_lead_group": fixed - event_lead_group,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-npz", required=True)
    parser.add_argument("--independent-npz", required=True)
    parser.add_argument("--candidates-json", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--fixed-name", default="P22_M1_joint_l16_rho0.625")
    args = parser.parse_args()
    calibration = np.load(args.calibration_npz, allow_pickle=True)
    independent = np.load(args.independent_npz, allow_pickle=True)
    candidates = json.loads(
        Path(args.candidates_json).read_text(encoding="utf-8")
    )["candidates"]
    names = [row["name"] for row in candidates]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    m1_regional = names.index("spatial_l20_rho0.5")
    m1_joint = names.index(args.fixed_name)
    m5_joint = names.index("P22_M5_joint")
    calibration_obj = _objectives(
        calibration, list(range(len(names)))
    )
    independent_obj = _objectives(
        independent, list(range(len(names)))
    )
    regional_ref = float(
        _nanmean(calibration_obj["regional"][:, :, m1_regional])
    )
    signed_ref = float(
        _nanmean(calibration_obj["signed"][:, :, m1_regional])
    )
    def joint_obj(obj):
        return (
            0.5 * obj["regional"] / regional_ref
            + 0.5 * obj["signed"] / signed_ref
        )
    calibration_obj["joint"] = joint_obj(calibration_obj)
    independent_obj["joint"] = joint_obj(independent_obj)
    fixed_candidates = {}
    for objective in ("regional", "signed", "joint"):
        values = _nanmean(
            calibration_obj[objective], axis=(0, 1)
        )
        fixed_candidates[objective] = int(np.nanargmin(values))
    subsets = {
        "small_17": (0.5,),
        "medium_25": (0.25, 0.5),
        "main_33": (0.25, 0.5, 0.75),
    }
    rows = []
    for library_name, rhos in subsets.items():
        selected_candidates = subset_for_spatial_rhos(candidates, rhos)
        selected_names = [row["name"] for row in selected_candidates]
        selected_indices = [names.index(name) for name in selected_names]
        cal_subset = _objectives(calibration, selected_indices)
        ind_subset = _objectives(independent, selected_indices)
        cal_subset["joint"] = joint_obj(cal_subset)
        ind_subset["joint"] = joint_obj(ind_subset)
        for objective in ("regional", "signed", "joint"):
            cal_fixed = int(
                np.nanargmin(
                    _nanmean(cal_subset[objective], axis=(0, 1))
                )
            )
            local_fixed_name = selected_names[cal_fixed]
            fixed_local = selected_names.index(args.fixed_name)
            fixed_m1regional = selected_names.index("spatial_l20_rho0.5")
            for fixed_label, fixed_local_idx in (
                ("fixed_best", cal_fixed),
                ("P22_M1_joint", fixed_local),
                ("P22_M1_regional", fixed_m1regional),
            ):
                scores = _oracle_scores(
                    ind_subset[objective], fixed_local_idx
                )
                rows.append(
                    {
                        "library": library_name,
                        "library_size": len(selected_names),
                        "objective": objective,
                        "fixed_label": fixed_label,
                        "fixed_candidate": selected_names[fixed_local_idx],
                        "calibration_fixed_best": local_fixed_name,
                        **scores,
                    }
                )
    oracle_table = pd.DataFrame(rows)
    oracle_table.to_csv(out_dir / "oracle_gaps.csv", index=False)
    transfer_rows = []
    for selection_objective in ("regional", "signed", "joint"):
        candidate = fixed_candidates[selection_objective]
        for evaluation_objective in ("regional", "signed", "joint"):
            transfer_rows.append(
                {
                    "selection_objective": selection_objective,
                    "selected_candidate": names[candidate],
                    "evaluation_objective": evaluation_objective,
                    "independent_score": float(
                        _nanmean(
                            independent_obj[evaluation_objective][
                                :, :, candidate
                            ]
                        )
                    ),
                }
            )
    transfer_table = pd.DataFrame(transfer_rows)
    transfer_table.to_csv(
        out_dir / "selection_transfer.csv", index=False
    )
    p22_candidate_rows = []
    for label, index in (
        ("P22_M1_regional", m1_regional),
        ("P22_M1_joint", m1_joint),
        ("P22_M5_joint", m5_joint),
    ):
        p22_candidate_rows.append(
            {
                "label": label,
                "candidate": names[index],
                "regional": float(
                    _nanmean(
                        independent_obj["regional"][:, :, index]
                    )
                ),
                "signed": float(
                    _nanmean(
                        independent_obj["signed"][:, :, index]
                    )
                ),
                "joint": float(
                    _nanmean(
                        independent_obj["joint"][:, :, index]
                    )
                ),
            }
        )
    pd.DataFrame(p22_candidate_rows).to_csv(
        out_dir / "p22_candidate_scores.csv", index=False
    )
    # Per-scale oracle gaps for regional mean and signed composite.
    scale_rows = []
    scales = [int(value) for value in independent["scales"]]
    for scale_index, scale in enumerate(scales):
        for objective_type, array in (
            ("regional", independent_obj["mean_scale"]),
            ("signed", independent_obj["signed_scale"]),
        ):
            loss = array[:, :, scale_index, :]
            cal_loss = (
                calibration_obj["mean_scale"][
                    :, :, scale_index, :
                ]
                if objective_type == "regional"
                else calibration_obj["signed_scale"][
                    :, :, scale_index, :
                ]
            )
            cal_fixed = int(
                np.nanargmin(_nanmean(cal_loss, axis=(0, 1)))
            )
            scores = _oracle_scores(loss, cal_fixed)
            scale_rows.append(
                {
                    "scale": scale,
                    "objective": objective_type,
                    "fixed_candidate": names[cal_fixed],
                    **scores,
                }
            )
    pd.DataFrame(scale_rows).to_csv(
        out_dir / "oracle_by_scale.csv", index=False
    )
    summary = {
        "candidate_library_size": len(names),
        "fixed_candidates_by_objective": {
            key: names[index]
            for key, index in fixed_candidates.items()
        },
        "regional_reference": regional_ref,
        "signed_reference": signed_ref,
        "fixed_name": args.fixed_name,
        "oracle_note": (
            "All oracle scores use independent target values for candidate "
            "selection and are diagnostic only; they are not deployable."
        ),
    }
    (out_dir / "oracle_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
