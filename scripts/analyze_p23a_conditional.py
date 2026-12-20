#!/usr/bin/env python
"""Calibration-only event-split CV for low-cost conditional uncertainty."""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_p23a_oracle import (  # noqa: E402
    _nanmean,
    _objectives,
    _oracle_scores,
)


METHODS = ("fixed", "lead", "intensity", "lead_intensity", "ridge", "mlp")
CONDITIONAL_METHODS = ("lead", "intensity", "lead_intensity", "ridge", "mlp")
ALPHAS = (0.1, 1.0, 10.0, 100.0)


def _align_features(
    features: pd.DataFrame,
    event_ids: np.ndarray,
    leads: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    feature_columns = [
        column for column in features.columns if column != "event_id"
    ]
    lookup = {}
    for row in features.itertuples(index=False):
        lookup[(str(row.event_id), int(row.forecast_lead))] = [
            float(getattr(row, column)) for column in feature_columns
        ]
    out = np.empty(
        (len(event_ids), len(leads), len(feature_columns)),
        dtype=np.float64,
    )
    for event_index, event_id in enumerate(event_ids):
        for lead_index, lead in enumerate(leads):
            key = (str(event_id), int(lead))
            if key not in lookup:
                raise KeyError(f"missing features for {key}")
            out[event_index, lead_index] = lookup[key]
    return out, feature_columns


def _candidate_weights(candidates: list[dict]) -> np.ndarray:
    rows = []
    for candidate in candidates:
        weights = candidate["weights"]
        finite = {
            float(length): float(weight)
            for length, weight in weights.get("finite", {}).items()
        }
        rows.append(
            [
                float(weights.get("independent", 0.0)),
                finite.get(4.0, 0.0),
                finite.get(16.0, 0.0),
                finite.get(64.0, 0.0),
                float(weights.get("global_shared", 0.0)),
                sum(
                    weight
                    for length, weight in finite.items()
                    if length not in (4.0, 16.0, 64.0)
                ),
            ]
        )
    return np.asarray(rows, dtype=np.float64)


def _select_rule(
    method: str,
    train_indices: np.ndarray,
    loss: np.ndarray,
    features: np.ndarray,
    intensity_index: int,
) -> np.ndarray:
    """Return selected candidate per event/lead, fitted only on train events."""
    n_events, n_leads, n_candidates = loss.shape
    if method == "fixed":
        selected = int(
            np.nanargmin(_nanmean(loss[train_indices], axis=(0, 1)))
        )
        return np.full((n_events, n_leads), selected, dtype=int)
    if method == "lead":
        choices = [
            int(
                np.nanargmin(
                    _nanmean(loss[train_indices, lead, :], axis=0)
                )
            )
            for lead in range(n_leads)
        ]
        return np.tile(np.asarray(choices, dtype=int), (n_events, 1))
    intensity_values = features[train_indices, :, intensity_index]
    threshold = float(np.median(intensity_values))
    groups = features[:, :, intensity_index] > threshold
    if method == "intensity":
        choices = []
        for group in (False, True):
            mask = groups[train_indices]
            if not mask.any():
                choices.append(
                    int(
                        np.nanargmin(
                            _nanmean(loss[train_indices], axis=(0, 1))
                        )
                    )
                )
                continue
            choices.append(
                int(
                    np.nanargmin(
                        _nanmean(loss[train_indices][mask], axis=0)
                    )
                )
            )
        return np.where(groups, choices[1], choices[0])
    if method == "lead_intensity":
        selected = np.zeros((n_events, n_leads), dtype=int)
        for lead in range(n_leads):
            for group in (False, True):
                mask = groups[train_indices, lead]
                if mask.any():
                    candidate = int(
                        np.nanargmin(
                            _nanmean(
                                loss[train_indices, lead, :][mask],
                                axis=0,
                            )
                        )
                    )
                else:
                    candidate = int(
                        np.nanargmin(
                            _nanmean(
                                loss[train_indices, lead, :], axis=0
                            )
                        )
                    )
                selected[:, lead] = np.where(
                    groups[:, lead], candidate, selected[:, lead]
                )
        return selected
    raise ValueError(f"unknown rule method {method}")


def _fit_predict_ridge(
    train_indices: np.ndarray,
    loss: np.ndarray,
    features: np.ndarray,
    alpha: float,
    target_features: np.ndarray | None = None,
) -> np.ndarray:
    _, _, n_candidates = loss.shape
    if target_features is None:
        target_features = features
    n_events, n_leads = target_features.shape[:2]
    train_loss = loss[train_indices]
    valid = np.isfinite(train_loss).all(axis=(-1, -2))
    train_rows = np.argwhere(valid)
    x = features[train_indices][valid].reshape(
        -1, features.shape[-1]
    )
    y = train_loss[valid].reshape(-1, n_candidates)
    scaler = StandardScaler().fit(x)
    model = Ridge(alpha=alpha, fit_intercept=True)
    model.fit(scaler.transform(x), y)
    all_rows = np.argwhere(np.ones((n_events, n_leads), dtype=bool))
    predictions = model.predict(
        scaler.transform(
            target_features[all_rows[:, 0], all_rows[:, 1]]
        )
    )
    selected = np.argmin(predictions, axis=1)
    out = np.zeros((n_events, n_leads), dtype=int)
    out[all_rows[:, 0], all_rows[:, 1]] = selected
    return out


def _fit_predict_mlp(
    train_indices: np.ndarray,
    loss: np.ndarray,
    features: np.ndarray,
    seed: int,
    target_features: np.ndarray | None = None,
) -> np.ndarray:
    _, _, n_candidates = loss.shape
    if target_features is None:
        target_features = features
    n_events, n_leads = target_features.shape[:2]
    train_loss = loss[train_indices]
    valid = np.isfinite(train_loss).all(axis=(-1, -2))
    train_rows = np.argwhere(valid)
    x = features[train_indices][valid].reshape(
        -1, features.shape[-1]
    )
    y = train_loss[valid].reshape(-1, n_candidates)
    x_scaler = StandardScaler().fit(x)
    y_scale = float(np.std(y))
    if y_scale <= 0 or not np.isfinite(y_scale):
        y_scale = 1.0
    y_mean = float(np.mean(y))
    model = MLPRegressor(
        hidden_layer_sizes=(32,),
        activation="relu",
        alpha=1e-2,
        max_iter=500,
        random_state=seed,
        early_stopping=False,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(
            x_scaler.transform(x),
            (y - y_mean) / y_scale,
        )
    all_rows = np.argwhere(np.ones((n_events, n_leads), dtype=bool))
    predictions = model.predict(
        x_scaler.transform(
            target_features[all_rows[:, 0], all_rows[:, 1]]
        )
    )
    selected = np.argmin(predictions, axis=1)
    out = np.zeros((n_events, n_leads), dtype=int)
    out[all_rows[:, 0], all_rows[:, 1]] = selected
    return out


def _apply_rule_to_target(
    method: str,
    train_indices: np.ndarray,
    loss: np.ndarray,
    train_features: np.ndarray,
    target_features: np.ndarray,
    intensity_index: int,
) -> np.ndarray:
    """Fit a lead/intensity lookup rule on train events and apply elsewhere."""
    n_events, n_leads = target_features.shape[:2]
    if method == "fixed":
        selected = _select_rule(
            "fixed", train_indices, loss, train_features, intensity_index
        )[0, 0]
        return np.full((n_events, n_leads), selected, dtype=int)
    if method == "lead":
        choices = _select_rule(
            "lead", train_indices, loss, train_features, intensity_index
        )[0]
        return np.tile(choices, (n_events, 1))
    threshold = float(
        np.median(train_features[train_indices, :, intensity_index])
    )
    target_groups = target_features[:, :, intensity_index] > threshold
    train_groups = train_features[:, :, intensity_index] > threshold
    if method == "intensity":
        choices = []
        for group in (False, True):
            mask = train_groups[train_indices]
            if mask.any():
                choices.append(
                    int(
                        np.nanargmin(
                            _nanmean(
                                loss[train_indices][mask], axis=0
                            )
                        )
                    )
                )
            else:
                choices.append(
                    int(
                        np.nanargmin(
                            _nanmean(
                                loss[train_indices], axis=(0, 1)
                            )
                        )
                    )
                )
        return np.where(target_groups, choices[1], choices[0])
    if method == "lead_intensity":
        selected = np.zeros((n_events, n_leads), dtype=int)
        for lead in range(n_leads):
            for group in (False, True):
                mask = train_groups[train_indices, lead]
                if mask.any():
                    candidate = int(
                        np.nanargmin(
                            _nanmean(
                                loss[train_indices, lead, :][mask],
                                axis=0,
                            )
                        )
                    )
                else:
                    candidate = int(
                        np.nanargmin(
                            _nanmean(
                                loss[train_indices, lead, :], axis=0
                            )
                        )
                    )
                selected[:, lead] = np.where(
                    target_groups[:, lead], candidate, selected[:, lead]
                )
        return selected
    raise ValueError(method)


def _rows_loss(loss: np.ndarray, selected: np.ndarray) -> np.ndarray:
    e = np.arange(loss.shape[0])[:, None]
    t = np.arange(loss.shape[1])[None, :]
    return loss[e, t, selected]


def _holm(p_values: np.ndarray) -> np.ndarray:
    order = np.argsort(p_values)
    adjusted = np.empty_like(p_values, dtype=float)
    n = len(p_values)
    running = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, (n - rank) * p_values[index])
        running = max(running, value)
        adjusted[index] = running
    return adjusted


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-npz", required=True)
    parser.add_argument("--independent-npz", required=True)
    parser.add_argument("--calibration-features", required=True)
    parser.add_argument("--independent-features", required=True)
    parser.add_argument("--candidates-json", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    calibration = np.load(args.calibration_npz, allow_pickle=True)
    independent = np.load(args.independent_npz, allow_pickle=True)
    candidate_payload = json.loads(
        Path(args.candidates_json).read_text(encoding="utf-8")
    )
    candidates = candidate_payload["candidates"]
    names = [row["name"] for row in candidates]
    candidate_indices = list(range(len(names)))
    cal_features, feature_columns = _align_features(
        pd.read_csv(args.calibration_features),
        calibration["event_ids"],
        calibration["leads"],
    )
    ind_features, _ = _align_features(
        pd.read_csv(args.independent_features),
        independent["event_ids"],
        independent["leads"],
    )
    intensity_index = feature_columns.index("hist_vil_mean")
    weights = _candidate_weights(candidates)
    calibration_obj = _objectives(calibration, candidate_indices)
    independent_obj = _objectives(independent, candidate_indices)
    m1_regional = names.index("spatial_l20_rho0.5")
    regional_ref = float(
        _nanmean(calibration_obj["regional"][:, :, m1_regional])
    )
    signed_ref = float(
        _nanmean(calibration_obj["signed"][:, :, m1_regional])
    )
    for obj in (calibration_obj, independent_obj):
        obj["joint"] = (
            0.5 * obj["regional"] / regional_ref
            + 0.5 * obj["signed"] / signed_ref
        )
    n_events = len(calibration["event_ids"])
    rng = np.random.RandomState(args.seed)
    order = rng.permutation(n_events)
    fold_id = np.empty(n_events, dtype=int)
    fold_id[order] = np.arange(n_events) % args.folds
    fold_rows = []
    cv_scores = {}
    for objective in ("regional", "signed", "joint"):
        loss = calibration_obj[objective]
        cv_scores[objective] = {}
        for method in METHODS:
            if method in ("ridge", "mlp"):
                continue
            predictions = np.full(loss.shape[:2], np.nan)
            for fold in range(args.folds):
                train = np.where(fold_id != fold)[0]
                test = np.where(fold_id == fold)[0]
                selected = _select_rule(
                    method,
                    train,
                    loss,
                    cal_features,
                    intensity_index,
                )
                predictions[test] = _rows_loss(
                    loss, selected
                )[test]
            score = float(_nanmean(predictions))
            cv_scores[objective][method] = score
            fold_rows.append(
                {
                    "objective": objective,
                    "method": method,
                    "cv_score": score,
                    "alpha": np.nan,
                }
            )
    # Ridge alpha selected solely within calibration CV.
    for objective in ("regional", "signed", "joint"):
        loss = calibration_obj[objective]
        best_alpha = None
        best_score = float("inf")
        for alpha in ALPHAS:
            predictions = np.full(loss.shape[:2], np.nan)
            for fold in range(args.folds):
                train = np.where(fold_id != fold)[0]
                test = np.where(fold_id == fold)[0]
                selected = _fit_predict_ridge(
                    train,
                    loss,
                    cal_features,
                    alpha,
                )
                predictions[test] = _rows_loss(
                    loss, selected
                )[test]
            score = float(_nanmean(predictions))
            if score < best_score:
                best_score = score
                best_alpha = alpha
        cv_scores[objective]["ridge"] = best_score
        cv_scores[objective]["ridge_alpha"] = best_alpha
        fold_rows.append(
            {
                "objective": objective,
                "method": "ridge",
                "cv_score": best_score,
                "alpha": best_alpha,
            }
        )
    for objective in ("regional", "signed", "joint"):
        loss = calibration_obj[objective]
        predictions = np.full(loss.shape[:2], np.nan)
        for fold in range(args.folds):
            train = np.where(fold_id != fold)[0]
            test = np.where(fold_id == fold)[0]
            selected = _fit_predict_mlp(
                train,
                loss,
                cal_features,
                args.seed + fold,
            )
            predictions[test] = _rows_loss(loss, selected)[test]
        score = float(_nanmean(predictions))
        cv_scores[objective]["mlp"] = score
        fold_rows.append(
            {
                "objective": objective,
                "method": "mlp",
                "cv_score": score,
                "alpha": np.nan,
            }
        )
    pd.DataFrame(fold_rows).to_csv(
        out_dir / "conditional_cv_scores.csv", index=False
    )
    # Lock all policies on full calibration; evaluate independent.
    independent_scores = []
    selected_by_objective = {}
    for objective in ("regional", "signed", "joint"):
        cal_loss = calibration_obj[objective]
        ind_loss = independent_obj[objective]
        selected_by_objective[objective] = {}
        all_train = np.arange(n_events)
        for method in METHODS:
            if method == "fixed" or method in (
                "lead",
                "intensity",
                "lead_intensity",
            ):
                selected = _apply_rule_to_target(
                    method,
                    all_train,
                    cal_loss,
                    cal_features,
                    ind_features,
                    intensity_index,
                )
            elif method == "ridge":
                selected = _fit_predict_ridge(
                    all_train,
                    cal_loss,
                    cal_features,
                    float(cv_scores[objective]["ridge_alpha"]),
                    target_features=ind_features,
                )
            elif method == "mlp":
                selected = _fit_predict_mlp(
                    all_train,
                    cal_loss,
                    cal_features,
                    args.seed,
                    target_features=ind_features,
                )
            else:
                raise ValueError(method)
            scores = _rows_loss(ind_loss, selected)
            independent_scores.append(
                {
                    "objective": objective,
                    "method": method,
                    "independent_score": float(_nanmean(scores)),
                    "cv_score": float(cv_scores[objective][method]),
                }
            )
            selected_by_objective[objective][method] = (selected, scores)
    pd.DataFrame(independent_scores).to_csv(
        out_dir / "conditional_independent_scores.csv", index=False
    )
    # Bootstrap and Holm comparisons against the locked fixed policy.
    bootstrap_rows = []
    p_values = []
    for objective in ("regional", "signed", "joint"):
        fixed_scores = selected_by_objective[objective][
            "fixed"
        ][1]
        fixed_event = _nanmean(fixed_scores, axis=1)
        fixed_candidate_name = names[
            int(selected_by_objective[objective]["fixed"][0][0, 0])
        ]
        oracle_table = _oracle_scores(
            independent_obj[objective],
            names.index(fixed_candidate_name),
        )
        for method in CONDITIONAL_METHODS:
            scores = selected_by_objective[objective][method][1]
            event_scores = _nanmean(scores, axis=1)
            differences = fixed_event - event_scores
            valid = np.isfinite(differences)
            differences = differences[valid]
            boot = []
            rng_boot = np.random.RandomState(args.seed + 17)
            for _ in range(args.bootstrap):
                sample = differences[
                    rng_boot.randint(
                        0, len(differences), len(differences)
                    )
                ]
                boot.append(float(np.mean(sample)))
            boot_array = np.asarray(boot)
            mean_diff = float(np.mean(differences))
            lower = float(np.quantile(boot_array, 0.025))
            upper = float(np.quantile(boot_array, 0.975))
            p_value = float(
                min(
                    1.0,
                    2.0
                    * min(
                        (1.0 + np.sum(boot_array <= 0.0))
                        / (len(boot_array) + 1.0),
                        (1.0 + np.sum(boot_array >= 0.0))
                        / (len(boot_array) + 1.0),
                    ),
                )
            )
            p_values.append(p_value)
            oracle_gap = (
                oracle_table["fixed"]
                - oracle_table["event_lead_group"]
            )
            method_score = float(_nanmean(scores))
            recovered = (
                (oracle_table["fixed"] - method_score) / oracle_gap
                if oracle_gap > 0
                else np.nan
            )
            bootstrap_rows.append(
                {
                    "objective": objective,
                    "method": method,
                    "fixed_candidate": fixed_candidate_name,
                    "difference": mean_diff,
                    "ci_low": lower,
                    "ci_high": upper,
                    "p_value": p_value,
                    "oracle_fixed": oracle_table["fixed"],
                    "oracle_event_lead_group": oracle_table[
                        "event_lead_group"
                    ],
                    "oracle_gap_event_lead_group": oracle_gap,
                    "recovered_fraction": recovered,
                }
            )
    bootstrap_table = pd.DataFrame(bootstrap_rows)
    bootstrap_table["p_holm"] = _holm(
        bootstrap_table["p_value"].to_numpy()
    )
    bootstrap_table.to_csv(
        out_dir / "conditional_bootstrap_holm.csv", index=False
    )
    # Basis-weight and lead/intensity diagnostics for locked policies.
    lead_weight_rows = []
    intensity_weight_rows = []
    group_score_rows = []
    by_scale_rows = []
    intensity_threshold = float(
        np.median(cal_features[:, :, intensity_index])
    )
    groups = ind_features[:, :, intensity_index] > intensity_threshold
    leads = np.asarray(independent["leads"])
    for objective in ("regional", "signed", "joint"):
        for method in METHODS:
            selected, scores = selected_by_objective[objective][method]
            selected_weights = weights[selected]
            for lead_index, lead in enumerate(leads):
                lead_weight_rows.append(
                    {
                        "objective": objective,
                        "method": method,
                        "forecast_lead": int(lead),
                        "independent": float(
                            selected_weights[:, lead_index, 0].mean()
                        ),
                        "l4": float(
                            selected_weights[:, lead_index, 1].mean()
                        ),
                        "l16": float(
                            selected_weights[:, lead_index, 2].mean()
                        ),
                        "l64": float(
                            selected_weights[:, lead_index, 3].mean()
                        ),
                        "global": float(
                            selected_weights[:, lead_index, 4].mean()
                        ),
                        "other_finite": float(
                            selected_weights[:, lead_index, 5].mean()
                        ),
                    }
                )
            for group in (False, True):
                mask = groups[:, :] == group
                if mask.any():
                    intensity_weight_rows.append(
                        {
                            "objective": objective,
                            "method": method,
                            "intensity_group": "high"
                            if group
                            else "low",
                            "n_rows": int(mask.sum()),
                            "independent": float(
                                selected_weights[mask, 0].mean()
                            ),
                            "l4": float(
                                selected_weights[mask, 1].mean()
                            ),
                            "l16": float(
                                selected_weights[mask, 2].mean()
                            ),
                            "l64": float(
                                selected_weights[mask, 3].mean()
                            ),
                            "global": float(
                                selected_weights[mask, 4].mean()
                            ),
                            "other_finite": float(
                                selected_weights[mask, 5].mean()
                            ),
                        }
                    )
            for group in (False, True):
                for start, end in ((0, 4), (4, 8), (8, 12)):
                    mask = (groups[:, start:end] == group)
                    if mask.any():
                        group_score_rows.append(
                            {
                                "objective": objective,
                                "method": method,
                                "intensity_group": "high"
                                if group
                                else "low",
                                "lead_group": f"{start + 1}-{end}",
                                "score": float(
                                    _nanmean(
                                        scores[:, start:end][mask]
                                    )
                                ),
                            }
                        )
            for scale_index, scale in enumerate(independent["scales"]):
                regional_scale = independent_obj["mean_scale"][
                    :, :, scale_index, :
                ]
                signed_scale = independent_obj["signed_scale"][
                    :, :, scale_index, :
                ]
                by_scale_rows.append(
                    {
                        "objective": objective,
                        "method": method,
                        "scale": int(scale),
                        "regional_score": float(
                            _nanmean(
                                _rows_loss(
                                    regional_scale, selected
                                )
                            )
                        ),
                        "signed_score": float(
                            _nanmean(
                                _rows_loss(
                                    signed_scale, selected
                                )
                            )
                        ),
                    }
                )
    pd.DataFrame(lead_weight_rows).to_csv(
        out_dir / "conditional_weights_by_lead.csv", index=False
    )
    pd.DataFrame(intensity_weight_rows).to_csv(
        out_dir / "conditional_weights_by_intensity.csv", index=False
    )
    pd.DataFrame(group_score_rows).to_csv(
        out_dir / "conditional_group_scores.csv", index=False
    )
    pd.DataFrame(by_scale_rows).to_csv(
        out_dir / "conditional_by_scale.csv", index=False
    )
    # High-error subset based on fixed policy's r128 regional score.
    fixed_r128 = independent_obj["mean_scale"][
        :, :, list(independent["scales"]).index(128), :
    ]
    fixed_selected = selected_by_objective["regional"][
        "fixed"
    ][0]
    fixed_r128_scores = _rows_loss(fixed_r128, fixed_selected)
    event_means = _nanmean(fixed_r128_scores, axis=1)
    valid_events = np.isfinite(event_means)
    threshold = float(np.quantile(event_means[valid_events], 0.75))
    high_events = np.where(event_means >= threshold)[0]
    high_rows = []
    for objective in ("regional", "signed", "joint"):
        for method in METHODS:
            selected, scores = selected_by_objective[objective][method]
            high_rows.append(
                {
                    "objective": objective,
                    "method": method,
                    "high_error_events": int(len(high_events)),
                    "r128_regional": float(
                        _nanmean(
                            _rows_loss(
                                fixed_r128, selected
                            )[high_events]
                        )
                    ),
                    "objective_score": float(
                        _nanmean(scores[high_events])
                    ),
                    "fixed_r128_threshold": threshold,
                }
            )
    pd.DataFrame(high_rows).to_csv(
        out_dir / "conditional_high_error.csv", index=False
    )
    payload = {
        "feature_columns": feature_columns,
        "n_folds": args.folds,
        "seed": args.seed,
        "candidate_library_size": len(names),
        "intensity_threshold": intensity_threshold,
        "ridge_alphas": {
            objective: cv_scores[objective]["ridge_alpha"]
            for objective in ("regional", "signed", "joint")
        },
        "mlp": {
            "hidden_layer_sizes": [32],
            "alpha": 1e-2,
            "max_iter": 500,
        },
        "note": (
            "Feature and hyperparameter selection uses calibration event-split "
            "CV only; independent evaluation is locked to the calibration policy."
        ),
    }
    (out_dir / "conditional_summary.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
