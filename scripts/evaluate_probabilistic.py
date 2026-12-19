#!/usr/bin/env python
"""Monte Carlo probabilistic evaluation for local/hierarchical Gaussian models."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sevir_hwlm.data.datamodule import collate_batch, create_dataset  # noqa: E402
from sevir_hwlm.evaluation.shared_noise import (  # noqa: E402
    combine_decoder_noise,
    draw_shared_noise,
    make_noise_generator,
)
from sevir_hwlm.losses.masked import per_frame_masked_mean  # noqa: E402
from sevir_hwlm.metrics.deterministic import (  # noqa: E402
    finalize_regression_metrics,
    masked_regression_sums,
)
from sevir_hwlm.metrics.probabilistic import (  # noqa: E402
    energy_score_per_frame,
    ensemble_coverage_membership,
    ensemble_crps,
    gaussian_crps,
    pearson_from_sums,
    regional_analytic_mixture_metrics,
    regional_analytic_shared_noise_metrics,
    regional_mixture_metrics,
    shuffle_ensemble_spatially,
    variogram_score,
    variogram_pair_counts,
)
from sevir_hwlm.metrics.thresholds import (  # noqa: E402
    finalize_threshold_metrics,
    threshold_counts,
)
from sevir_hwlm.models.gaussian import clamp_logvar  # noqa: E402
from sevir_hwlm.models.world_model import build_world_model  # noqa: E402
from sevir_hwlm.trainers.checkpoint import load_torch_state  # noqa: E402


def _accumulate_frame_metric(
    sums: list[float],
    counts: list[float],
    values: torch.Tensor,
    mask: torch.Tensor,
) -> None:
    per_frame, valid = per_frame_masked_mean(values, mask)
    for k in range(per_frame.shape[1]):
        active = valid[:, k] > 0
        sums[k] += float(per_frame[active, k].sum().item())
        counts[k] += float(active.sum().item())


def _finalize_frame_metric(
    sums: list[float], counts: list[float]
) -> dict:
    return {
        "per_lead": [
            None if counts[k] <= 0 else sums[k] / counts[k]
            for k in range(len(sums))
        ],
        "overall": sum(sums) / sum(counts) if sum(counts) > 0 else None,
        "valid_frames": [int(c) for c in counts],
    }


def _accumulate_lead_scores(
    sums: list[float], counts: list[float], scores: torch.Tensor
) -> None:
    if scores.ndim == 3:
        scores = scores.mean(dim=2)
    for k in range(scores.shape[1]):
        sums[k] += float(scores[:, k].sum().item())
        counts[k] += float(scores.shape[0])


def _finalize_regional_metrics(
    regional_sums: dict[tuple[int, str], dict[str, list[float]]],
    scales: list[int],
    categories: tuple[str, ...],
    n_leads: int,
    *,
    coverage_levels: tuple[float, ...] = (0.5, 0.9),
) -> dict:
    metric_names = [
        "mse",
        "mae",
        "crps",
        "latent_variance",
        "decoder_variance",
        "total_variance",
        "latent_fraction",
        "valid_pixels",
    ]
    for level in coverage_levels:
        metric_names.extend(
            [f"coverage_{level:g}", f"interval_width_{level:g}"]
        )
    results: dict[str, dict] = {}
    for scale in scales:
        by_category: dict[str, dict] = {}
        for category in categories:
            sums = regional_sums.get((scale, category))
            if sums is None:
                sums = {
                    name: [0.0] * n_leads
                    for name in metric_names
                }
                sums["n_regions"] = [0.0] * n_leads
            n_regions = sums["n_regions"]
            per_lead: dict[str, list] = {
                "n_regions": [int(x) for x in n_regions],
                "valid_pixels_mean": [],
            }
            for name in metric_names:
                values = []
                for k in range(n_leads):
                    count = n_regions[k]
                    if count <= 0:
                        values.append(None)
                    elif name == "valid_pixels":
                        values.append(sums[name][k] / count)
                    else:
                        values.append(sums[name][k] / count)
                key = "valid_pixels_mean" if name == "valid_pixels" else name
                per_lead[key] = values
            derived_names = (
                "rmse",
                "mean_predictive_variance",
                "sqrt_mean_predictive_variance",
                "spread_skill_ratio",
                "mean_bias",
                "residual_variance",
                "sample_variance",
                "latent_fraction_mean",
                "latent_fraction_ratio_of_means",
            )
            for name in derived_names:
                per_lead[name] = []
            error_sums = sums.get("error_sum", [0.0] * n_leads)
            sample_variance_sums = sums.get(
                "sample_variance", [0.0] * n_leads
            )
            for k in range(n_leads):
                count = n_regions[k]
                if count <= 0:
                    for name in derived_names:
                        per_lead[name].append(None)
                    continue
                mse = per_lead["mse"][k]
                total_variance = per_lead["total_variance"][k]
                latent_variance = per_lead["latent_variance"][k]
                bias = error_sums[k] / count
                residual_variance = max(mse - bias * bias, 0.0)
                per_lead["rmse"].append(math.sqrt(mse))
                per_lead["mean_predictive_variance"].append(total_variance)
                per_lead["sqrt_mean_predictive_variance"].append(
                    math.sqrt(total_variance)
                )
                per_lead["spread_skill_ratio"].append(
                    math.sqrt(total_variance) / math.sqrt(mse)
                    if mse > 0
                    else None
                )
                per_lead["mean_bias"].append(bias)
                per_lead["residual_variance"].append(residual_variance)
                per_lead["sample_variance"].append(
                    sample_variance_sums[k] / count
                )
                per_lead["latent_fraction_mean"].append(
                    per_lead["latent_fraction"][k]
                )
                per_lead["latent_fraction_ratio_of_means"].append(
                    latent_variance / total_variance
                    if total_variance > 0
                    else None
                )
            total_regions = sum(n_regions)
            overall: dict[str, float | int | None] = {
                "n_region_lead_pairs": int(total_regions),
            }
            for name in metric_names:
                key = "valid_pixels_mean" if name == "valid_pixels" else name
                if total_regions <= 0:
                    overall[key] = None
                else:
                    overall[key] = sum(sums[name]) / total_regions
            error_total = sum(error_sums)
            sample_variance_total = sum(sample_variance_sums)
            for name in derived_names:
                overall[name] = None
            if total_regions > 0:
                mse = overall["mse"]
                total_variance = overall["total_variance"]
                latent_variance = overall["latent_variance"]
                bias = error_total / total_regions
                overall["rmse"] = math.sqrt(mse)
                overall["mean_predictive_variance"] = total_variance
                overall["sqrt_mean_predictive_variance"] = math.sqrt(
                    total_variance
                )
                overall["spread_skill_ratio"] = (
                    math.sqrt(total_variance) / math.sqrt(mse)
                    if mse > 0
                    else None
                )
                overall["mean_bias"] = bias
                overall["residual_variance"] = max(
                    mse - bias * bias, 0.0
                )
                overall["sample_variance"] = (
                    sample_variance_total / total_regions
                )
                overall["latent_fraction_mean"] = overall[
                    "latent_fraction"
                ]
                overall["latent_fraction_ratio_of_means"] = (
                    latent_variance / total_variance
                    if total_variance > 0
                    else None
                )
            by_category[category] = {
                "per_lead": per_lead,
                "overall": overall,
            }
        results[str(scale)] = by_category
    return {
        "definition": (
            "Non-overlapping r x r regions; point metrics use the mixture "
            "mean and probability metrics use pooled decoder-field means. "
            "Regional variance decomposition uses the exact equal-weight "
            "Gaussian mixture formulas."
        ),
        "scales": scales,
        "categories": {
            "full": "all valid pixels",
            "valid_echo": "valid target pixels with positive VIL",
            "strong_echo": "valid target pixels above strong threshold",
            "strong_echo_history": (
                "target-valid pixels whose last historical VIL frame "
                "was above strong threshold"
            ),
            "strong_echo_history_any": (
                "target-valid pixels with any historical VIL frame "
                "above strong threshold"
            ),
        },
        "coverage_levels": list(coverage_levels),
        "results": results,
    }


def _finalize_analytic_regional_metrics(
    analytic_sums: dict[tuple[int, str], dict[str, list[float]]],
    analytic_pit_sums: dict[
        tuple[int, str], list[list[float]]
    ],
    scales: list[int],
    categories: tuple[str, ...],
    n_leads: int,
    *,
    coverage_levels: tuple[float, ...] = (0.5, 0.9),
    pit_bins: int = 10,
    quantile_iterations: int = 60,
) -> dict:
    results: dict[str, dict] = {}
    for scale in scales:
        by_category: dict[str, dict] = {}
        for category in categories:
            sums = analytic_sums.get((scale, category))
            if sums is None:
                sums = {
                    name: [0.0] * n_leads
                    for name in (
                        "analytic_nll",
                        "analytic_crps",
                        "analytic_predictive_variance",
                        "analytic_squared_error",
                        "analytic_absolute_error",
                    )
                }
                sums["n_regions"] = [0.0] * n_leads
                for level in coverage_levels:
                    sums[f"analytic_coverage_{level:g}"] = [0.0] * n_leads
                    sums[f"analytic_interval_width_{level:g}"] = [
                        0.0
                    ] * n_leads
            n_regions = sums.get("n_regions", [0.0] * n_leads)
            per_lead: dict[str, list] = {
                "n_regions": [int(x) for x in n_regions],
                "pit_hist": [],
                "pit_hist_normalized": [],
            }
            for name, values in sums.items():
                if name == "n_regions":
                    continue
                per_lead[name] = []
                for k in range(n_leads):
                    count = n_regions[k]
                    if count <= 0:
                        per_lead[name].append(None)
                    else:
                        per_lead[name].append(values[k] / count)
            variance_sums = sums.get(
                "analytic_predictive_variance", [0.0] * n_leads
            )
            squared_sums = sums.get(
                "analytic_squared_error", [0.0] * n_leads
            )
            per_lead["analytic_spread_skill_ratio"] = []
            for k in range(n_leads):
                count = n_regions[k]
                if (
                    count > 0
                    and variance_sums[k] >= 0
                    and squared_sums[k] > 0
                ):
                    per_lead["analytic_spread_skill_ratio"].append(
                        math.sqrt(variance_sums[k] / count)
                        / math.sqrt(squared_sums[k] / count)
                    )
                else:
                    per_lead["analytic_spread_skill_ratio"].append(None)
            pit = analytic_pit_sums.get(
                (scale, category),
                [[0.0] * pit_bins for _ in range(n_leads)],
            )
            for k in range(n_leads):
                counts = [int(x) for x in pit[k]]
                per_lead["pit_hist"].append(counts)
                count = n_regions[k]
                per_lead["pit_hist_normalized"].append(
                    [
                        value / count if count > 0 else None
                        for value in counts
                    ]
                )
            total_regions = sum(n_regions)
            overall: dict[str, float | int | None] = {
                "n_region_lead_pairs": int(total_regions),
            }
            for name, values in sums.items():
                if name == "n_regions":
                    continue
                overall[name] = (
                    sum(values) / total_regions
                    if total_regions > 0
                    else None
                )
            overall["analytic_spread_skill_ratio"] = None
            if (
                total_regions > 0
                and sum(
                    sums.get(
                        "analytic_squared_error", [0.0] * n_leads
                    )
                )
                > 0
            ):
                overall["analytic_spread_skill_ratio"] = (
                    math.sqrt(
                        sum(
                            sums.get(
                                "analytic_predictive_variance",
                                [0.0] * n_leads,
                            )
                        )
                        / total_regions
                    )
                    / math.sqrt(
                        sum(
                            sums.get(
                                "analytic_squared_error",
                                [0.0] * n_leads,
                            )
                        )
                        / total_regions
                    )
                )
            pit_overall = [
                sum(pit[k][b] for k in range(n_leads))
                for b in range(pit_bins)
            ]
            overall["pit_hist"] = [int(x) for x in pit_overall]
            overall["pit_hist_normalized"] = [
                value / total_regions if total_regions > 0 else None
                for value in pit_overall
            ]
            by_category[category] = {
                "per_lead": per_lead,
                "overall": overall,
            }
        results[str(scale)] = by_category
    return {
        "definition": (
            "Analytic equal-weight Gaussian mixture for each regional mean. "
            "For each component: mu_R=sum_i(mu_i)/N_R, "
            "var_R=sum_i(exp(logvar_i))/N_R^2. Quantiles use vectorized "
            "bisection. Regional variance floor is independent of the "
            "pixel decoder logvar clamp."
        ),
        "nll_constant_included": False,
        "region_variance_floor": 1e-30,
        "quantile_iterations": int(quantile_iterations),
        "pit_bins": int(pit_bins),
        "coverage_levels": list(coverage_levels),
        "categories": {
            "full": "all valid pixels",
            "valid_echo": "valid target pixels with positive VIL",
            "strong_echo": "valid target pixels above strong threshold",
            "strong_echo_history": (
                "target-valid pixels whose last historical VIL frame "
                "was above strong threshold"
            ),
            "strong_echo_history_any": (
                "target-valid pixels with any historical VIL frame "
                "above strong threshold"
            ),
        },
        "results": results,
    }


def _spatial_variogram_pairs(height: int, width: int) -> torch.Tensor:
    """Adjacent/medium/far spatial pairs, both pair orientations."""
    pairs: set[tuple[int, int]] = set()
    y_step = max(1, height // 8)
    x_step = max(1, width // 8)
    y_start = max(0, height // 16)
    x_start = max(0, width // 16)
    near = 1
    medium = max(2, min(height, width) // 16)
    far = max(4, min(height, width) // 4)
    offsets = [
        (0, near),
        (near, 0),
        (0, medium),
        (medium, 0),
        (0, far),
        (far, 0),
    ]
    for y in range(y_start, height, y_step):
        for x in range(x_start, width, x_step):
            a = y * width + x
            for dy, dx in offsets:
                y2, x2 = y + dy, x + dx
                if y2 < height and x2 < width:
                    b = y2 * width + x2
                    if b != a:
                        pairs.add((a, b))
                        pairs.add((b, a))
    if not pairs:
        n = height * width
        for a in range(n):
            for b in range(a + 1, n):
                pairs.add((a, b))
                pairs.add((b, a))
    return torch.tensor(sorted(pairs), dtype=torch.long)


def _spatial_variogram_pairs_by_band(
    height: int,
    width: int,
    positions: int = 16,
) -> dict[str, torch.Tensor]:
    """Dense near/medium/far spatial pairs with both orientations."""
    near = 1
    medium = max(2, min(height, width) // 16)
    far = max(4, min(height, width) // 4)
    bands = {"near": near, "medium": medium, "far": far}
    positions = max(2, int(positions))
    y_step = max(1, height // positions)
    x_step = max(1, width // positions)
    y_start = max(0, height // (2 * positions))
    x_start = max(0, width // (2 * positions))
    band_pairs: dict[str, set[tuple[int, int]]] = {
        name: set() for name in bands
    }
    all_pairs: set[tuple[int, int]] = set()
    for name, distance in bands.items():
        offsets = [(0, distance), (distance, 0)]
        pairs = band_pairs[name]
        for y in range(y_start, height, y_step):
            for x in range(x_start, width, x_step):
                a = y * width + x
                for dy, dx in offsets:
                    y2, x2 = y + dy, x + dx
                    if y2 < height and x2 < width:
                        b = y2 * width + x2
                        if b != a:
                            pairs.add((a, b))
                            pairs.add((b, a))
        all_pairs |= pairs
    result = {
        name: torch.tensor(sorted(pairs), dtype=torch.long)
        for name, pairs in band_pairs.items()
    }
    result["all"] = torch.tensor(sorted(all_pairs), dtype=torch.long)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument(
        "--manifest-csv",
        default=None,
        help="optional window manifest CSV (e.g. calibration/independent subset)",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--mc-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--coverage-levels", nargs="+", type=float, default=[0.5, 0.9])
    parser.add_argument(
        "--reliability",
        action="store_true",
        help="also compute a 10%%..90%% nominal-coverage reliability curve",
    )
    parser.add_argument("--variogram-p", type=float, default=0.5)
    parser.add_argument(
        "--energy-score-p",
        type=float,
        default=1.0,
        choices=[1.0, 2.0],
        help="Energy Score exponent; p=1 is the fixed default.",
    )
    parser.add_argument(
        "--energy-max-pixels",
        type=int,
        default=None,
        help="optionally subsample valid pixels for the Energy Score",
    )
    parser.add_argument(
        "--sample-global",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="sample global factors; --no-sample-global pins them to their mean",
    )
    parser.add_argument(
        "--sample-local",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="sample local latents; --no-sample-local pins them to their mean",
    )
    parser.add_argument(
        "--global-mean-history",
        action="store_true",
        help="pin the historical posterior global factor to its mean",
    )
    parser.add_argument(
        "--global-mean-future",
        action="store_true",
        help="pin the future prior global factor to its mean",
    )
    parser.add_argument(
        "--variogram-grid",
        type=int,
        default=16,
        help="number of spatial grid positions per axis for dense variograms",
    )
    parser.add_argument(
        "--regional-metrics",
        action="store_true",
        help="also compute multi-scale regional-mean diagnostics",
    )
    parser.add_argument(
        "--regional-scales",
        nargs="+",
        type=int,
        default=[1, 4, 8, 16, 32, 64],
    )
    parser.add_argument(
        "--strong-threshold",
        type=float,
        default=133.0,
        help="raw VIL threshold defining the strong-echo region",
    )
    parser.add_argument(
        "--analytic-regional",
        action="store_true",
        help="compute analytic Gaussian-mixture regional probabilities",
    )
    parser.add_argument(
        "--analytic-categories",
        nargs="+",
        default=["full"],
        choices=[
            "full",
            "valid_echo",
            "strong_echo",
            "strong_echo_history",
            "strong_echo_history_any",
        ],
    )
    parser.add_argument("--analytic-pit-bins", type=int, default=10)
    parser.add_argument(
        "--analytic-quantile-iterations", type=int, default=60
    )
    parser.add_argument(
        "--ensemble-shuffle-seeds",
        nargs="+",
        type=int,
        default=[],
        help="evaluation-only spatial ensemble-member shuffle controls",
    )
    parser.add_argument(
        "--shared-noise-rho",
        type=float,
        default=0.0,
        help="A2 inference-only shared spatial-noise strength rho in [0,1]",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--out", default=None)
    parser.add_argument(
        "--drop-modalities",
        nargs="+",
        default=[],
        choices=["vil", "ir069", "ir107"],
        help="zero and mask input modalities for missing-modality tests",
    )
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    checkpoint = load_torch_state(checkpoint_path)
    cfg = checkpoint["config"]
    model_cfg = cfg["model"]
    local_gaussian = bool(model_cfg.get("use_local_gaussian", False))
    use_global = bool(model_cfg.get("use_global_gaussian", False))
    use_a2 = bool(model_cfg.get("use_a2_gaussian", False))
    shared_noise_rho = float(args.shared_noise_rho)
    if not 0.0 <= shared_noise_rho <= 1.0:
        raise SystemExit("--shared-noise-rho must be in [0, 1]")
    if shared_noise_rho > 0 and not (use_a2 or local_gaussian):
        raise SystemExit(
            "--shared-noise-rho requires a local/hierarchical or A2 model"
        )
    if not local_gaussian and not use_a2:
        raise SystemExit(
            "probabilistic evaluation requires a local or hierarchical Gaussian model"
        )
    if use_a2:
        model_sampling_kwargs = {}
    elif use_global:
        model_sampling_kwargs = {
            "sample_global": bool(args.sample_global),
            "sample_local": bool(args.sample_local),
            "global_mean_history": bool(args.global_mean_history),
            "global_mean_future": bool(args.global_mean_future),
        }
    else:
        model_sampling_kwargs = {
            "sample_local": bool(args.sample_local),
        }
    mc_samples = int(
        args.mc_samples
        if args.mc_samples is not None
        else cfg.get("evaluation", {}).get("mc_samples", 20)
    )
    if mc_samples <= 0:
        raise SystemExit("--mc-samples must be positive")

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    use_amp = bool(args.amp) and device.type == "cuda"
    training = cfg["training"]
    batch_size = int(args.batch_size or 1)
    num_workers = int(
        args.num_workers
        if args.num_workers is not None
        else training.get("num_workers", 4)
    )
    seed = int(args.seed if args.seed is not None else cfg.get("seed", 0))
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    noise_generator = (
        make_noise_generator(device, seed + 0x5EED)
        if local_gaussian and not use_a2 and shared_noise_rho > 0
        else None
    )
    shuffle_seeds = list(
        dict.fromkeys(int(value) for value in args.ensemble_shuffle_seeds)
    )
    shuffle_generators = {
        value: torch.Generator(
            device=device.type if device.type == "cuda" else "cpu"
        ).manual_seed(value)
        for value in shuffle_seeds
    }

    dataset = create_dataset(
        cfg,
        args.split,
        max_windows=args.max_windows,
        manifest_path=args.manifest_csv,
        seed=seed,
    )
    if len(dataset) == 0:
        raise SystemExit(f"split {args.split!r} is empty")
    loader_kwargs = {}
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_batch,
        **loader_kwargs,
    )
    model = build_world_model(cfg).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    input_modalities = tuple(
        cfg["data"].get("input_modalities", ("vil", "ir069", "ir107"))
    )
    drop_set = set(args.drop_modalities)
    effective_drop = [
        modality for modality in model.encoder.modalities if modality in drop_set
    ]

    n_leads = int(model_cfg.get("forecast_frames", 12))
    thresholds = [
        float(t)
        for t in cfg.get("evaluation", {}).get(
            "thresholds", [16, 74, 133, 160, 181, 219]
        )
    ]
    coverage_levels = [float(level) for level in args.coverage_levels]
    if any(not 0.0 < level < 1.0 for level in coverage_levels):
        raise SystemExit("coverage levels must be in (0, 1)")
    reliability_levels = (
        [i / 10.0 for i in range(1, 10)] if args.reliability else []
    )
    all_coverage_levels = list(
        dict.fromkeys(coverage_levels + reliability_levels)
    )
    # The decoder upsamples the latent grid by 8 in each dimension.
    vil_height = int(model_cfg.get("latent_height", 48)) * 8
    vil_width = int(model_cfg.get("latent_width", 48)) * 8
    pairs = _spatial_variogram_pairs(vil_height, vil_width)
    variogram_band_pairs = _spatial_variogram_pairs_by_band(
        vil_height, vil_width, positions=args.variogram_grid
    )
    variogram_band_distances = {
        "near": 1,
        "medium": max(2, min(vil_height, vil_width) // 16),
        "far": max(4, min(vil_height, vil_width) // 4),
    }
    regional_enabled = bool(
        args.regional_metrics or args.analytic_regional or shuffle_seeds
    )
    regional_scales = list(dict.fromkeys(int(r) for r in args.regional_scales))
    regional_categories = (
        "full",
        "valid_echo",
        "strong_echo",
        "strong_echo_history",
        "strong_echo_history_any",
    )
    analytic_categories = (
        tuple(dict.fromkeys(args.analytic_categories))
        if args.analytic_regional
        else ()
    )
    if args.analytic_regional:
        if int(args.analytic_pit_bins) <= 0:
            raise SystemExit("--analytic-pit-bins must be positive")
        if int(args.analytic_quantile_iterations) <= 0:
            raise SystemExit(
                "--analytic-quantile-iterations must be positive"
            )
    if regional_enabled:
        if any(scale <= 0 for scale in regional_scales):
            raise SystemExit("--regional-scales must be positive")
        for scale in regional_scales:
            if vil_height % scale != 0 or vil_width % scale != 0:
                raise SystemExit(
                    "regional scales must divide the target spatial size"
                )
    regional_sums: dict[
        tuple[int, str], dict[str, list[float]]
    ] = {}
    analytic_sums: dict[
        tuple[int, str], dict[str, list[float]]
    ] = {}
    analytic_pit_sums: dict[
        tuple[int, str], list[list[float]]
    ] = {}
    shuffle_accum: dict[int, dict] = {
        value: {
            "regional": {},
            "variogram": {
                name: {
                    "sums": [0.0] * n_leads,
                    "counts": [0.0] * n_leads,
                }
                for name in variogram_band_pairs
            },
            "pixel_crps_max_abs_diff": 0.0,
            "pixel_sample_mean_max_abs_diff": 0.0,
        }
        for value in shuffle_seeds
    }

    squared = [0.0] * n_leads
    absolute = [0.0] * n_leads
    counts = [0.0] * n_leads
    th_hits = [[0.0] * n_leads for _ in thresholds]
    th_misses = [[0.0] * n_leads for _ in thresholds]
    th_false_alarms = [[0.0] * n_leads for _ in thresholds]
    metric_names = (
        "mixture_nll",
        "mean_component_nll",
        "crps_ensemble",
        "crps_gaussian_mean",
        "predictive_std",
        "predictive_variance",
        "predictive_latent_variance",
        "predictive_decoder_variance",
        "predictive_total_variance",
    )
    metric_sums = {name: [0.0] * n_leads for name in metric_names}
    metric_counts = {name: [0.0] * n_leads for name in metric_names}
    coverage_sums = {
        level: [0.0] * n_leads for level in all_coverage_levels
    }
    coverage_counts = {
        level: [0.0] * n_leads for level in all_coverage_levels
    }
    variogram_sums = [0.0] * n_leads
    variogram_counts = [0.0] * n_leads
    variogram_norm_sums = {
        name: [0.0] * n_leads for name in variogram_band_pairs
    }
    variogram_norm_counts = {
        name: [0.0] * n_leads for name in variogram_band_pairs
    }
    energy_sums = [0.0] * n_leads
    energy_counts = [0.0] * n_leads
    uncertainty_edges = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
    uncertainty_bin_labels = [
        f"[{uncertainty_edges[b]:g},{uncertainty_edges[b + 1]:g})"
        for b in range(len(uncertainty_edges) - 1)
    ] + [f">={uncertainty_edges[-1]:g}"]
    n_unc_bins = len(uncertainty_edges)
    corr_names = ("n", "sx", "sy", "sxx", "syy", "sxy")
    corr_lead = {name: [0.0] * n_leads for name in corr_names}
    corr_overall = {name: 0.0 for name in corr_names}
    bin_err_lead = [[0.0] * n_unc_bins for _ in range(n_leads)]
    bin_count_lead = [[0.0] * n_unc_bins for _ in range(n_leads)]
    bin_err_overall = [0.0] * n_unc_bins
    bin_count_overall = [0.0] * n_unc_bins
    n_windows = 0
    window_ids: list[str] = []
    event_ids: set[str] = set()
    t0 = time.time()
    with torch.no_grad():
        for batch in loader:
            batch = {
                key: value.to(device, non_blocking=True)
                if torch.is_tensor(value)
                else value
                for key, value in batch.items()
            }
            modality_mask = None
            if effective_drop:
                batch_size_now = int(
                    batch[f"{model.encoder.modalities[0]}_input"].shape[0]
                )
                modality_mask = torch.ones(
                    (batch_size_now, len(model.encoder.modalities)),
                    device=device,
                )
                for index, modality in enumerate(model.encoder.modalities):
                    if modality in drop_set:
                        batch[f"{modality}_input"] = torch.zeros_like(
                            batch[f"{modality}_input"]
                        )
                        modality_mask[:, index] = 0.0
            target = batch["vil_target"].permute(0, 2, 1, 3, 4).float()
            target_mask = batch["vil_target_mask"].permute(0, 2, 1, 3, 4).bool()
            window_ids.extend(str(value) for value in batch.get("window_id", []))
            event_ids.update(str(value) for value in batch.get("event_id", []))
            b, t, c, h, w = target.shape
            if t != n_leads:
                raise RuntimeError("target lead count differs from model forecast_frames")
            mean_sum = torch.zeros_like(target)
            mean_sq_sum = torch.zeros_like(target)
            decoder_var_sum = torch.zeros_like(target)
            component_nll_sum = torch.zeros_like(target)
            component_crps_sum = torch.zeros_like(target)
            logsumexp = None
            sample_fields = torch.empty(
                (mc_samples, b, t, c, h, w),
                device=device,
                dtype=torch.float32,
            )
            if regional_enabled:
                component_means = torch.empty(
                    (mc_samples, b, t, c, h, w),
                    device=device,
                    dtype=torch.float32,
                )
                component_logvars = torch.empty_like(component_means)
            for sample in range(mc_samples):
                if not (use_a2 and sample > 0):
                    with torch.amp.autocast(
                        device_type="cuda", dtype=torch.float16, enabled=use_amp
                    ):
                        out = model(
                            **{m: batch[f"{m}_input"] for m in input_modalities},
                            reconstruct=False,
                            modality_mask=modality_mask,
                            **model_sampling_kwargs,
                        )
                    pred_mean = out["pred_mean"].float()
                    pred_logvar = clamp_logvar(
                        out["pred_logvar"].float()
                    )
                if regional_enabled:
                    component_means[sample] = pred_mean
                    component_logvars[sample] = pred_logvar
                mean_sum += pred_mean
                mean_sq_sum += pred_mean.pow(2)
                decoder_var_sum += torch.exp(pred_logvar)
                component_nll = 0.5 * (
                    pred_logvar
                    + (target - pred_mean).pow(2) * torch.exp(-pred_logvar)
                )
                component_nll_sum += component_nll
                log_prob = -component_nll
                logsumexp = (
                    log_prob
                    if logsumexp is None
                    else torch.logaddexp(logsumexp, log_prob)
                )
                component_crps_sum += gaussian_crps(
                    target, pred_mean, pred_logvar
                )
                epsilon = torch.randn_like(pred_mean)
                if use_a2 and shared_noise_rho > 0:
                    # One scalar shared noise per member/lead, broadcast over
                    # space.  Drawing a new one for every member is what makes
                    # the region-mean variance contain rho * (sum sigma)^2.
                    shared_noise = torch.randn(
                        (*pred_mean.shape[:3], 1, 1),
                        device=pred_mean.device,
                        dtype=pred_mean.dtype,
                    )
                    noise = (
                        math.sqrt(1.0 - shared_noise_rho) * epsilon
                        + math.sqrt(shared_noise_rho) * shared_noise
                    )
                elif (
                    local_gaussian
                    and not use_a2
                    and shared_noise_rho > 0
                    and noise_generator is not None
                ):
                    shared_noise = draw_shared_noise(
                        (*pred_mean.shape[:3], 1, 1),
                        device=pred_mean.device,
                        dtype=pred_mean.dtype,
                        generator=noise_generator,
                    )
                    noise = combine_decoder_noise(
                        epsilon, shared_noise, shared_noise_rho
                    )
                else:
                    noise = epsilon
                sample_fields[sample] = pred_mean + torch.exp(
                    0.5 * pred_logvar
                ) * noise
            pred_mean_mix = mean_sum / float(mc_samples)
            latent_variance = (
                mean_sq_sum / float(mc_samples) - pred_mean_mix.pow(2)
            ).clamp_min(0.0)
            decoder_variance = decoder_var_sum / float(mc_samples)
            total_variance = latent_variance + decoder_variance
            mixture_nll = -logsumexp + math.log(float(mc_samples))
            mean_component_nll = component_nll_sum / float(mc_samples)
            crps_ensemble = ensemble_crps(target, sample_fields)
            crps_gaussian_mean = component_crps_sum / float(mc_samples)

            stats = masked_regression_sums(
                pred_mean_mix, target, target_mask, scale=254.0
            )
            for k in range(n_leads):
                squared[k] += float(stats["squared_error"][k].item())
                absolute[k] += float(stats["absolute_error"][k].item())
                counts[k] += float(stats["count"][k].item())
            th_stats = threshold_counts(
                pred_mean_mix, target, target_mask, thresholds=thresholds, scale=254.0
            )
            for ti, entry in enumerate(th_stats):
                for k in range(n_leads):
                    th_hits[ti][k] += float(entry["hits"][k].item())
                    th_misses[ti][k] += float(entry["misses"][k].item())
                    th_false_alarms[ti][k] += float(entry["false_alarms"][k].item())

            _accumulate_frame_metric(
                metric_sums["mixture_nll"],
                metric_counts["mixture_nll"],
                mixture_nll,
                target_mask,
            )
            _accumulate_frame_metric(
                metric_sums["mean_component_nll"],
                metric_counts["mean_component_nll"],
                mean_component_nll,
                target_mask,
            )
            _accumulate_frame_metric(
                metric_sums["crps_ensemble"],
                metric_counts["crps_ensemble"],
                crps_ensemble,
                target_mask,
            )
            _accumulate_frame_metric(
                metric_sums["crps_gaussian_mean"],
                metric_counts["crps_gaussian_mean"],
                crps_gaussian_mean,
                target_mask,
            )
            for level in all_coverage_levels:
                membership = ensemble_coverage_membership(
                    target, sample_fields, level
                )
                _accumulate_frame_metric(
                    coverage_sums[level],
                    coverage_counts[level],
                    membership,
                    target_mask,
                )
            vscores = variogram_score(
                target,
                sample_fields,
                pairs,
                p=args.variogram_p,
                mask=target_mask,
            )
            _accumulate_lead_scores(variogram_sums, variogram_counts, vscores)
            for band_name, band_pairs in variogram_band_pairs.items():
                if band_pairs.numel() == 0:
                    continue
                band_scores = variogram_score(
                    target,
                    sample_fields,
                    band_pairs,
                    p=args.variogram_p,
                    mask=target_mask,
                    normalize=True,
                )
                valid_counts = variogram_pair_counts(target_mask, band_pairs)
                valid_frames = valid_counts > 0
                for k in range(n_leads):
                    active = valid_frames[:, k]
                    if not bool(active.any().item()):
                        continue
                    variogram_norm_sums[band_name][k] += float(
                        band_scores[:, k][active].sum().item()
                    )
                    variogram_norm_counts[band_name][k] += float(
                        active.sum().item()
                    )
            escores = energy_score_per_frame(
                target,
                sample_fields,
                target_mask,
                p=args.energy_score_p,
                max_pixels=args.energy_max_pixels,
            )
            finite_energy = torch.isfinite(escores)
            for k in range(n_leads):
                valid_energy = finite_energy[:, k]
                energy_sums[k] += float(escores[valid_energy, k].sum().item())
                energy_counts[k] += float(valid_energy.sum().item())

            if regional_enabled:
                history_last_valid = torch.zeros_like(target_mask)
                history_any_valid = torch.zeros_like(target_mask)
                vil_input = batch.get("vil_input")
                vil_input_mask = batch.get("vil_input_mask")
                if vil_input is not None and vil_input_mask is not None:
                    history_last = vil_input[:, :, -1]
                    history_last_mask = vil_input_mask[:, :, -1].bool()
                    history_last = (
                        history_last >= args.strong_threshold / 254.0
                    ) & history_last_mask
                    history_last_valid = (
                        history_last.unsqueeze(1).expand_as(target_mask)
                        & target_mask
                    )
                    history_any_mask = vil_input_mask.bool().any(dim=2)
                    history_max = torch.where(
                        vil_input_mask.bool(),
                        vil_input,
                        torch.zeros_like(vil_input),
                    ).amax(dim=2)
                    history_any = (
                        history_max >= args.strong_threshold / 254.0
                    ) & history_any_mask
                    history_any_valid = (
                        history_any.unsqueeze(1).expand_as(target_mask)
                        & target_mask
                    )
                category_masks = {
                    "full": target_mask,
                    "valid_echo": target_mask & (target > 0.0),
                    "strong_echo": target_mask
                    & (target >= args.strong_threshold / 254.0),
                    "strong_echo_history": history_last_valid,
                    "strong_echo_history_any": history_any_valid,
                }
                for category, category_mask in category_masks.items():
                    if not bool(category_mask.any().item()):
                        continue
                    for scale in regional_scales:
                        stats = regional_mixture_metrics(
                            target,
                            component_means,
                            component_logvars,
                            sample_fields,
                            category_mask,
                            scale,
                            coverage_levels=(0.5, 0.9),
                        )
                        key = (scale, category)
                        if key not in regional_sums:
                            regional_sums[key] = {
                                name: [0.0] * n_leads
                                for name in stats
                            }
                        for name, values in stats.items():
                            for k, value in enumerate(values):
                                regional_sums[key][name][k] += float(value)
                if args.analytic_regional:
                    for category in analytic_categories:
                        analytic_mask = category_masks[category]
                        if not bool(analytic_mask.any().item()):
                            continue
                        for scale in regional_scales:
                            if use_a2 and shared_noise_rho > 0:
                                stats = (
                                    regional_analytic_shared_noise_metrics(
                                        target,
                                        pred_mean,
                                        pred_logvar,
                                        analytic_mask,
                                        scale,
                                        shared_noise_rho,
                                        coverage_levels=(0.5, 0.9),
                                        pit_bins=int(
                                            args.analytic_pit_bins
                                        ),
                                        quantile_iterations=int(
                                            args.analytic_quantile_iterations
                                        ),
                                    )
                                )
                            elif (
                                local_gaussian
                                and not use_a2
                                and shared_noise_rho > 0
                            ):
                                stats = regional_analytic_mixture_metrics(
                                    target,
                                    component_means,
                                    component_logvars,
                                    analytic_mask,
                                    scale,
                                    rho=shared_noise_rho,
                                    coverage_levels=(0.5, 0.9),
                                    pit_bins=int(args.analytic_pit_bins),
                                    quantile_iterations=int(
                                        args.analytic_quantile_iterations
                                    ),
                                )
                            else:
                                stats = regional_analytic_mixture_metrics(
                                    target,
                                    component_means,
                                    component_logvars,
                                    analytic_mask,
                                    scale,
                                    coverage_levels=(0.5, 0.9),
                                    pit_bins=int(args.analytic_pit_bins),
                                    quantile_iterations=int(
                                        args.analytic_quantile_iterations
                                    ),
                                )
                            key = (scale, category)
                            if key not in analytic_sums:
                                analytic_sums[key] = {
                                    name: [0.0] * n_leads
                                    for name in stats
                                    if name != "pit_hist"
                                }
                                analytic_pit_sums[key] = [
                                    [0.0] * int(args.analytic_pit_bins)
                                    for _ in range(n_leads)
                                ]
                            for name, values in stats.items():
                                if name == "pit_hist":
                                    for k, hist in enumerate(values):
                                        for b, value in enumerate(hist):
                                            analytic_pit_sums[key][k][b] += float(
                                                value
                                            )
                                else:
                                    for k, value in enumerate(values):
                                        analytic_sums[key][name][k] += float(
                                            value
                                        )

            if shuffle_seeds:
                original_sample_mean = sample_fields.mean(dim=0)
                for shuffle_seed in shuffle_seeds:
                    shuffled = shuffle_ensemble_spatially(
                        sample_fields,
                        shuffle_generators[shuffle_seed],
                    )
                    shuffled_crps = ensemble_crps(target, shuffled)
                    crps_diff = float(
                        torch.abs(shuffled_crps - crps_ensemble)
                        .max()
                        .item()
                    )
                    mean_diff = float(
                        torch.abs(
                            shuffled.mean(dim=0) - original_sample_mean
                        )
                        .max()
                        .item()
                    )
                    accum = shuffle_accum[shuffle_seed]
                    accum["pixel_crps_max_abs_diff"] = max(
                        accum["pixel_crps_max_abs_diff"], crps_diff
                    )
                    accum["pixel_sample_mean_max_abs_diff"] = max(
                        accum["pixel_sample_mean_max_abs_diff"], mean_diff
                    )
                    for scale in regional_scales:
                        stats = regional_mixture_metrics(
                            target,
                            component_means,
                            component_logvars,
                            shuffled,
                            target_mask,
                            scale,
                            coverage_levels=(0.5, 0.9),
                        )
                        key = (scale, "full")
                        if key not in accum["regional"]:
                            accum["regional"][key] = {
                                name: [0.0] * n_leads
                                for name in stats
                            }
                        for name, values in stats.items():
                            for k, value in enumerate(values):
                                accum["regional"][key][name][k] += float(
                                    value
                                )
                    for band_name, band_pairs in variogram_band_pairs.items():
                        if band_pairs.numel() == 0:
                            continue
                        scores = variogram_score(
                            target,
                            shuffled,
                            band_pairs,
                            p=args.variogram_p,
                            mask=target_mask,
                            normalize=True,
                        )
                        valid_counts = variogram_pair_counts(
                            target_mask, band_pairs
                        )
                        valid_frames = valid_counts > 0
                        band_accum = accum["variogram"][band_name]
                        for k in range(n_leads):
                            active = valid_frames[:, k]
                            if not bool(active.any().item()):
                                continue
                            band_accum["sums"][k] += float(
                                scores[:, k][active].sum().item()
                            )
                            band_accum["counts"][k] += float(
                                active.sum().item()
                            )

            uncertainty_std = sample_fields.std(dim=0, unbiased=False)
            _accumulate_frame_metric(
                metric_sums["predictive_std"],
                metric_counts["predictive_std"],
                uncertainty_std,
                target_mask,
            )
            _accumulate_frame_metric(
                metric_sums["predictive_variance"],
                metric_counts["predictive_variance"],
                uncertainty_std.pow(2),
                target_mask,
            )
            for name, values in (
                ("predictive_latent_variance", latent_variance),
                ("predictive_decoder_variance", decoder_variance),
                ("predictive_total_variance", total_variance),
            ):
                _accumulate_frame_metric(
                    metric_sums[name],
                    metric_counts[name],
                    values,
                    target_mask,
                )
            for k in range(n_leads):
                valid = target_mask[:, k]
                x = uncertainty_std[:, k][valid].double()
                y = (
                    target[:, k] - pred_mean_mix[:, k]
                ).abs()[valid].double()
                n = int(x.numel())
                if n == 0:
                    continue
                moments = {
                    "n": float(n),
                    "sx": float(x.sum().item()),
                    "sy": float(y.sum().item()),
                    "sxx": float((x * x).sum().item()),
                    "syy": float((y * y).sum().item()),
                    "sxy": float((x * y).sum().item()),
                }
                for name in corr_names:
                    corr_lead[name][k] += moments[name]
                    corr_overall[name] += moments[name]
                for b in range(n_unc_bins):
                    if b == n_unc_bins - 1:
                        selected = x >= uncertainty_edges[b]
                    else:
                        selected = (x >= uncertainty_edges[b]) & (
                            x < uncertainty_edges[b + 1]
                        )
                    count = int(selected.sum().item())
                    if count == 0:
                        continue
                    error_sum = float(y[selected].sum().item())
                    bin_err_lead[k][b] += error_sum
                    bin_count_lead[k][b] += count
                    bin_err_overall[b] += error_sum
                    bin_count_overall[b] += count
            n_windows += int(pred_mean_mix.shape[0])
            print(
                f"batch windows={n_windows} elapsed={time.time() - t0:.1f}s",
                flush=True,
            )

    deterministic = finalize_regression_metrics(squared, absolute, counts)
    threshold_metrics = finalize_threshold_metrics(
        th_hits, th_misses, th_false_alarms, thresholds
    )
    record = {
        "checkpoint": str(checkpoint_path),
        "split": args.split,
        "n_windows": n_windows,
        "window_ids": window_ids,
        "event_ids": sorted(event_ids),
        "seed": seed,
        "mc_samples": mc_samples,
        "batch_size": batch_size,
        "amp": use_amp,
        "model_type": (
            "a2_gaussian"
            if use_a2
            else "hierarchical_gaussian"
            if use_global
            else "local_gaussian"
        ),
        "sampling": {
            "sample_global": bool(args.sample_global)
            if use_global
            else None,
            "sample_local": (
                False if use_a2 else bool(args.sample_local)
            ),
            "global_mean_history": (
                bool(args.global_mean_history) if use_global else None
            ),
            "global_mean_future": (
                bool(args.global_mean_future) if use_global else None
            ),
        },
        "shared_noise": {
            "rho": shared_noise_rho,
            "applied": bool(
                (use_a2 or local_gaussian) and shared_noise_rho > 0
            ),
        },
        "dropped_modalities": effective_drop,
        "missing_modality_fill": "zeros_normalized",
        "deterministic_metrics": deterministic,
        "threshold_metrics": threshold_metrics,
        "probabilistic_metrics": {
            "nll": {
                "mixture": _finalize_frame_metric(
                    metric_sums["mixture_nll"], metric_counts["mixture_nll"]
                ),
                "mean_component": _finalize_frame_metric(
                    metric_sums["mean_component_nll"],
                    metric_counts["mean_component_nll"],
                ),
            },
            "crps": {
                "ensemble": _finalize_frame_metric(
                    metric_sums["crps_ensemble"],
                    metric_counts["crps_ensemble"],
                ),
                "gaussian_mean": _finalize_frame_metric(
                    metric_sums["crps_gaussian_mean"],
                    metric_counts["crps_gaussian_mean"],
                ),
            },
            "predictive_std": _finalize_frame_metric(
                metric_sums["predictive_std"],
                metric_counts["predictive_std"],
            ),
            "predictive_variance": _finalize_frame_metric(
                metric_sums["predictive_variance"],
                metric_counts["predictive_variance"],
            ),
            "predictive_variance_decomposition": {
                "definition": "Var_s(component_mean) + mean_s(component_variance)",
                "latent": _finalize_frame_metric(
                    metric_sums["predictive_latent_variance"],
                    metric_counts["predictive_latent_variance"],
                ),
                "decoder": _finalize_frame_metric(
                    metric_sums["predictive_decoder_variance"],
                    metric_counts["predictive_decoder_variance"],
                ),
                "total": _finalize_frame_metric(
                    metric_sums["predictive_total_variance"],
                    metric_counts["predictive_total_variance"],
                ),
            },
            "coverage": {
                f"{level:g}": _finalize_frame_metric(
                    coverage_sums[level], coverage_counts[level]
                )
                for level in all_coverage_levels
            },
            "variogram": {
                "p": args.variogram_p,
                "n_pairs": int(pairs.shape[0]),
                "score": {
                    "per_lead": [
                        None if variogram_counts[k] <= 0
                        else variogram_sums[k] / variogram_counts[k]
                        for k in range(n_leads)
                    ],
                    "overall": (
                        sum(variogram_sums) / sum(variogram_counts)
                        if sum(variogram_counts) > 0
                        else None
                    ),
                    "n_windows": [int(c) for c in variogram_counts],
                },
            },
            "variogram_normalized": {
                "p": args.variogram_p,
                "normalization": "valid-pixel-pair weighted",
                "grid_positions": int(args.variogram_grid),
                "exclude_frames_without_valid_pairs": True,
                "legacy_metric_retained": "variogram",
                "bands": {
                    name: {
                        "distance": (
                            variogram_band_distances[name]
                            if name in variogram_band_distances
                            else None
                        ),
                        "n_pairs": int(band_pairs.shape[0]),
                        "score": {
                            "per_lead": [
                                None
                                if variogram_norm_counts[name][k] <= 0
                                else variogram_norm_sums[name][k]
                                / variogram_norm_counts[name][k]
                                for k in range(n_leads)
                            ],
                            "overall": (
                                sum(variogram_norm_sums[name])
                                / sum(variogram_norm_counts[name])
                                if sum(variogram_norm_counts[name]) > 0
                                else None
                            ),
                            "valid_frames": [
                                int(c)
                                for c in variogram_norm_counts[name]
                            ],
                        },
                    }
                    for name, band_pairs in variogram_band_pairs.items()
                },
            },
            "energy_score": {
                "p": args.energy_score_p,
                "max_pixels": args.energy_max_pixels,
                "per_lead": [
                    None if energy_counts[k] <= 0
                    else energy_sums[k] / energy_counts[k]
                    for k in range(n_leads)
                ],
                "overall": (
                    sum(energy_sums) / sum(energy_counts)
                    if sum(energy_counts) > 0
                    else None
                ),
                "n_windows": [int(c) for c in energy_counts],
            },
            "uncertainty_error": {
                "uncertainty_definition": "std of MC sample VIL fields",
                "units": "normalized_vil",
                "bin_edges": uncertainty_edges,
                "bin_labels": uncertainty_bin_labels,
                "pearson_per_lead": [
                    pearson_from_sums(
                        corr_lead["n"][k],
                        corr_lead["sx"][k],
                        corr_lead["sy"][k],
                        corr_lead["sxx"][k],
                        corr_lead["syy"][k],
                        corr_lead["sxy"][k],
                    )
                    for k in range(n_leads)
                ],
                "pearson_overall": pearson_from_sums(
                    corr_overall["n"],
                    corr_overall["sx"],
                    corr_overall["sy"],
                    corr_overall["sxx"],
                    corr_overall["syy"],
                    corr_overall["sxy"],
                ),
                "bin_mean_abs_error_per_lead": [
                    [
                        None
                        if bin_count_lead[k][b] <= 0
                        else bin_err_lead[k][b] / bin_count_lead[k][b]
                        for b in range(n_unc_bins)
                    ]
                    for k in range(n_leads)
                ],
                "bin_counts_per_lead": [
                    [int(c) for c in bin_count_lead[k]]
                    for k in range(n_leads)
                ],
                "bin_mean_abs_error_overall": [
                    None
                    if bin_count_overall[b] <= 0
                    else bin_err_overall[b] / bin_count_overall[b]
                    for b in range(n_unc_bins)
                ],
                "bin_counts_overall": [int(c) for c in bin_count_overall],
            },
        },
        "elapsed_sec": time.time() - t0,
    }
    if regional_enabled:
        regional_record = _finalize_regional_metrics(
            regional_sums,
            regional_scales,
            regional_categories,
            n_leads,
            coverage_levels=(0.5, 0.9),
        )
        regional_record["strong_threshold_raw_vil"] = float(
            args.strong_threshold
        )
        record["probabilistic_metrics"]["regional"] = regional_record
    if args.analytic_regional:
        record["probabilistic_metrics"]["regional_analytic"] = (
            _finalize_analytic_regional_metrics(
                analytic_sums,
                analytic_pit_sums,
                regional_scales,
                analytic_categories,
                n_leads,
                coverage_levels=(0.5, 0.9),
                pit_bins=int(args.analytic_pit_bins),
                quantile_iterations=int(
                    args.analytic_quantile_iterations
                ),
            )
        )
    if shuffle_seeds:
        shuffle_record: dict[str, Any] = {
            "description": (
                "Evaluation-only per-pixel independent permutation of ensemble "
                "members.  Pixel marginals are preserved; cross-pixel ensemble "
                "correlations are destroyed.  This breaks all output spatial "
                "dependence and is not a Global-Mist-only intervention."
            ),
            "permutation_seeds": shuffle_seeds,
            "pixel_empirical_crps_max_abs_diff": {
                str(value): shuffle_accum[value][
                    "pixel_crps_max_abs_diff"
                ]
                for value in shuffle_seeds
            },
            "pixel_sample_mean_max_abs_diff": {
                str(value): shuffle_accum[value][
                    "pixel_sample_mean_max_abs_diff"
                ]
                for value in shuffle_seeds
            },
            "results": {},
        }
        for value in shuffle_seeds:
            accum = shuffle_accum[value]
            regional = _finalize_regional_metrics(
                accum["regional"],
                regional_scales,
                ("full",),
                n_leads,
                coverage_levels=(0.5, 0.9),
            )
            variogram: dict[str, Any] = {}
            for band_name, band_accum in accum["variogram"].items():
                sums = band_accum["sums"]
                counts = band_accum["counts"]
                variogram[band_name] = {
                    "distance": (
                        variogram_band_distances[band_name]
                        if band_name in variogram_band_distances
                        else None
                    ),
                    "n_pairs": int(
                        variogram_band_pairs[band_name].shape[0]
                    ),
                    "score": {
                        "per_lead": [
                            None
                            if counts[k] <= 0
                            else sums[k] / counts[k]
                            for k in range(n_leads)
                        ],
                        "overall": (
                            sum(sums) / sum(counts)
                            if sum(counts) > 0
                            else None
                        ),
                        "valid_frames": [int(c) for c in counts],
                    },
                }
            shuffle_record["results"][str(value)] = {
                "regional": regional,
                "variogram_normalized": {
                    "p": args.variogram_p,
                    "bands": variogram,
                },
            }
        record["probabilistic_metrics"]["shuffle_control"] = shuffle_record
    if args.reliability:
        coverage_record = record["probabilistic_metrics"]["coverage"]
        record["probabilistic_metrics"]["reliability"] = {
            "nominal": reliability_levels,
            "coverage_overall": [
                coverage_record[f"{level:g}"]["overall"]
                for level in reliability_levels
            ],
            "coverage_per_lead": [
                coverage_record[f"{level:g}"]["per_lead"]
                for level in reliability_levels
            ],
        }
    out_path = Path(
        args.out or checkpoint_path.parent / f"eval_prob_{args.split}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    print(json.dumps(record, indent=2))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
