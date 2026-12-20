#!/usr/bin/env python
"""Evaluation-only signed spatial projection diagnostics."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sevir_hwlm.data.datamodule import collate_batch, create_dataset  # noqa: E402
from sevir_hwlm.evaluation.spatial_correlation import (  # noqa: E402
    FiniteGaussianField,
)
from sevir_hwlm.evaluation.multiscale_noise import (  # noqa: E402
    SpatialNoiseConfig,
    combine_projection_variance,
)
from sevir_hwlm.evaluation.spatial_projection import (  # noqa: E402
    projection_variance_terms,
)
from sevir_hwlm.metrics.probabilistic import (  # noqa: E402
    regional_analytic_from_moments,
    regional_mean,
)
from sevir_hwlm.metrics.projections import (  # noqa: E402
    PROJECTIONS,
    projection_moments,
)
from sevir_hwlm.models.gaussian import clamp_logvar  # noqa: E402
from sevir_hwlm.models.world_model import build_world_model  # noqa: E402
from sevir_hwlm.trainers.checkpoint import load_torch_state  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--manifest-csv", default=None)
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--mc-samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument(
        "--scales", nargs="+", type=int, default=[8, 16, 32, 64, 128]
    )
    parser.add_argument(
        "--projections",
        nargs="+",
        choices=PROJECTIONS,
        default=list(PROJECTIONS),
    )
    parser.add_argument("--shared-noise-rho", type=float, default=0.0)
    parser.add_argument(
        "--correlation-length",
        type=float,
        default=None,
        help="finite Gaussian correlation length in output pixels",
    )
    parser.add_argument(
        "--coverage-levels",
        nargs="+",
        type=float,
        default=[0.5, 0.9],
    )
    parser.add_argument(
        "--noise-config-json",
        default=None,
        help="P2.2 multi-scale SpatialNoiseConfig JSON file",
    )
    parser.add_argument(
        "--global-rho-per-scale-json",
        default=None,
        help=(
            "variance-matched global diagnostic: JSON mapping scale->rho; "
            "not a unified generative model"
        ),
    )
    parser.add_argument("--center-fraction", type=float, default=0.5)
    parser.add_argument("--no-sample-global", action="store_true")
    parser.add_argument("--no-sample-local", action="store_true")
    parser.add_argument("--global-mean-history", action="store_true")
    parser.add_argument("--global-mean-future", action="store_true")
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--event-out",
        default=None,
        help="optional per-event JSONL for paired/event bootstrap",
    )
    args = parser.parse_args()

    checkpoint = load_torch_state(args.checkpoint)
    cfg = checkpoint["config"]
    model_cfg = cfg["model"]
    local_gaussian = bool(model_cfg.get("use_local_gaussian", False))
    use_a2 = bool(model_cfg.get("use_a2_gaussian", False))
    if not local_gaussian and not use_a2:
        raise SystemExit(
            "signed projections require local/hierarchical/A2 Gaussian model"
        )
    use_global = bool(model_cfg.get("use_global_gaussian", False))
    rho = float(args.shared_noise_rho)
    if not 0.0 <= rho <= 1.0:
        raise SystemExit("--shared-noise-rho must be in [0, 1]")
    if rho > 0 and not (use_a2 or local_gaussian):
        raise SystemExit(
            "--shared-noise-rho requires a local/hierarchical or A2 model"
        )
    correlation_length = (
        float(args.correlation_length)
        if args.correlation_length is not None
        else None
    )
    if correlation_length is not None:
        if correlation_length <= 0:
            raise SystemExit("--correlation-length must be positive")
        if use_a2 or not local_gaussian:
            raise SystemExit(
                "--correlation-length requires a local/hierarchical model"
            )
        if rho <= 0:
            raise SystemExit(
                "--correlation-length requires --shared-noise-rho > 0"
            )
    if not 0.0 < args.center_fraction <= 1.0:
        raise SystemExit("--center-fraction must be in (0,1]")
    noise_config = (
        SpatialNoiseConfig.from_json_file(args.noise_config_json)
        if args.noise_config_json is not None
        else None
    )
    rho_map = (
        {
            int(scale): float(value)
            for scale, value in json.loads(
                Path(args.global_rho_per_scale_json).read_text(
                    encoding="utf-8"
                )
            ).items()
        }
        if args.global_rho_per_scale_json is not None
        else None
    )
    if noise_config is not None and rho_map is not None:
        raise SystemExit(
            "use either --noise-config-json or "
            "--global-rho-per-scale-json"
        )
    if noise_config is not None:
        if use_a2 or not local_gaussian:
            raise SystemExit(
                "--noise-config-json requires a local/hierarchical model"
            )
        if rho > 0 or correlation_length is not None:
            raise SystemExit(
                "use either --noise-config-json or legacy "
                "--shared-noise-rho/--correlation-length"
            )
    if rho_map is not None:
        if use_a2 or not local_gaussian:
            raise SystemExit(
                "--global-rho-per-scale-json requires a local model"
            )
        if rho > 0 or correlation_length is not None:
            raise SystemExit(
                "rho map cannot be combined with legacy rho/length"
            )
        if any(not 0.0 <= value <= 1.0 for value in rho_map.values()):
            raise SystemExit("rho map values must be in [0, 1]")

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    use_amp = bool(args.amp) and device.type == "cuda"
    torch.manual_seed(int(args.seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(args.seed))
    finite_field = (
        FiniteGaussianField(
            int(cfg["data"].get("vil_height", 384)),
            int(cfg["data"].get("vil_width", 384)),
            correlation_length,
            device=device,
            dtype=torch.float32,
        )
        if correlation_length is not None
        else None
    )
    multiscale_fields = (
        noise_config.move_fields(
            height=int(cfg["data"].get("vil_height", 384)),
            width=int(cfg["data"].get("vil_width", 384)),
            device=device,
            dtype=torch.float32,
        )
        if noise_config is not None
        else {}
    )
    coverage_levels = tuple(float(level) for level in args.coverage_levels)
    dataset = create_dataset(
        cfg,
        args.split,
        max_windows=args.max_windows,
        manifest_path=args.manifest_csv,
        seed=int(args.seed),
    )
    if len(dataset) == 0:
        raise SystemExit(f"split {args.split!r} is empty")
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=int(cfg.get("training", {}).get("num_workers", 4)),
        pin_memory=device.type == "cuda",
        collate_fn=collate_batch,
    )
    model = build_world_model(cfg).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    input_modalities = tuple(
        cfg["data"].get("input_modalities", ("vil", "ir069", "ir107"))
    )
    if use_a2:
        model_kwargs: dict[str, Any] = {}
        sample_count = 1
    else:
        sample_count = int(args.mc_samples)
        if sample_count <= 0:
            raise SystemExit("--mc-samples must be positive")
        if use_global:
            model_kwargs = {
                "sample_global": not args.no_sample_global,
                "sample_local": not args.no_sample_local,
                "global_mean_history": bool(args.global_mean_history),
                "global_mean_future": bool(args.global_mean_future),
            }
        else:
            model_kwargs = {
                "sample_local": not args.no_sample_local,
            }
    scales = list(dict.fromkeys(int(scale) for scale in args.scales))
    projections = list(dict.fromkeys(args.projections))
    n_leads = int(cfg["model"].get("forecast_frames", 12))
    sums: dict[tuple[int, str], dict[str, list[float]]] = {}
    pit_sums: dict[tuple[int, str], list[list[float]]] = {}
    n_windows = 0
    window_ids: list[str] = []
    event_ids: set[str] = set()
    event_stats: dict[str, dict[str, Any]] = {}
    with torch.no_grad():
        for batch in loader:
            batch = {
                key: value.to(device) if torch.is_tensor(value) else value
                for key, value in batch.items()
            }
            target = batch["vil_target"].permute(0, 2, 1, 3, 4).float()
            target_mask = batch["vil_target_mask"].permute(
                0, 2, 1, 3, 4
            ).bool()
            component_means = []
            component_logvars = []
            for sample in range(sample_count):
                if not (use_a2 and sample > 0):
                    with torch.amp.autocast(
                        device_type="cuda",
                        dtype=torch.float16,
                        enabled=use_amp,
                    ):
                        out = model(
                            **{
                                m: batch[f"{m}_input"]
                                for m in input_modalities
                            },
                            reconstruct=False,
                            **model_kwargs,
                        )
                    pred_mean = out["pred_mean"].float()
                    pred_logvar = clamp_logvar(
                        out["pred_logvar"].float()
                    )
                if use_a2 and sample > 0:
                    continue
                component_means.append(pred_mean)
                component_logvars.append(pred_logvar)
            component_means_tensor = torch.stack(
                component_means, dim=0
            )
            component_logvars_tensor = torch.stack(
                component_logvars, dim=0
            )
            window_metrics: dict[str, float] = {}
            for scale in scales:
                for projection in projections:
                    if noise_config is not None or rho_map is not None:
                        if noise_config is not None:
                            scale_config = noise_config
                            scale_fields = [
                                multiscale_fields[length]
                                for length, _ in noise_config.finite
                            ]
                        else:
                            if scale not in rho_map:
                                raise SystemExit(
                                    "rho map is missing scale "
                                    f"{scale}"
                                )
                            scale_rho = rho_map[scale]
                            scale_config = SpatialNoiseConfig(
                                independent=1.0 - scale_rho,
                                global_shared=scale_rho,
                            )
                            scale_fields = []
                        if projection == "mean":
                            target_proj, _ = regional_mean(
                                target, target_mask, scale
                            )
                            mask_expanded = target_mask.unsqueeze(
                                0
                            ).expand_as(component_means_tensor)
                            comp_proj = regional_mean(
                                component_means_tensor,
                                mask_expanded,
                                scale,
                            )[0]
                            terms = projection_variance_terms(
                                target_mask,
                                component_logvars_tensor,
                                scale,
                                "mean",
                                center_fraction=float(
                                    args.center_fraction
                                ),
                                finite_fields=scale_fields,
                            )
                        else:
                            target_proj, comp_proj, _, _ = (
                                projection_moments(
                                    target,
                                    target_mask,
                                    component_means_tensor,
                                    component_logvars_tensor,
                                    scale,
                                    projection,
                                    rho=0.0,
                                    center_fraction=float(
                                        args.center_fraction
                                    ),
                                )
                            )
                            terms = projection_variance_terms(
                                target_mask,
                                component_logvars_tensor,
                                scale,
                                projection,
                                center_fraction=float(
                                    args.center_fraction
                                ),
                                finite_fields=scale_fields,
                            )
                        comp_var = combine_projection_variance(
                            terms, scale_config
                        )
                        valid = terms["valid"].float()
                    elif (
                        finite_field is not None
                        and local_gaussian
                        and rho > 0
                    ):
                        target_proj, comp_proj, _, _ = (
                            projection_moments(
                                target,
                                target_mask,
                                component_means_tensor,
                                component_logvars_tensor,
                                scale,
                                projection,
                                rho=0.0,
                                center_fraction=float(args.center_fraction),
                            )
                        )
                        terms = projection_variance_terms(
                            target_mask,
                            component_logvars_tensor,
                            scale,
                            projection,
                            center_fraction=float(args.center_fraction),
                            finite_fields=[finite_field],
                        )
                        comp_var = (
                            (1.0 - rho) * terms["v0"]
                            + rho * terms["v1_finite"][0]
                        )
                        valid = terms["valid"].float()
                    else:
                        target_proj, comp_proj, comp_var, valid = (
                            projection_moments(
                                target,
                                target_mask,
                                component_means_tensor,
                                component_logvars_tensor,
                                scale,
                                projection,
                                rho=(
                                    rho
                                    if (use_a2 or local_gaussian) and rho > 0
                                    else None
                                ),
                                center_fraction=float(args.center_fraction),
                            )
                        )
                    stats = regional_analytic_from_moments(
                        target_proj,
                        comp_proj,
                        comp_var,
                        valid,
                        coverage_levels=coverage_levels,
                        pit_bins=10,
                        quantile_iterations=60,
                    )
                    n_stats_regions = sum(stats["n_regions"])
                    if n_stats_regions > 0:
                        prefix = f"{projection}_r{scale}"
                        window_metrics[f"{prefix}_analytic_nll"] = (
                            sum(stats["analytic_nll"])
                            / n_stats_regions
                        )
                        window_metrics[f"{prefix}_analytic_crps"] = (
                            sum(stats["analytic_crps"])
                            / n_stats_regions
                        )
                        for level in coverage_levels:
                            window_metrics[
                                f"{prefix}_analytic_coverage_{level:g}"
                            ] = (
                                sum(
                                    stats[
                                        f"analytic_coverage_{level:g}"
                                    ]
                                )
                                / n_stats_regions
                            )
                            window_metrics[
                                f"{prefix}_analytic_interval_width_{level:g}"
                            ] = (
                                sum(
                                    stats[
                                        f"analytic_interval_width_{level:g}"
                                    ]
                                )
                                / n_stats_regions
                            )
                        window_metrics[
                            f"{prefix}_analytic_predictive_variance"
                        ] = (
                            sum(stats["analytic_predictive_variance"])
                            / n_stats_regions
                        )
                        mse = (
                            sum(stats["analytic_squared_error"])
                            / n_stats_regions
                        )
                        window_metrics[f"{prefix}_analytic_mse"] = mse
                        window_metrics[f"{prefix}_analytic_mae"] = (
                            sum(stats["analytic_absolute_error"])
                            / n_stats_regions
                        )
                        pv = window_metrics[
                            f"{prefix}_analytic_predictive_variance"
                        ]
                        window_metrics[f"{prefix}_spread_skill_ratio"] = (
                            math.sqrt(pv / mse) if mse > 0 else None
                        )
                    key = (scale, projection)
                    if key not in sums:
                        sums[key] = {
                            name: [0.0] * n_leads
                            for name in stats
                            if name != "pit_hist"
                        }
                        pit_sums[key] = [
                            [0.0] * 10 for _ in range(n_leads)
                        ]
                    for name, values in stats.items():
                        if name == "pit_hist":
                            for k, hist in enumerate(values):
                                for b, value in enumerate(hist):
                                    pit_sums[key][k][b] += float(value)
                        else:
                            for k, value in enumerate(values):
                                sums[key][name][k] += float(value)
            n_windows += int(target.shape[0])
            window_ids.extend(
                str(value) for value in batch.get("window_id", [])
            )
            event_ids.update(
                str(value) for value in batch.get("event_id", [])
            )
            event_id = str(batch["event_id"][0])
            window_id = str(batch["window_id"][0])
            accum = event_stats.setdefault(
                event_id,
                {
                    "n_windows": 0,
                    "window_ids": [],
                    "sums": {},
                },
            )
            accum["n_windows"] += 1
            accum["window_ids"].append(window_id)
            for key, value in window_metrics.items():
                if value is not None:
                    accum["sums"][key] = (
                        accum["sums"].get(key, 0.0) + float(value)
                    )

    results: dict[str, dict] = {}
    for scale in scales:
        by_projection: dict[str, dict[str, Any]] = {}
        for projection in projections:
            key = (scale, projection)
            sum_lists = sums[key]
            n_regions = sum_lists["n_regions"]
            total_regions = sum(n_regions)
            overall: dict[str, Any] = {
                "n_regions": int(total_regions),
            }
            for name, values in sum_lists.items():
                if name == "n_regions":
                    continue
                overall[name] = (
                    sum(values) / total_regions
                    if total_regions > 0
                    else None
                )
            pit_overall = [
                sum(pit_sums[key][k][b] for k in range(n_leads))
                for b in range(10)
            ]
            overall["pit_hist"] = [int(value) for value in pit_overall]
            overall["pit_hist_normalized"] = [
                value / total_regions if total_regions > 0 else None
                for value in pit_overall
            ]
            mse = overall.get("analytic_squared_error")
            mae = overall.get("analytic_absolute_error")
            pred_var = overall.get("analytic_predictive_variance")
            overall["mse"] = mse
            overall["mae"] = mae
            overall["spread_skill_ratio"] = (
                math.sqrt(pred_var / mse)
                if pred_var is not None and mse not in (None, 0)
                else None
            )
            by_projection[projection] = overall
        results[str(scale)] = by_projection

    record = {
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "n_windows": n_windows,
        "window_ids": window_ids,
        "event_ids": sorted(event_ids),
        "seed": int(args.seed),
        "mc_samples": sample_count,
        "model_type": (
            "a2_gaussian"
            if use_a2
            else "hierarchical_gaussian"
            if use_global
            else "local_gaussian"
        ),
        "shared_noise_rho": rho,
        "correlation_length": correlation_length,
        "noise_config": (
            noise_config.to_dict() if noise_config is not None else None
        ),
        "global_rho_per_scale": (
            {str(key): value for key, value in rho_map.items()}
            if rho_map is not None
            else None
        ),
        "sampling": model_kwargs,
        "scales": scales,
        "projections": {
            "mean": "all valid pixels, weights sum +1",
            "left_minus_right": "left/right halves, +1/-1 normalized",
            "top_minus_bottom": "top/bottom halves, +1/-1 normalized",
            "center_minus_surround": (
                f"central {args.center_fraction:g} fraction of each tile, "
                "+1/-1 normalized"
            ),
        },
        "results": results,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    if args.event_out:
        event_path = Path(args.event_out)
        event_path.parent.mkdir(parents=True, exist_ok=True)
        with open(event_path, "w", encoding="utf-8") as f:
            for event_id, accum in sorted(event_stats.items()):
                row = {
                    "event_id": event_id,
                    "n_windows": accum["n_windows"],
                    "window_ids": accum["window_ids"],
                    "model_type": record["model_type"],
                    "shared_noise_rho": rho,
                    "correlation_length": correlation_length,
                    "noise_config": record["noise_config"],
                    "global_rho_per_scale": record[
                        "global_rho_per_scale"
                    ],
                }
                for key, value in accum["sums"].items():
                    row[key] = value / float(accum["n_windows"])
                f.write(json.dumps(row) + "\n")
        print(f"wrote {event_path} ({len(event_stats)} events)")
    print(f"wrote {out_path} ({n_windows} windows)")


if __name__ == "__main__":
    main()
