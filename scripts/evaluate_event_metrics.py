#!/usr/bin/env python
"""Compute per-window/per-event regional probabilistic metrics for bootstrap."""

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
from sevir_hwlm.evaluation.shared_noise import (  # noqa: E402
    combine_decoder_noise,
    draw_shared_noise,
    make_noise_generator,
)
from sevir_hwlm.evaluation.multiscale_noise import (  # noqa: E402
    SpatialNoiseConfig,
    combine_projection_variance,
    sample_multiscale_noise,
)
from sevir_hwlm.evaluation.spatial_correlation import (  # noqa: E402
    FiniteGaussianField,
)
from sevir_hwlm.evaluation.spatial_projection import (  # noqa: E402
    projection_variance_terms,
)
from sevir_hwlm.losses.masked import per_frame_masked_mean  # noqa: E402
from sevir_hwlm.metrics.probabilistic import (  # noqa: E402
    ensemble_crps,
    mixture_gaussian_nll,
    regional_analytic_from_moments,
    regional_analytic_mixture_metrics,
    regional_analytic_shared_noise_metrics,
    regional_mixture_metrics,
    regional_mean,
)
from sevir_hwlm.models.gaussian import clamp_logvar  # noqa: E402
from sevir_hwlm.models.world_model import build_world_model  # noqa: E402
from sevir_hwlm.trainers.checkpoint import load_torch_state  # noqa: E402


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> float:
    per_frame, valid = per_frame_masked_mean(values, mask)
    denominator = valid.sum()
    if denominator <= 0:
        return float("nan")
    return float((per_frame * valid).sum().item() / denominator.item())


def _overall_from_sums(
    sums: dict[str, list[float]], n_regions: list[float]
) -> dict[str, float]:
    total = sum(n_regions)
    if total <= 0:
        return {}
    out = {}
    for key, values in sums.items():
        if key in {"n_regions", "pit_hist"}:
            continue
        out[key] = sum(values) / total
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument(
        "--max-windows",
        type=int,
        default=None,
        help=(
            "legacy subsample size when no manifest CSV is supplied; "
            "with --manifest-csv all listed windows are read by default"
        ),
    )
    parser.add_argument(
        "--manifest-csv",
        default=None,
        help="optional window manifest CSV (e.g. calibration/independent subset)",
    )
    parser.add_argument("--mc-samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--out", required=True)
    parser.add_argument("--regional-scales", nargs="+", type=int, default=[8, 32, 64])
    parser.add_argument("--no-sample-global", action="store_true")
    parser.add_argument("--no-sample-local", action="store_true")
    parser.add_argument("--global-mean-history", action="store_true")
    parser.add_argument("--global-mean-future", action="store_true")
    parser.add_argument(
        "--shared-noise-rho",
        type=float,
        default=0.0,
        help="inference-only shared spatial-noise strength rho in [0,1]",
    )
    parser.add_argument(
        "--correlation-length",
        type=float,
        default=None,
        help="finite Gaussian correlation length in output pixels",
    )
    parser.add_argument(
        "--noise-config-json",
        default=None,
        help="P2.2 multi-scale SpatialNoiseConfig JSON file",
    )
    parser.add_argument(
        "--coverage-levels",
        nargs="+",
        type=float,
        default=[0.5, 0.9],
    )
    args = parser.parse_args()

    checkpoint = load_torch_state(args.checkpoint)
    cfg = checkpoint["config"]
    model_cfg = cfg["model"]
    local_gaussian = bool(model_cfg.get("use_local_gaussian", False))
    use_a2 = bool(model_cfg.get("use_a2_gaussian", False))
    if not local_gaussian and not use_a2:
        raise SystemExit(
            "event metrics require local/hierarchical/A2 Gaussian model"
        )
    use_global = bool(model_cfg.get("use_global_gaussian", False))
    shared_noise_rho = float(args.shared_noise_rho)
    if not 0.0 <= shared_noise_rho <= 1.0:
        raise SystemExit("--shared-noise-rho must be in [0, 1]")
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
        if shared_noise_rho <= 0:
            raise SystemExit(
                "--correlation-length requires --shared-noise-rho > 0"
            )
    if shared_noise_rho > 0 and not (use_a2 or local_gaussian):
        raise SystemExit(
            "--shared-noise-rho requires a local/hierarchical or A2 model"
        )
    noise_config = (
        SpatialNoiseConfig.from_json_file(args.noise_config_json)
        if args.noise_config_json is not None
        else None
    )
    if noise_config is not None:
        if use_a2 or not local_gaussian:
            raise SystemExit(
                "--noise-config-json requires a local/hierarchical model"
            )
        if shared_noise_rho > 0 or correlation_length is not None:
            raise SystemExit(
                "use either --noise-config-json or legacy "
                "--shared-noise-rho/--correlation-length"
            )
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    use_amp = bool(args.amp) and device.type == "cuda"
    seed = int(args.seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    noise_generator = (
        make_noise_generator(device, seed + 0x5EED)
        if local_gaussian
        and not use_a2
        and (noise_config is not None or shared_noise_rho > 0)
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
    coverage_levels = tuple(float(level) for level in args.coverage_levels)

    max_windows = args.max_windows
    if max_windows is None and not args.manifest_csv:
        max_windows = 128
    dataset = create_dataset(
        cfg,
        args.split,
        max_windows=max_windows,
        manifest_path=args.manifest_csv,
        seed=seed,
    )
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
        model_kwargs = {}
    elif use_global:
        model_kwargs = {
            "sample_global": not args.no_sample_global,
            "sample_local": not args.no_sample_local,
            "global_mean_history": bool(args.global_mean_history),
            "global_mean_future": bool(args.global_mean_future),
        }
    else:
        model_kwargs = {"sample_local": not args.no_sample_local}
    scales = list(dict.fromkeys(int(s) for s in args.regional_scales))

    event_stats: dict[str, dict[str, Any]] = {}
    with torch.no_grad():
        for batch in loader:
            batch = {
                key: value.to(device) if torch.is_tensor(value) else value
                for key, value in batch.items()
            }
            target = batch["vil_target"].permute(0, 2, 1, 3, 4).float()
            target_mask = batch["vil_target_mask"].permute(0, 2, 1, 3, 4).bool()
            b, t, c, h, w = target.shape
            component_means = torch.empty(
                (args.mc_samples, b, t, c, h, w),
                device=device,
                dtype=torch.float32,
            )
            component_logvars = torch.empty_like(component_means)
            sample_fields = torch.empty_like(component_means)
            for sample in range(args.mc_samples):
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
                component_means[sample] = pred_mean
                component_logvars[sample] = pred_logvar
                if noise_config is not None:
                    noise = sample_multiscale_noise(
                        pred_mean,
                        noise_config,
                        multiscale_fields,
                        noise_generator,
                    )
                else:
                    epsilon = torch.randn_like(pred_mean)
                    if use_a2 and shared_noise_rho > 0:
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
                        and finite_field is not None
                        and noise_generator is not None
                    ):
                        white = torch.randn(
                            pred_mean.shape,
                            device=pred_mean.device,
                            dtype=pred_mean.dtype,
                            generator=noise_generator,
                        )
                        spatial_noise = finite_field.sample(
                            white.reshape(
                                -1,
                                pred_mean.shape[-2],
                                pred_mean.shape[-1],
                            )
                        ).reshape_as(pred_mean)
                        noise = combine_decoder_noise(
                            epsilon, spatial_noise, shared_noise_rho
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
            mixture_mean = component_means.mean(dim=0)
            valid_count = target_mask.sum().clamp_min(1)
            metrics: dict[str, float] = {}
            metrics["mse"] = float(
                (
                    (mixture_mean - target).pow(2) * target_mask
                ).sum().item()
                / valid_count.item()
            )
            metrics["mae"] = float(
                (
                    (mixture_mean - target).abs() * target_mask
                ).sum().item()
                / valid_count.item()
            )
            metrics["mixture_nll"] = _masked_mean(
                mixture_gaussian_nll(
                    target, component_means, component_logvars
                ),
                target_mask,
            )
            metrics["crps_ensemble"] = _masked_mean(
                ensemble_crps(target, sample_fields), target_mask
            )
            for scale in scales:
                empirical = regional_mixture_metrics(
                    target,
                    component_means,
                    component_logvars,
                    sample_fields,
                    target_mask,
                    scale,
                    coverage_levels=coverage_levels,
                )
                empirical_overall = _overall_from_sums(
                    empirical, empirical["n_regions"]
                )
                for key, value in empirical_overall.items():
                    metrics[f"{key}_r{scale}"] = value
                total_regions = sum(empirical["n_regions"])
                if total_regions > 0:
                    mse_r = sum(empirical["mse"]) / total_regions
                    total_var_r = (
                        sum(empirical["total_variance"]) / total_regions
                    )
                    bias_r = (
                        sum(empirical["error_sum"]) / total_regions
                    )
                    metrics[f"rmse_r{scale}"] = math.sqrt(max(mse_r, 0.0))
                    metrics[f"spread_skill_ratio_r{scale}"] = (
                        math.sqrt(total_var_r / mse_r)
                        if mse_r > 0
                        else float("nan")
                    )
                    metrics[f"mean_bias_r{scale}"] = bias_r
                    metrics[f"residual_variance_r{scale}"] = max(
                        mse_r - bias_r * bias_r, 0.0
                    )
                    latent_total = sum(empirical["latent_variance"])
                    total_var_total = sum(
                        empirical["total_variance"]
                    )
                    metrics[f"latent_fraction_mean_r{scale}"] = (
                        sum(empirical["latent_fraction"])
                        / total_regions
                    )
                    metrics[f"latent_fraction_ratio_of_means_r{scale}"] = (
                        latent_total / total_var_total
                        if total_var_total > 0
                        else float("nan")
                    )
                if noise_config is not None:
                    target_region, _ = regional_mean(
                        target, target_mask, scale
                    )
                    mask_expanded = target_mask.unsqueeze(0).expand_as(
                        component_means
                    )
                    component_region_means = regional_mean(
                        component_means, mask_expanded, scale
                    )[0]
                    terms = projection_variance_terms(
                        target_mask,
                        component_logvars,
                        scale,
                        "mean",
                        finite_fields=[
                            multiscale_fields[length]
                            for length, _ in noise_config.finite
                        ],
                    )
                    component_vars = combine_projection_variance(
                        terms, noise_config
                    )
                    analytic = regional_analytic_from_moments(
                        target_region,
                        component_region_means,
                        component_vars,
                        terms["valid"].float(),
                        coverage_levels=coverage_levels,
                        pit_bins=10,
                        quantile_iterations=60,
                    )
                elif use_a2 and shared_noise_rho > 0:
                    analytic = regional_analytic_shared_noise_metrics(
                        target,
                        pred_mean,
                        pred_logvar,
                        target_mask,
                        scale,
                        shared_noise_rho,
                        coverage_levels=coverage_levels,
                        pit_bins=10,
                        quantile_iterations=60,
                    )
                elif (
                    local_gaussian
                    and not use_a2
                    and shared_noise_rho > 0
                    and finite_field is not None
                ):
                    target_region, _ = regional_mean(
                        target, target_mask, scale
                    )
                    mask_expanded = target_mask.unsqueeze(0).expand_as(
                        component_means
                    )
                    component_region_means = regional_mean(
                        component_means, mask_expanded, scale
                    )[0]
                    terms = projection_variance_terms(
                        target_mask,
                        component_logvars,
                        scale,
                        "mean",
                        finite_fields=[finite_field],
                    )
                    component_vars = (
                        (1.0 - shared_noise_rho) * terms["v0"]
                        + shared_noise_rho * terms["v1_finite"][0]
                    )
                    analytic = regional_analytic_from_moments(
                        target_region,
                        component_region_means,
                        component_vars,
                        terms["valid"].float(),
                        coverage_levels=coverage_levels,
                        pit_bins=10,
                        quantile_iterations=60,
                    )
                elif (
                    local_gaussian
                    and not use_a2
                    and shared_noise_rho > 0
                ):
                    analytic = regional_analytic_mixture_metrics(
                        target,
                        component_means,
                        component_logvars,
                        target_mask,
                        scale,
                        rho=shared_noise_rho,
                        coverage_levels=coverage_levels,
                        pit_bins=10,
                        quantile_iterations=60,
                    )
                else:
                    analytic = regional_analytic_mixture_metrics(
                        target,
                        component_means,
                        component_logvars,
                        target_mask,
                        scale,
                        coverage_levels=coverage_levels,
                        pit_bins=10,
                        quantile_iterations=60,
                    )
                analytic_overall = _overall_from_sums(
                    analytic, analytic["n_regions"]
                )
                for key, value in analytic_overall.items():
                    metrics[f"{key}_r{scale}"] = value
                analytic_regions = sum(analytic["n_regions"])
                if analytic_regions > 0:
                    analytic_var = (
                        sum(analytic["analytic_predictive_variance"])
                        / analytic_regions
                    )
                    analytic_mse = (
                        sum(analytic["analytic_squared_error"])
                        / analytic_regions
                    )
                    metrics[f"analytic_spread_skill_ratio_r{scale}"] = (
                        math.sqrt(analytic_var / analytic_mse)
                        if analytic_mse > 0
                        else float("nan")
                    )
            event_id = str(batch["event_id"][0])
            window_id = str(batch["window_id"][0])
            accum = event_stats.setdefault(
                event_id,
                {"n_windows": 0, "window_ids": [], "sums": {}},
            )
            accum["n_windows"] += 1
            accum["window_ids"].append(window_id)
            for key, value in metrics.items():
                accum["sums"][key] = accum["sums"].get(key, 0.0) + value

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for event_id, accum in sorted(event_stats.items()):
            row = {
                "event_id": event_id,
                "n_windows": accum["n_windows"],
                "window_ids": accum["window_ids"],
                "model_type": (
                    "a2_gaussian"
                    if use_a2
                    else "hierarchical_gaussian"
                    if use_global
                    else "local_gaussian"
                ),
                "shared_noise_rho": shared_noise_rho,
                "correlation_length": correlation_length,
                "noise_config": (
                    noise_config.to_dict()
                    if noise_config is not None
                    else None
                ),
            }
            for key, value in accum["sums"].items():
                row[key] = value / float(accum["n_windows"])
            f.write(json.dumps(row) + "\n")
    print(f"wrote {out_path} ({len(event_stats)} events)")


if __name__ == "__main__":
    main()
