#!/usr/bin/env python
"""Strict per-region variance-matching diagnostic on the independent set."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sevir_hwlm.data.datamodule import collate_batch, create_dataset  # noqa: E402
from sevir_hwlm.evaluation.multiscale_noise import (  # noqa: E402
    SpatialNoiseConfig,
)
from sevir_hwlm.evaluation.p23a_candidates import (  # noqa: E402
    candidate_config,
)
from sevir_hwlm.evaluation.region_variance_matching import (  # noqa: E402
    region_variance_match,
)
from sevir_hwlm.evaluation.spatial_correlation import (  # noqa: E402
    FiniteGaussianField,
)
from sevir_hwlm.evaluation.spatial_projection import (  # noqa: E402
    projection_variance_terms,
)
from sevir_hwlm.metrics.probabilistic import (  # noqa: E402
    gaussian_mixture_crps,
    regional_analytic_from_moments,
    regional_mean,
)
from sevir_hwlm.metrics.projections import (  # noqa: E402
    projection_moments,
)
from sevir_hwlm.models.gaussian import clamp_logvar  # noqa: E402
from sevir_hwlm.models.world_model import build_world_model  # noqa: E402
from sevir_hwlm.trainers.checkpoint import load_torch_state  # noqa: E402


SIGNED_PROJECTIONS = (
    "left_minus_right",
    "top_minus_bottom",
    "center_minus_surround",
)


def _event_stats(
    target: torch.Tensor,
    component_means: torch.Tensor,
    component_vars: torch.Tensor,
    valid: torch.Tensor,
    coverage_levels: tuple[float, ...],
) -> dict[str, float]:
    stats = regional_analytic_from_moments(
        target,
        component_means,
        component_vars,
        valid.float(),
        coverage_levels=coverage_levels,
        pit_bins=10,
        quantile_iterations=60,
    )
    n = sum(stats["n_regions"])
    if n <= 0:
        return {}
    out = {
        "crps": float(sum(stats["analytic_crps"]) / n),
        "predictive_variance": float(
            sum(stats["analytic_predictive_variance"]) / n
        ),
    }
    for level in coverage_levels:
        out[f"coverage_{level:g}"] = float(
            sum(stats[f"analytic_coverage_{level:g}"]) / n
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest-csv", required=True)
    parser.add_argument("--spatial-config-json", required=True)
    parser.add_argument("--scales", nargs="+", type=int, default=[8, 16, 32, 64, 128])
    parser.add_argument("--coverage-levels", nargs="+", type=float, default=[0.5, 0.8, 0.9, 0.95])
    parser.add_argument("--mc-samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--out-rho-csv", required=True)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()
    t0 = time.time()
    checkpoint = load_torch_state(args.checkpoint)
    cfg = checkpoint["config"]
    if not cfg["model"].get("use_local_gaussian", False):
        raise SystemExit("region control targets local Gaussian latents")
    spatial_config = SpatialNoiseConfig.from_json_file(
        args.spatial_config_json
    )
    lengths = sorted(spatial_config.lengths)
    scales = [int(scale) for scale in args.scales]
    coverage_levels = tuple(float(level) for level in args.coverage_levels)
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    use_amp = bool(args.amp) and device.type == "cuda"
    seed = int(args.seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    dataset = create_dataset(
        cfg,
        "val",
        manifest_path=args.manifest_csv,
        max_windows=args.max_windows,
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
    fields = [
        FiniteGaussianField(
            height=int(cfg["data"].get("vil_height", 384)),
            width=int(cfg["data"].get("vil_width", 384)),
            correlation_length=length,
            device=device,
            dtype=torch.float32,
        )
        for length in lengths
    ]
    length_index = {length: index for index, length in enumerate(lengths)}
    finite_terms = [
        (length_index[float(length)], float(weight))
        for length, weight in spatial_config.finite
    ]
    per_event_rows = []
    rho_rows = []
    max_var_error = 0.0
    max_crps_error = 0.0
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
            event_id = str(batch["event_id"][0])
            b, t, c, h, w = target.shape
            component_means = torch.empty(
                (args.mc_samples, b, t, c, h, w),
                device=device,
                dtype=torch.float32,
            )
            component_logvars = torch.empty_like(component_means)
            for sample in range(args.mc_samples):
                with torch.amp.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                    enabled=use_amp,
                ):
                    out = model(
                        **{
                            modality: batch[f"{modality}_input"]
                            for modality in input_modalities
                        },
                        reconstruct=False,
                        sample_local=True,
                    )
                component_means[sample] = out["pred_mean"].float()
                component_logvars[sample] = clamp_logvar(
                    out["pred_logvar"].float()
                )
            mask_expanded = target_mask.unsqueeze(0).expand_as(
                component_means
            )
            for scale in scales:
                target_region, _ = regional_mean(
                    target, target_mask, scale
                )
                component_region_means = regional_mean(
                    component_means, mask_expanded, scale
                )[0]
                mean_terms = projection_variance_terms(
                    target_mask,
                    component_logvars,
                    scale,
                    "mean",
                    finite_fields=fields,
                )
                formula = region_variance_match(
                    mean_terms, spatial_config
                )
                safe = formula["safe"]
                bad = formula["bad"]
                bad_any = bad.any(dim=0)
                safe_any = safe.any(dim=0)
                variance_error = float(
                    (
                        formula["matched_global"][safe]
                        - formula["v_spatial"][safe]
                    )
                    .abs()
                    .max()
                    .item()
                )
                max_var_error = max(max_var_error, variance_error)
                if variance_error > 1e-5:
                    raise AssertionError(
                        f"mean component variance mismatch {variance_error}"
                    )
                crps_spatial = gaussian_mixture_crps(
                    target_region,
                    component_region_means,
                    formula["v_spatial"],
                )
                crps_global = gaussian_mixture_crps(
                    target_region,
                    component_region_means,
                    formula["matched_global"],
                )
                all_safe = safe.all(dim=0)
                crps_error = (
                    float(
                        (crps_spatial[all_safe] - crps_global[all_safe])
                        .abs()
                        .max()
                        .item()
                    )
                    if bool(all_safe.any())
                    else 0.0
                )
                max_crps_error = max(max_crps_error, crps_error)
                if crps_error > 1e-6:
                    raise AssertionError(
                        f"mean CRPS mismatch {crps_error}"
                    )
                metric_valid = mean_terms["valid"] & ~bad_any
                safe_rho = formula["rho"][safe & safe_any]
                if safe_rho.numel():
                    rho_mean = float(safe_rho.mean().item())
                    rho_min = float(safe_rho.min().item())
                    rho_max = float(safe_rho.max().item())
                else:
                    rho_mean = rho_min = rho_max = float("nan")
                rho_rows.append(
                    {
                        "event_id": event_id,
                        "scale": scale,
                        "rho_mean": rho_mean,
                        "rho_min": rho_min,
                        "rho_max": rho_max,
                        "safe_components": int(safe.sum().item()),
                        "bad_components": int(bad.sum().item()),
                        "metric_valid_regions": int(
                            metric_valid.sum().item()
                        ),
                    }
                )
                for projection in SIGNED_PROJECTIONS:
                    target_proj, comp_proj, _, _ = projection_moments(
                        target,
                        target_mask,
                        component_means,
                        component_logvars,
                        scale,
                        projection,
                        rho=0.0,
                    )
                    terms = projection_variance_terms(
                        target_mask,
                        component_logvars,
                        scale,
                        projection,
                        finite_fields=fields,
                    )
                    v_spatial = (
                        float(spatial_config.independent)
                        * terms["v0"]
                        + float(spatial_config.global_shared)
                        * terms["v1_global"]
                    )
                    for length_idx, weight in finite_terms:
                        v_spatial = (
                            v_spatial
                            + weight * terms["v1_finite"][length_idx]
                        )
                    v_global = (
                        (1.0 - formula["rho"]) * terms["v0"]
                        + formula["rho"] * terms["v1_global"]
                    )
                    valid = terms["valid"] & ~bad_any
                    spatial_stats = _event_stats(
                        target_proj,
                        comp_proj,
                        v_spatial,
                        valid,
                        coverage_levels,
                    )
                    global_stats = _event_stats(
                        target_proj,
                        comp_proj,
                        v_global,
                        valid,
                        coverage_levels,
                    )
                    for variant, stats in (
                        ("spatial", spatial_stats),
                        ("region_matched_global", global_stats),
                    ):
                        if not stats:
                            continue
                        row = {
                            "event_id": event_id,
                            "scale": scale,
                            "projection": projection,
                            "variant": variant,
                        }
                        row.update(stats)
                        per_event_rows.append(row)
    pd.DataFrame(per_event_rows).to_csv(args.out_csv, index=False)
    pd.DataFrame(rho_rows).to_csv(args.out_rho_csv, index=False)
    payload = {
        "checkpoint": str(args.checkpoint),
        "manifest_csv": str(args.manifest_csv),
        "spatial_config": spatial_config.to_dict(),
        "scales": scales,
        "coverage_levels": list(coverage_levels),
        "max_mean_variance_error": max_var_error,
        "max_mean_crps_error": max_crps_error,
        "diagnostic": (
            "per-component/lead/region rho from regional-mean conditional "
            "variances; not a unified generative model"
        ),
        "elapsed_sec": time.time() - t0,
    }
    Path(args.out_json).write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
