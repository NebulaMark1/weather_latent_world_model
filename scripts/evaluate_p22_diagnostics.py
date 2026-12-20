#!/usr/bin/env python
"""P2.2 per-event lead/intensity and variance-decomposition diagnostics."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sevir_hwlm.data.datamodule import collate_batch, create_dataset  # noqa: E402
from sevir_hwlm.evaluation.multiscale_noise import (  # noqa: E402
    SpatialNoiseConfig,
    combine_projection_variance,
)
from sevir_hwlm.evaluation.spatial_correlation import (  # noqa: E402
    FiniteGaussianField,
)
from sevir_hwlm.evaluation.spatial_projection import (  # noqa: E402
    projection_variance_terms,
)
from sevir_hwlm.metrics.probabilistic import (  # noqa: E402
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
LEAD_GROUPS = ((0, 4), (4, 8), (8, 12))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest-csv", required=True)
    parser.add_argument(
        "--config",
        action="append",
        required=True,
        help="label:path_to_noise_config_json",
    )
    parser.add_argument(
        "--scales",
        nargs="+",
        type=int,
        default=[8, 16, 32, 64, 128],
    )
    parser.add_argument("--coverage-levels", nargs="+", type=float, default=[0.5, 0.8, 0.9, 0.95])
    parser.add_argument("--mc-samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--intensity-threshold-json",
        default="outputs/p21-diagnostics/calibration/intensity_threshold.json",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--out-per-event", required=True)
    parser.add_argument("--out-variance", required=True)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    checkpoint = load_torch_state(args.checkpoint)
    cfg = checkpoint["config"]
    if not cfg["model"].get("use_local_gaussian", False):
        raise SystemExit("P2.2 diagnostics target local Gaussian latents")
    configs = []
    for value in args.config:
        label, path = value.split(":", 1)
        configs.append((label, SpatialNoiseConfig.from_json_file(path)))
    lengths = sorted(
        {
            float(length)
            for _, config in configs
            for length in config.lengths
        }
    )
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
        max_windows=args.max_windows,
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
    model_kwargs = {"sample_local": True}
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
    config_terms = []
    for label, config in configs:
        config_terms.append(
            (
                label,
                config,
                [
                    (length_index[float(length)], float(weight))
                    for length, weight in config.finite
                ],
            )
        )
    scales = [int(scale) for scale in args.scales]
    coverage_levels = tuple(float(level) for level in args.coverage_levels)
    threshold = json.loads(
        Path(args.intensity_threshold_json).read_text(
            encoding="utf-8"
        )
    )["median_threshold"]
    per_event_rows = []
    variance_rows = []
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
            input_values = batch["vil_input"][:, :, -1]
            input_mask = batch["vil_input_mask"][:, :, -1].bool()
            intensity = (
                float(input_values[input_mask].mean().item())
                if input_mask.any()
                else 0.0
            )
            intensity_label = (
                "high_intensity" if intensity >= threshold else "low_intensity"
            )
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
                        **model_kwargs,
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
                terms = projection_variance_terms(
                    target_mask,
                    component_logvars,
                    scale,
                    "mean",
                    finite_fields=fields,
                )
                v0 = terms["v0"]
                v1_global = terms["v1_global"]
                v1_finite = terms["v1_finite"]
                valid = terms["valid"]
                total_valid = int(valid.sum().item())
                if total_valid == 0:
                    continue
                latent_var = component_region_means.var(
                    dim=0, unbiased=False
                )
                for label, config, finite_terms in config_terms:
                    component_vars = (
                        float(config.independent) * v0
                        + float(config.global_shared) * v1_global
                    )
                    for length_idx, weight in finite_terms:
                        component_vars = (
                            component_vars
                            + weight * v1_finite[length_idx]
                        )
                    stats = regional_analytic_from_moments(
                        target_region,
                        component_region_means,
                        component_vars,
                        valid.float(),
                        coverage_levels=coverage_levels,
                        pit_bins=10,
                        quantile_iterations=60,
                    )
                    n_regions = np.asarray(stats["n_regions"], dtype=float)
                    total_regions = float(n_regions.sum())
                    if total_regions <= 0:
                        continue
                    row = {
                        "event_id": event_id,
                        "config": label,
                        "intensity_label": intensity_label,
                        "intensity_value": intensity,
                        "scale": scale,
                        "crps": float(
                            sum(stats["analytic_crps"]) / total_regions
                        ),
                    }
                    for level in coverage_levels:
                        row[f"coverage_{level:g}"] = float(
                            sum(
                                stats[f"analytic_coverage_{level:g}"]
                            )
                            / total_regions
                        )
                    for group_index, (start, end) in enumerate(
                        LEAD_GROUPS
                    ):
                        group_regions = float(
                            n_regions[start:end].sum()
                        )
                        if group_regions <= 0:
                            continue
                        row[f"crps_lead_{group_index}"] = float(
                            sum(stats["analytic_crps"][start:end])
                            / group_regions
                        )
                        for level in coverage_levels:
                            row[
                                f"coverage_{level:g}_lead_{group_index}"
                            ] = float(
                                sum(
                                    stats[
                                        f"analytic_coverage_{level:g}"
                                    ][start:end]
                                )
                                / group_regions
                            )
                    per_event_rows.append(row)
                    independent_var = (
                        float(config.independent) * v0.mean(dim=0)
                    )
                    correlated_var = (
                        component_vars.mean(dim=0) - independent_var
                    )
                    total_var = (
                        latent_var + independent_var + correlated_var
                    )
                    valid_float = valid.float()
                    for component_name, value in (
                        ("latent", latent_var),
                        ("decoder_independent", independent_var),
                        ("decoder_correlated", correlated_var),
                        ("total_predictive", total_var),
                    ):
                        variance_rows.append(
                            {
                                "event_id": event_id,
                                "config": label,
                                "intensity_label": intensity_label,
                                "scale": scale,
                                "projection": "mean",
                                "component": component_name,
                                "value": float(
                                    (value * valid_float).sum().item()
                                    / total_valid
                                ),
                            }
                        )
                # signed projection variance decomposition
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
                    valid = terms["valid"]
                    total_valid = int(valid.sum().item())
                    if total_valid == 0:
                        continue
                    latent_var = comp_proj.var(dim=0, unbiased=False)
                    v0 = terms["v0"]
                    v1_global = terms["v1_global"]
                    v1_finite = terms["v1_finite"]
                    for label, config, finite_terms in config_terms:
                        component_vars = (
                            float(config.independent) * v0
                            + float(config.global_shared) * v1_global
                        )
                        for length_idx, weight in finite_terms:
                            component_vars = (
                                component_vars
                                + weight * v1_finite[length_idx]
                            )
                        independent_var = (
                            float(config.independent) * v0.mean(dim=0)
                        )
                        correlated_var = (
                            component_vars.mean(dim=0) - independent_var
                        )
                        total_var = (
                            latent_var + independent_var + correlated_var
                        )
                        valid_float = valid.float()
                        for component_name, value in (
                            ("latent", latent_var),
                            ("decoder_independent", independent_var),
                            ("decoder_correlated", correlated_var),
                            ("total_predictive", total_var),
                        ):
                            variance_rows.append(
                                {
                                    "event_id": event_id,
                                    "config": label,
                                    "intensity_label": intensity_label,
                                    "scale": scale,
                                    "projection": projection,
                                    "component": component_name,
                                    "value": float(
                                        (value * valid_float).sum().item()
                                        / total_valid
                                    ),
                                }
                            )
    pd.DataFrame(per_event_rows).to_csv(
        args.out_per_event, index=False
    )
    pd.DataFrame(variance_rows).to_csv(args.out_variance, index=False)
    payload = {
        "checkpoint": str(args.checkpoint),
        "manifest_csv": str(args.manifest_csv),
        "configs": [
            {"label": label, "noise_config": config.to_dict()}
            for label, config in configs
        ],
        "scales": scales,
        "coverage_levels": list(coverage_levels),
        "lead_groups": [list(group) for group in LEAD_GROUPS],
        "intensity_threshold": threshold,
        "n_events": len({row["event_id"] for row in per_event_rows}),
    }
    Path(args.out_json).write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {args.out_per_event} ({len(per_event_rows)} rows)")
    print(f"wrote {args.out_variance} ({len(variance_rows)} rows)")


if __name__ == "__main__":
    main()
