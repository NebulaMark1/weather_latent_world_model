#!/usr/bin/env python
"""Compute controlled candidate-library per-event/lead/scale/projection CRPS."""

from __future__ import annotations

import argparse
import json
import sys
import time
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
)
from sevir_hwlm.evaluation.p23a_candidates import (  # noqa: E402
    build_candidate_library,
    candidate_config,
)
from sevir_hwlm.evaluation.spatial_correlation import (  # noqa: E402
    FiniteGaussianField,
)
from sevir_hwlm.evaluation.spatial_projection import (  # noqa: E402
    projection_variance_terms,
)
from sevir_hwlm.metrics.probabilistic import (  # noqa: E402
    gaussian_mixture_crps,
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
PROJECTIONS = ("mean",) + SIGNED_PROJECTIONS


def _masked_mean_std_max(
    values: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[float, float, float]:
    selected = values[mask]
    if selected.numel() == 0:
        return 0.0, 0.0, 0.0
    return (
        float(selected.mean().item()),
        float(selected.std(unbiased=False).item()),
        float(selected.max().item()),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest-csv", required=True)
    parser.add_argument("--out-npz", required=True)
    parser.add_argument("--out-features-csv", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-candidates-json", required=True)
    parser.add_argument("--scales", nargs="+", type=int, default=[8, 16, 32, 64, 128])
    parser.add_argument("--mc-samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--max-windows", type=int, default=None)
    args = parser.parse_args()
    t0 = time.time()
    checkpoint = load_torch_state(args.checkpoint)
    cfg = checkpoint["config"]
    if not cfg["model"].get("use_local_gaussian", False):
        raise SystemExit("P2.3A oracle targets local Gaussian latents")
    candidates = build_candidate_library()
    configs = [candidate_config(candidate) for candidate in candidates]
    lengths = sorted(
        {
            float(length)
            for config in configs
            for length in config.lengths
        }
    )
    scales = [int(scale) for scale in args.scales]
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
    config_terms = [
        (
            config,
            [
                (length_index[float(length)], float(weight))
                for length, weight in config.finite
            ],
        )
        for config in configs
    ]
    n_candidates = len(candidates)
    n_scales = len(scales)
    n_proj = len(PROJECTIONS)
    per_event_lead = []
    event_ids = []
    feature_rows = []
    feature_names = [
        "hist_vil_mean",
        "hist_vil_std",
        "hist_vil_max",
        "hist_strong_area_fraction",
        "hist_recent_trend",
        "hist_frame_change",
        "sigma_mean_event",
        "sigma_std_event",
        "sigma_mean_lead",
        "sigma_std_lead",
        "forecast_lead",
    ]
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
            event_ids.append(event_id)
            input_vil = batch["vil_input"][:, :, :, :, :].float()
            input_mask = batch["vil_input_mask"][:, :, :, :, :].bool()
            last_values = input_vil[:, 0, -1]
            last_mask = input_mask[:, 0, -1]
            hist_mean, hist_std, hist_max = _masked_mean_std_max(
                last_values, last_mask
            )
            if last_mask.any():
                strong_fraction = float(
                    (last_values[last_mask] > 0.2).float().mean().item()
                )
            else:
                strong_fraction = 0.0
            last4 = input_vil[:, 0, -4:]
            prev4 = input_vil[:, 0, -8:-4]
            last4_mean = (
                (last4 * input_mask[:, 0, -4:]).sum()
                / input_mask[:, 0, -4:].sum().clamp_min(1)
            )
            prev4_mean = (
                (prev4 * input_mask[:, 0, -8:-4]).sum()
                / input_mask[:, 0, -8:-4].sum().clamp_min(1)
            )
            recent_trend = float((last4_mean - prev4_mean).item())
            diffs = (input_vil[:, 0, 1:] - input_vil[:, 0, :-1]).abs()
            frame_change = float(
                (diffs * input_mask[:, 0, 1:]).sum().item()
                / input_mask[:, 0, 1:].sum().clamp_min(1).item()
            )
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
            sigma = torch.exp(
                0.5 * clamp_logvar(component_logvars.float())
            )
            sigma_mean_event = float(sigma.mean().item())
            sigma_std_event = float(
                sigma.std(unbiased=False).item()
            )
            sigma_lead_mean = sigma.mean(
                dim=(0, 1, 3, 4, 5)
            )
            sigma_lead_std = sigma.std(
                dim=(0, 1, 3, 4, 5), unbiased=False
            )
            for lead in range(t):
                feature_rows.append(
                    {
                        "event_id": event_id,
                        "forecast_lead": lead + 1,
                        "hist_vil_mean": hist_mean,
                        "hist_vil_std": hist_std,
                        "hist_vil_max": hist_max,
                        "hist_strong_area_fraction": strong_fraction,
                        "hist_recent_trend": recent_trend,
                        "hist_frame_change": frame_change,
                        "sigma_mean_event": sigma_mean_event,
                        "sigma_std_event": sigma_std_event,
                        "sigma_mean_lead": float(
                            sigma_lead_mean[lead].item()
                        ),
                        "sigma_std_lead": float(
                            sigma_lead_std[lead].item()
                        ),
                    }
                )
            window_array = np.full(
                (t, n_scales, n_proj, n_candidates),
                np.nan,
                dtype=np.float64,
            )
            mask_expanded = target_mask.unsqueeze(0).expand_as(
                component_means
            )
            for scale_index, scale in enumerate(scales):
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
                projection_payloads = [
                    (
                        target_region,
                        component_region_means,
                        mean_terms,
                    )
                ]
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
                    projection_payloads.append(
                        (target_proj, comp_proj, terms)
                    )
                for projection_index, (
                    target_proj,
                    comp_proj,
                    terms,
                ) in enumerate(projection_payloads):
                    valid = terms["valid"]
                    counts = valid.float().sum(dim=(-2, -1))
                    v0 = terms["v0"]
                    v1g = terms["v1_global"]
                    v1f = terms["v1_finite"]
                    for candidate_index, (
                        config,
                        finite_terms,
                    ) in enumerate(config_terms):
                        component_vars = (
                            float(config.independent) * v0
                            + float(config.global_shared) * v1g
                        )
                        for length_idx, weight in finite_terms:
                            component_vars = (
                                component_vars
                                + weight * v1f[length_idx]
                            )
                        crps = gaussian_mixture_crps(
                            target_proj, comp_proj, component_vars
                        )
                        crps_mean = (
                            (crps * valid).sum(dim=(-2, -1))
                            / counts.clamp_min(1.0)
                        )
                        values = crps_mean[0, :, 0].detach().cpu().numpy()
                        values = np.where(
                            counts[0, :, 0]
                            .detach()
                            .cpu()
                            .numpy()
                            > 0,
                            values,
                            np.nan,
                        )
                        window_array[
                            :,
                            scale_index,
                            projection_index,
                            candidate_index,
                        ] = values
            per_event_lead.append(window_array)
    array = np.stack(per_event_lead, axis=0)
    pd.DataFrame(feature_rows).to_csv(
        args.out_features_csv, index=False
    )
    np.savez(
        args.out_npz,
        event_ids=np.asarray(event_ids),
        leads=np.arange(1, array.shape[1] + 1),
        scales=np.asarray(scales),
        projections=np.asarray(PROJECTIONS),
        candidate_names=np.asarray(
            [candidate["name"] for candidate in candidates]
        ),
        crps=array.astype(np.float32),
    )
    candidate_payload = {
        "n_candidates": n_candidates,
        "spatial_rho_subsets": {
            "small_rho0.5": [0.5],
            "medium_rho0.25_0.5": [0.25, 0.5],
            "main_rho0.25_0.5_0.75": [0.25, 0.5, 0.75],
        },
        "candidates": candidates,
    }
    Path(args.out_candidates_json).write_text(
        json.dumps(candidate_payload, indent=2) + "\n",
        encoding="utf-8",
    )
    payload = {
        "checkpoint": str(args.checkpoint),
        "manifest_csv": str(args.manifest_csv),
        "n_windows": len(event_ids),
        "n_candidates": n_candidates,
        "scales": scales,
        "projections": list(PROJECTIONS),
        "feature_names": feature_names,
        "elapsed_sec": time.time() - t0,
        "peak_cuda_memory_mb": (
            torch.cuda.max_memory_allocated(device) / 1e6
            if device.type == "cuda"
            else 0.0
        ),
    }
    Path(args.out_json).write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
