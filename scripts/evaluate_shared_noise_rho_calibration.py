#!/usr/bin/env python
"""Reuse one latent rollout set to select stochastic-model shared-noise rho."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sevir_hwlm.data.datamodule import collate_batch, create_dataset  # noqa: E402
from sevir_hwlm.metrics.probabilistic import (  # noqa: E402
    gaussian_mixture_crps,
    regional_gaussian_mixture_moments,
    regional_mean,
)
from sevir_hwlm.models.gaussian import clamp_logvar  # noqa: E402
from sevir_hwlm.models.world_model import build_world_model  # noqa: E402
from sevir_hwlm.trainers.checkpoint import load_torch_state  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest-csv", required=True)
    parser.add_argument("--scales", nargs="+", type=int, default=[8, 32, 64])
    parser.add_argument(
        "--rhos",
        nargs="+",
        type=float,
        default=[0.0, 0.001, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5],
    )
    parser.add_argument("--mc-samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-csv", required=True)
    args = parser.parse_args()

    checkpoint = load_torch_state(args.checkpoint)
    cfg = checkpoint["config"]
    model_cfg = cfg["model"]
    if model_cfg.get("use_a2_gaussian", False):
        raise SystemExit("calibration script targets stochastic latent models")
    if not model_cfg.get("use_local_gaussian", False):
        raise SystemExit("checkpoint does not have local Gaussian latents")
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
        seed=seed,
    )
    if len(dataset) == 0:
        raise SystemExit("calibration manifest is empty")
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
    if model_cfg.get("use_global_gaussian", False):
        model_kwargs = {
            "sample_global": True,
            "sample_local": True,
        }
    else:
        model_kwargs = {"sample_local": True}
    rhos = [float(rho) for rho in args.rhos]
    if any(not 0.0 <= rho <= 1.0 for rho in rhos):
        raise SystemExit("all rhos must be in [0, 1]")
    sums = {
        (rho, scale): [0.0, 0] for rho in rhos for scale in args.scales
    }
    n_windows = 0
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
            n_windows += 1
            for scale in args.scales:
                target_region, counts = regional_mean(
                    target, target_mask, scale
                )
                valid = counts > 0
                independent = regional_gaussian_mixture_moments(
                    component_means,
                    component_logvars,
                    target_mask,
                    scale,
                    return_components=True,
                    rho=0.0,
                )
                shared = regional_gaussian_mixture_moments(
                    component_means,
                    component_logvars,
                    target_mask,
                    scale,
                    return_components=True,
                    rho=1.0,
                )
                for rho in rhos:
                    component_vars = (
                        (1.0 - rho) * independent["component_vars"]
                        + rho * shared["component_vars"]
                    )
                    crps = gaussian_mixture_crps(
                        target_region,
                        independent["component_means"],
                        component_vars,
                    )
                    value = (crps * valid).sum()
                    count = int(valid.sum().item())
                    sums[(rho, scale)][0] += float(value.item())
                    sums[(rho, scale)][1] += count
    rows = []
    for rho in rhos:
        scale_values = {}
        for scale in args.scales:
            total, count = sums[(rho, scale)]
            scale_values[str(scale)] = total / count if count else None
        values = [
            scale_values[str(scale)]
            for scale in args.scales
            if scale_values[str(scale)] is not None
        ]
        rows.append(
            {
                "rho": rho,
                **{
                    f"analytic_crps_r{scale}": scale_values[str(scale)]
                    for scale in args.scales
                },
                "mean_analytic_crps": (
                    sum(values) / len(values) if values else None
                ),
                "n_windows": n_windows,
            }
        )
    rows.sort(key=lambda row: row["mean_analytic_crps"])
    selected = rows[0]
    out_json = {
        "selection_criterion": (
            "minimum equal-weight mean analytic regional CRPS over scales "
            f"{args.scales}"
        ),
        "checkpoint": str(args.checkpoint),
        "manifest_csv": str(args.manifest_csv),
        "mc_samples": int(args.mc_samples),
        "n_windows": n_windows,
        "selected": selected,
        "candidates": rows,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(
        json.dumps(out_json, indent=2) + "\n", encoding="utf-8"
    )
    pd.DataFrame(rows).to_csv(args.out_csv, index=False)
    print(json.dumps(selected, indent=2))


if __name__ == "__main__":
    main()
