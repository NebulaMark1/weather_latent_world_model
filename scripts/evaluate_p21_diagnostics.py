#!/usr/bin/env python
"""Lead-group, intensity-group, and variance-decomposition P2.1 diagnostics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sevir_hwlm.data.datamodule import collate_batch, create_dataset  # noqa: E402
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
from sevir_hwlm.models.gaussian import clamp_logvar  # noqa: E402
from sevir_hwlm.models.world_model import build_world_model  # noqa: E402
from sevir_hwlm.trainers.checkpoint import load_torch_state  # noqa: E402


def _parse_config(value: str) -> tuple[str, float, float | None]:
    parts = value.split(":")
    if len(parts) == 2:
        label, rho = parts
        return label, float(rho), None
    if len(parts) == 3:
        label, rho, length = parts
        return label, float(rho), float(length)
    raise ValueError("config must be label:rho[:length]")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest-csv", required=True)
    parser.add_argument("--config", action="append", required=True)
    parser.add_argument("--intensity-threshold-json", required=True)
    parser.add_argument("--scales", nargs="+", type=int, default=[8, 32, 64, 128])
    parser.add_argument("--mc-samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    checkpoint = load_torch_state(args.checkpoint)
    cfg = checkpoint["config"]
    model_cfg = cfg["model"]
    if model_cfg.get("use_a2_gaussian", False):
        raise SystemExit("P2.1 diagnostics target stochastic latent models")
    configs = [_parse_config(value) for value in args.config]
    lengths = sorted({
        length for _, _, length in configs if length is not None
    })
    threshold_payload = json.loads(
        Path(args.intensity_threshold_json).read_text(encoding="utf-8")
    )
    threshold = float(threshold_payload["median_threshold"])
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    use_amp = bool(args.amp) and device.type == "cuda"
    torch.manual_seed(int(args.seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(args.seed))
    dataset = create_dataset(
        cfg,
        "val",
        manifest_path=args.manifest_csv,
        seed=int(args.seed),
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
    if model_cfg.get("use_global_gaussian", False):
        model_kwargs = {"sample_global": True, "sample_local": True}
    else:
        model_kwargs = {"sample_local": True}
    fields = {
        length: FiniteGaussianField(
            height=384,
            width=384,
            correlation_length=length,
            device=device,
            dtype=torch.float32,
        )
        for length in lengths
    }
    scales = [int(scale) for scale in args.scales]
    sums: dict[tuple[str, int], dict[str, float]] = {}
    counts: dict[tuple[str, int], dict[str, int]] = {}
    lead_groups = ((0, 4), (4, 8), (8, 12))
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
            if input_mask.any():
                intensity = float(
                    input_values[input_mask].mean().item()
                )
            else:
                intensity = 0.0
            intensity_group = (
                "high_intensity" if intensity >= threshold else "low_intensity"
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
            mask_expanded = target_mask.unsqueeze(0).expand_as(
                component_means
            )
            for scale in scales:
                target_region, _ = regional_mean(target, target_mask, scale)
                component_region_means = regional_mean(
                    component_means, mask_expanded, scale
                )[0]
                scale_terms = projection_variance_terms(
                    target_mask,
                    component_logvars,
                    scale,
                    "mean",
                    finite_fields=[fields[length] for length in lengths],
                )
                v0 = scale_terms["v0"]
                v1_global = scale_terms["v1_global"]
                valid = scale_terms["valid"]
                for label, rho, length in configs:
                    if length is None:
                        v1 = v1_global
                    else:
                        length_index = lengths.index(length)
                        v1 = scale_terms["v1_finite"][length_index]
                    component_vars = (1.0 - rho) * v0 + rho * v1
                    key = (label, scale)
                    if key not in sums:
                        sums[key] = {}
                        counts[key] = {}
                    crps = gaussian_mixture_crps(
                        target_region,
                        component_region_means,
                        component_vars,
                    )
                    valid_count = int(valid.sum().item())
                    if valid_count:
                        value = float(
                            (crps * valid).sum().item() / valid_count
                        )
                        sums[key][f"crps_{intensity_group}"] = (
                            sums[key].get(f"crps_{intensity_group}", 0.0)
                            + value
                        )
                        counts[key][f"crps_{intensity_group}"] = (
                            counts[key].get(f"crps_{intensity_group}", 0)
                            + 1
                        )
                        for group_index, (start, end) in enumerate(
                            lead_groups
                        ):
                            lead_crps = crps[:, start:end]
                            lead_valid = valid[:, start:end]
                            lead_count = int(lead_valid.sum().item())
                            if lead_count:
                                lead_value = float(
                                    (lead_crps * lead_valid).sum().item()
                                    / lead_count
                                )
                                name = f"crps_lead_{group_index}"
                                sums[key][name] = sums[key].get(name, 0.0) + lead_value
                                counts[key][name] = counts[key].get(name, 0) + 1
                    latent_var = component_region_means.var(
                        dim=0, unbiased=False
                    )
                    decoder_independent = (1.0 - rho) * v0.mean(dim=0)
                    decoder_correlated = rho * v1.mean(dim=0)
                    total_var = (
                        latent_var
                        + decoder_independent
                        + decoder_correlated
                    )
                    for name, value_map in (
                        ("latent_variance", latent_var),
                        ("decoder_independent_variance", decoder_independent),
                        ("decoder_correlated_variance", decoder_correlated),
                        ("total_predictive_variance", total_var),
                    ):
                        valid_count = int(valid.sum().item())
                        if valid_count:
                            sums[key][name] = sums[key].get(name, 0.0) + float(
                                (value_map * valid).sum().item()
                                / valid_count
                            )
                            counts[key][name] = counts[key].get(name, 0) + 1
    rows = []
    for label, rho, length in configs:
        for scale in scales:
            key = (label, scale)
            row = {
                "config": label,
                "rho": rho,
                "correlation_length": length,
                "scale": scale,
            }
            for metric, total in sums[key].items():
                row[metric] = total / float(counts[key][metric])
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(args.out_csv, index=False)
    payload = {
        "intensity_threshold_json": str(args.intensity_threshold_json),
        "intensity_threshold": threshold,
        "lead_groups": [list(group) for group in lead_groups],
        "configs": [
            {"label": label, "rho": rho, "correlation_length": length}
            for label, rho, length in configs
        ],
        "scales": scales,
    }
    Path(args.out_json).write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {args.out_csv} ({len(table)} rows)")


if __name__ == "__main__":
    main()
