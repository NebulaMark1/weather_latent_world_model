#!/usr/bin/env python
"""Gradient-norm/cosine diagnostics for forecast NLL vs regional U-CRPS."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sevir_hwlm.data.datamodule import collate_batch, create_dataset  # noqa: E402
from sevir_hwlm.losses.gaussian_nll import masked_gaussian_nll  # noqa: E402
from sevir_hwlm.metrics.probabilistic import (  # noqa: E402
    gaussian_mixture_crps,
    gaussian_mixture_crps_u_statistic,
    regional_gaussian_mixture_moments,
    regional_mean,
)
from sevir_hwlm.models.gaussian import clamp_logvar  # noqa: E402
from sevir_hwlm.models.world_model import build_world_model  # noqa: E402
from sevir_hwlm.trainers.checkpoint import load_torch_state  # noqa: E402


def _module_group(model: torch.nn.Module, name: str) -> list[torch.nn.Parameter]:
    if name == "global_prior":
        modules = [model.global_prior]
    elif name == "global_posterior":
        modules = [model.global_posterior]
    elif name == "loading_prior":
        modules = [model.loading_prior]
    elif name == "loading_posterior":
        modules = [model.loading_posterior]
    elif name == "local_mean":
        modules = [
            model.prior.out_projection,
            model.posterior.out_projection,
        ]
    elif name == "local_logvar":
        modules = [
            getattr(model.prior, "logvar_projection", None),
            getattr(model.posterior, "logvar_projection", None),
        ]
    elif name == "decoder_mean":
        modules = [model.decoder.net]
    elif name == "decoder_logvar":
        modules = [model.decoder.logvar_head]
    else:
        raise ValueError(name)
    params = []
    for module in modules:
        if module is not None:
            params.extend(module.parameters())
    return params


def _flat_grad(
    loss: torch.Tensor,
    params: list[torch.nn.Parameter],
    *,
    retain_graph: bool,
) -> torch.Tensor:
    grads = torch.autograd.grad(
        loss,
        params,
        retain_graph=retain_graph,
        allow_unused=True,
    )
    flat = [
        grad.detach().reshape(-1)
        for grad in grads
        if grad is not None
    ]
    if not flat:
        return torch.zeros(1)
    return torch.cat(flat)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest-csv", default=None)
    parser.add_argument("--max-windows", type=int, default=2)
    parser.add_argument("--mc-samples", type=int, default=2)
    parser.add_argument("--scales", nargs="+", type=int, default=[8, 32, 64])
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    checkpoint = load_torch_state(args.checkpoint)
    cfg = checkpoint["config"]
    model = build_world_model(cfg).to(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model.load_state_dict(checkpoint["model"])
    model.eval()
    use_a2 = bool(cfg["model"].get("use_a2_gaussian", False))
    use_global = bool(cfg["model"].get("use_global_gaussian", False))
    device = next(model.parameters()).device
    torch.manual_seed(int(args.seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(args.seed))
    dataset = create_dataset(
        cfg,
        "val",
        max_windows=None if args.manifest_csv else args.max_windows,
        manifest_path=args.manifest_csv,
        seed=int(args.seed),
    )
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_batch,
    )
    input_modalities = tuple(
        cfg["data"].get("input_modalities", ("vil", "ir069", "ir107"))
    )
    groups = {
        name: _module_group(model, name)
        for name in (
            "global_prior",
            "global_posterior",
            "loading_prior",
            "loading_posterior",
            "local_mean",
            "local_logvar",
            "decoder_mean",
            "decoder_logvar",
        )
        if (
            name not in {"global_prior", "global_posterior",
                         "loading_prior", "loading_posterior"}
            or use_global
        )
    }
    forecast_losses = []
    regional_losses = []
    group_stats: dict[str, dict[str, list[Any]]] = {
        name: {
            "forecast_grad_norm": [],
            "regional_grad_norm": [],
            "cosine": [],
        }
        for name in groups
    }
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
        forecast_terms = []
        for _ in range(1 if use_a2 else int(args.mc_samples)):
            out = model(
                **{
                    m: batch[f"{m}_input"]
                    for m in input_modalities
                },
                reconstruct=False,
            )
            means = out["pred_mean"].float()
            logvars = clamp_logvar(out["pred_logvar"].float())
            component_means.append(means)
            component_logvars.append(logvars)
            forecast_terms.append(
                masked_gaussian_nll(
                    means, logvars, target, target_mask
                )
            )
        forecast_loss = torch.stack(forecast_terms).mean()
        region_terms = []
        for scale in args.scales:
            moments = regional_gaussian_mixture_moments(
                torch.stack(component_means, dim=0),
                torch.stack(component_logvars, dim=0),
                target_mask,
                int(scale),
                return_components=True,
            )
            target_region, _ = regional_mean(
                target, target_mask, int(scale)
            )
            if use_a2:
                loss = gaussian_mixture_crps(
                    target_region,
                    moments["component_means"],
                    moments["component_vars"],
                )
            else:
                loss = gaussian_mixture_crps_u_statistic(
                    target_region,
                    moments["component_means"],
                    moments["component_vars"],
                )
            region_terms.append(loss.mean())
        region_loss = torch.stack(region_terms).mean()
        forecast_losses.append(forecast_loss.detach())
        regional_losses.append(region_loss.detach())
        # Compute gradients for each loss on the same forward graph.
        for group_name, params in groups.items():
            flat_f = _flat_grad(
                forecast_loss, params, retain_graph=True
            )
            flat_r = _flat_grad(
                region_loss, params, retain_graph=True
            )
            norm_f = float(flat_f.norm().item())
            norm_r = float(flat_r.norm().item())
            cosine = (
                float(
                    torch.nn.functional.cosine_similarity(
                        flat_f, flat_r, dim=0
                    ).item()
                )
                if norm_f > 0 and norm_r > 0
                else None
            )
            group_stats[group_name][
                "forecast_grad_norm"
            ].append(norm_f)
            group_stats[group_name][
                "regional_grad_norm"
            ].append(norm_r)
            group_stats[group_name]["cosine"].append(
                cosine
            )
        # Avoid duplicate graph retention beyond these two loss checks.
        for param in model.parameters():
            param.grad = None

    # This loop is intentionally simple; retain_graph is safe because only
    # two autograd.grad calls are made per group before the next graph.
    summary = {
        "checkpoint": str(args.checkpoint),
        "mc_samples": 1 if use_a2 else int(args.mc_samples),
        "max_windows": len(dataset),
        "scales": list(args.scales),
        "forecast_nll_mean": float(
            torch.stack(forecast_losses).mean().detach().cpu()
        ),
        "regional_loss_mean": float(
            torch.stack(regional_losses).mean().detach().cpu()
        ),
        "groups": {
            name: {
                "forecast_grad_norm": (
                    sum(values["forecast_grad_norm"])
                    / len(values["forecast_grad_norm"])
                ),
                "regional_grad_norm": (
                    sum(values["regional_grad_norm"])
                    / len(values["regional_grad_norm"])
                ),
                "cosine": values["cosine"],
            }
            for name, values in group_stats.items()
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(summary, open(out, "w", encoding="utf-8"), indent=2)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
