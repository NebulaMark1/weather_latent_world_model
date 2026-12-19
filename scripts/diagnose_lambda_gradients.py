#!/usr/bin/env python
"""Per-event gradient diagnostics for forecast NLL vs Trainer regional loss."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sevir_hwlm.data.datamodule import collate_batch, create_dataset  # noqa: E402
from sevir_hwlm.losses.gaussian_nll import masked_gaussian_nll  # noqa: E402
from sevir_hwlm.models.gaussian import clamp_logvar  # noqa: E402
from sevir_hwlm.models.world_model import build_world_model  # noqa: E402
from sevir_hwlm.trainers.checkpoint import load_torch_state  # noqa: E402
from sevir_hwlm.trainers.trainer import WorldModelTrainer  # noqa: E402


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
        modules = [getattr(model.decoder, "logvar_head", None)]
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
    return torch.cat(flat) if flat else torch.zeros(1)


class _RegionalLossProxy:
    """Only the attributes used by WorldModelTrainer._regional_loss."""

    def __init__(self, cfg: dict[str, Any], *, use_a2: bool) -> None:
        training = cfg["training"]
        self.use_a2_gaussian = bool(use_a2)
        self.region_loss_scales = [
            int(value)
            for value in training.get(
                "region_loss_scales", [8, 32, 64]
            )
        ]
        self.region_loss_weights = [
            float(value)
            for value in training.get(
                "region_loss_weights",
                [1.0 for _ in self.region_loss_scales],
            )
        ]
        self.region_loss_type = str(
            training.get("regional_crps_type", "u_statistic")
        )


def _summarize(values: list[float]) -> dict[str, float | int | None]:
    finite = [value for value in values if value is not None and
              np.isfinite(value)]
    if not finite:
        return {
            "n": 0,
            "median": None,
            "q25": None,
            "q75": None,
            "mean": None,
            "min": None,
            "max": None,
            "negative_fraction": None,
        }
    arr = np.asarray(finite, dtype=float)
    return {
        "n": int(len(arr)),
        "median": float(np.median(arr)),
        "q25": float(np.percentile(arr, 25)),
        "q75": float(np.percentile(arr, 75)),
        "mean": float(arr.mean()),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "negative_fraction": float((arr < 0).mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest-csv", default=None)
    parser.add_argument("--max-events", type=int, default=16)
    parser.add_argument("--mc-samples", type=int, default=2)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--event-csv", required=True)
    parser.add_argument("--summary-json", required=True)
    args = parser.parse_args()

    checkpoint = load_torch_state(args.checkpoint)
    cfg = checkpoint["config"]
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = build_world_model(cfg).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    use_a2 = bool(cfg["model"].get("use_a2_gaussian", False))
    use_global = bool(cfg["model"].get("use_global_gaussian", False))
    torch.manual_seed(int(args.seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(args.seed))
    dataset = create_dataset(
        cfg,
        "val",
        max_windows=args.max_events,
        manifest_path=args.manifest_csv,
        seed=int(args.seed),
    )
    unique_events = {
        str(value)
        for value in getattr(dataset, "manifest", pd.DataFrame())[
            "event_id"
        ].astype(str).tolist()
    } if hasattr(dataset, "manifest") else set()
    if len(unique_events) < args.max_events:
        raise SystemExit(
            f"need at least {args.max_events} distinct events, got "
            f"{len(unique_events)}"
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
    groups = {}
    for name in (
            "global_prior",
            "global_posterior",
            "loading_prior",
            "loading_posterior",
            "local_mean",
            "local_logvar",
            "decoder_mean",
            "decoder_logvar",
        ):
        if (
            name not in {"global_prior", "global_posterior",
                         "loading_prior", "loading_posterior"}
            or use_global
        ):
            params = _module_group(model, name)
            if params:
                groups[name] = params
    proxy = _RegionalLossProxy(cfg, use_a2=use_a2)
    rows = []
    event_values: dict[str, dict[str, list[Any]]] = {
        name: {
            "ratio": [],
            "cosine": [],
            "forecast_norm": [],
            "regional_norm": [],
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
                masked_gaussian_nll(means, logvars, target, target_mask)
            )
        forecast_loss = torch.stack(forecast_terms).mean()
        region_loss, _ = WorldModelTrainer._regional_loss(
            proxy,
            [
                {
                    "pred_mean": means,
                    "pred_logvar": logvars,
                }
                for means, logvars in zip(
                    component_means, component_logvars
                )
            ],
            batch,
        )
        event_id = str(batch["event_id"][0])
        window_id = str(batch["window_id"][0])
        for name, params in groups.items():
            flat_f = _flat_grad(
                forecast_loss, params, retain_graph=True
            )
            flat_r = _flat_grad(region_loss, params, retain_graph=True)
            norm_f = float(flat_f.norm().item())
            norm_r = float(flat_r.norm().item())
            ratio = norm_r / norm_f if norm_f > 0 else None
            cosine = (
                float(
                    torch.nn.functional.cosine_similarity(
                        flat_f, flat_r, dim=0
                    ).item()
                )
                if norm_f > 0 and norm_r > 0
                else None
            )
            rows.append(
                {
                    "event_id": event_id,
                    "window_id": window_id,
                    "group": name,
                    "forecast_grad_norm": norm_f,
                    "regional_grad_norm": norm_r,
                    "grad_ratio": ratio,
                    "cosine": cosine,
                    "forecast_nll": float(
                        forecast_loss.detach().item()
                    ),
                    "regional_loss": float(
                        region_loss.detach().item()
                    ),
                }
            )
            event_values[name]["ratio"].append(ratio)
            event_values[name]["cosine"].append(cosine)
            event_values[name]["forecast_norm"].append(norm_f)
            event_values[name]["regional_norm"].append(norm_r)
        for param in model.parameters():
            param.grad = None

    event_csv = Path(args.event_csv)
    event_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(event_csv, index=False)
    summary = {
        "checkpoint": str(args.checkpoint),
        "config": {
            "scales": proxy.region_loss_scales,
            "weights": proxy.region_loss_weights,
            "regional_crps_type": proxy.region_loss_type,
            "mc_samples": 1 if use_a2 else int(args.mc_samples),
            "max_events": int(args.max_events),
            "manifest_csv": args.manifest_csv,
            "use_a2": use_a2,
        },
        "n_events": len(unique_events),
        "groups": {
            name: {
                "ratio": _summarize(values["ratio"]),
                "cosine": _summarize(values["cosine"]),
                "forecast_grad_norm": _summarize(
                    values["forecast_norm"]
                ),
                "regional_grad_norm": _summarize(
                    values["regional_norm"]
                ),
            }
            for name, values in event_values.items()
        },
    }
    summary_path = Path(args.summary_json)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {event_csv} ({len(rows)} rows)")
    print(f"wrote {summary_path}")


if __name__ == "__main__":
    main()
