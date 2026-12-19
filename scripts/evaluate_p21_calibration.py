#!/usr/bin/env python
"""P2.1 finite-kernel / global-shared calibration selection."""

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


def _candidate_name(
    family: str,
    rho: float,
    length: float | None,
) -> str:
    if family == "independent":
        return "independent_rho0"
    if family == "global_shared":
        return f"global_rho={rho:g}"
    return f"finite_length={length:g}_rho={rho:g}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest-csv", required=True)
    parser.add_argument("--scales", nargs="+", type=int, default=[8, 32, 64])
    parser.add_argument(
        "--finite-rhos",
        nargs="+",
        type=float,
        default=[0.1, 0.25, 0.5, 0.75, 1.0],
    )
    parser.add_argument(
        "--lengths",
        nargs="+",
        type=float,
        default=[4, 8, 16, 32, 64, 128],
    )
    parser.add_argument(
        "--global-rhos",
        nargs="+",
        type=float,
        default=[
            0.05,
            0.1,
            0.15,
            0.2,
            0.25,
            0.3,
            0.35,
            0.4,
            0.45,
            0.5,
            0.55,
            0.6,
            0.65,
            0.7,
            0.75,
            0.8,
            0.85,
            0.9,
            0.95,
            1.0,
        ],
    )
    parser.add_argument("--mc-samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--n-bootstrap", type=int, default=5000)
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-per-event", required=True)
    args = parser.parse_args()
    t0 = time.time()

    checkpoint = load_torch_state(args.checkpoint)
    cfg = checkpoint["config"]
    model_cfg = cfg["model"]
    if model_cfg.get("use_a2_gaussian", False):
        raise SystemExit("P2.1 calibration targets stochastic latent models")
    if not model_cfg.get("use_local_gaussian", False):
        raise SystemExit("checkpoint has no local Gaussian latents")
    scales = [int(scale) for scale in args.scales]
    lengths = [float(length) for length in args.lengths]
    finite_rhos = [float(rho) for rho in args.finite_rhos]
    global_rhos = [float(rho) for rho in args.global_rhos]
    for values in (finite_rhos, global_rhos):
        if any(not 0.0 <= value <= 1.0 for value in values):
            raise SystemExit("rhos must be in [0, 1]")
    if any(length <= 0 for length in lengths):
        raise SystemExit("correlation lengths must be positive")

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
        model_kwargs = {"sample_global": True, "sample_local": True}
    else:
        model_kwargs = {"sample_local": True}

    fields = [
        FiniteGaussianField(
            height=384,
            width=384,
            correlation_length=length,
            device=device,
            dtype=torch.float32,
        )
        for length in lengths
    ]
    candidates: list[dict[str, object]] = [
        {
            "family": "independent",
            "name": "independent_rho0",
            "rho": 0.0,
            "correlation_length": None,
        }
    ]
    for rho in global_rhos:
        candidates.append(
            {
                "family": "global_shared",
                "name": _candidate_name("global_shared", rho, None),
                "rho": float(rho),
                "correlation_length": None,
            }
        )
    for length in lengths:
        for rho in finite_rhos:
            candidates.append(
                {
                    "family": "finite",
                    "name": _candidate_name("finite", rho, length),
                    "rho": float(rho),
                    "correlation_length": float(length),
                }
            )
    n_candidates = len(candidates)
    n_scales = len(scales)
    n_windows = 0
    per_event_crps: list[list[list[float]]] = []
    per_event_pvar: list[list[list[float]]] = []
    event_ids: list[str] = []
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
            event_id = str(batch["event_id"][0])
            event_ids.append(event_id)
            crps_event = [[0.0] * n_candidates for _ in range(n_scales)]
            pvar_event = [[0.0] * n_candidates for _ in range(n_scales)]
            mask_expanded = target_mask.unsqueeze(0).expand_as(
                component_means
            )
            for scale_index, scale in enumerate(scales):
                target_region, counts = regional_mean(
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
                valid = terms["valid"]
                total_valid = int(valid.sum().item())
                if total_valid == 0:
                    continue
                v0 = terms["v0"]
                v1_global = terms["v1_global"]
                v1_finite = terms["v1_finite"]
                for candidate_index, candidate in enumerate(candidates):
                    rho = float(candidate["rho"])
                    family = str(candidate["family"])
                    if family == "independent":
                        component_vars = v0
                    elif family == "global_shared":
                        component_vars = (1.0 - rho) * v0 + rho * v1_global
                    else:
                        length_index = next(
                            index
                            for index, length in enumerate(lengths)
                            if float(length)
                            == float(candidate["correlation_length"])
                        )
                        component_vars = (
                            (1.0 - rho) * v0
                            + rho * v1_finite[length_index]
                        )
                    crps = gaussian_mixture_crps(
                        target_region,
                        component_region_means,
                        component_vars,
                    )
                    pvar = (
                        component_vars.mean(dim=0)
                        + component_region_means.var(
                            dim=0, unbiased=False
                        )
                    )
                    crps_event[scale_index][candidate_index] = float(
                        (crps * valid).sum().item() / total_valid
                    )
                    pvar_event[scale_index][candidate_index] = float(
                        (pvar * valid).sum().item() / total_valid
                    )
            per_event_crps.append(crps_event)
            per_event_pvar.append(pvar_event)
            n_windows += 1

    crps_array = np.asarray(per_event_crps, dtype=np.float64)
    pvar_array = np.asarray(per_event_pvar, dtype=np.float64)
    # shape: [n_windows, n_scales, n_candidates]
    per_event_s = crps_array.mean(axis=1).T
    scale_means = crps_array.mean(axis=0).T
    pvar_means = pvar_array.mean(axis=0).T
    rows = []
    for index, candidate in enumerate(candidates):
        row = {
            "family": candidate["family"],
            "name": candidate["name"],
            "rho": candidate["rho"],
            "correlation_length": candidate["correlation_length"],
            "n_windows": n_windows,
            "mean_analytic_crps": float(per_event_s[index].mean()),
        }
        for scale_index, scale in enumerate(scales):
            row[f"analytic_crps_r{scale}"] = float(
                scale_means[index, scale_index]
            )
            row[f"predictive_variance_r{scale}"] = float(
                pvar_means[index, scale_index]
            )
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(args.out_csv, index=False)

    def best(family: str) -> dict[str, object]:
        subset = table[table.family == family]
        if subset.empty:
            return {}
        record = subset.loc[subset["mean_analytic_crps"].idxmin()]
        return record.to_dict()

    rng = np.random.default_rng(seed)
    bootstrap_indices = rng.integers(
        0,
        n_windows,
        size=(args.n_bootstrap, n_windows),
    )
    selected_counts = np.zeros(n_candidates, dtype=np.int64)
    for sample in range(args.n_bootstrap):
        indices = bootstrap_indices[sample]
        candidate_means = per_event_s[:, indices].mean(axis=1)
        selected_counts[int(np.argmin(candidate_means))] += 1
    stability = [
        {
            "rank": int(rank + 1),
            "name": candidates[index]["name"],
            "family": candidates[index]["family"],
            "rho": candidates[index]["rho"],
            "correlation_length": candidates[index]["correlation_length"],
            "selection_frequency": float(selected_counts[index])
            / float(args.n_bootstrap),
        }
        for rank, index in enumerate(
            np.argsort(selected_counts)[::-1][:20]
        )
    ]
    payload = {
        "selection_criterion": (
            "minimum equal-weight mean of event-mean analytic regional "
            f"CRPS over scales {scales}, averaged over calibration events"
        ),
        "checkpoint": str(args.checkpoint),
        "manifest_csv": str(args.manifest_csv),
        "n_windows": n_windows,
        "scales": scales,
        "finite_rhos": finite_rhos,
        "lengths": lengths,
        "global_rhos": global_rhos,
        "selected_independent": best("independent"),
        "selected_global_shared": best("global_shared"),
        "selected_finite": best("finite"),
        "bootstrap_selection_stability": stability,
        "elapsed_sec": time.time() - t0,
        "peak_cuda_memory_mb": (
            torch.cuda.max_memory_allocated(device) / 1e6
            if device.type == "cuda"
            else 0.0
        ),
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    np.savez(
        args.out_per_event,
        event_ids=np.asarray(event_ids),
        scales=np.asarray(scales),
        candidate_names=np.asarray([c["name"] for c in candidates]),
        per_event_crps=crps_array,
        per_event_predictive_variance=pvar_array,
    )
    print(json.dumps({
        "n_windows": n_windows,
        "selected_independent": payload["selected_independent"],
        "selected_global_shared": payload["selected_global_shared"],
        "selected_finite": payload["selected_finite"],
    }, indent=2))


if __name__ == "__main__":
    main()
