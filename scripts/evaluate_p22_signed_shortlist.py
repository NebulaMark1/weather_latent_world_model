#!/usr/bin/env python
"""Evaluate signed r8/r32/r64 CRPS for a predeclared P2.2 shortlist."""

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
from sevir_hwlm.evaluation.spatial_correlation import (  # noqa: E402
    FiniteGaussianField,
)
from sevir_hwlm.evaluation.spatial_projection import (  # noqa: E402
    projection_variance_terms,
)
from sevir_hwlm.metrics.probabilistic import (  # noqa: E402
    gaussian_mixture_crps,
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest-csv", required=True)
    parser.add_argument("--candidates-json", required=True)
    parser.add_argument("--scales", nargs="+", type=int, default=[8, 32, 64])
    parser.add_argument("--mc-samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-per-event", required=True)
    args = parser.parse_args()
    t0 = time.time()

    checkpoint = load_torch_state(args.checkpoint)
    cfg = checkpoint["config"]
    if cfg["model"].get("use_a2_gaussian", False):
        raise SystemExit("P2.2 signed shortlist targets latent models")
    if not cfg["model"].get("use_local_gaussian", False):
        raise SystemExit("checkpoint has no local Gaussian latents")
    payload = json.loads(
        Path(args.candidates_json).read_text(encoding="utf-8")
    )
    candidates = payload["candidates"]
    configs = [
        SpatialNoiseConfig.from_dict(candidate["weights"])
        for candidate in candidates
    ]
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
    n_candidates = len(configs)
    per_event_signed: list[list[list[float]]] = []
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
            event_ids.append(str(batch["event_id"][0]))
            event_signed = [
                [] for _ in range(n_candidates)
            ]
            for projection in SIGNED_PROJECTIONS:
                for scale in scales:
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
                        for candidate_index in range(n_candidates):
                            event_signed[candidate_index].append(
                                float("nan")
                            )
                        continue
                    v0 = terms["v0"]
                    v1_global = terms["v1_global"]
                    v1_finite = terms["v1_finite"]
                    for candidate_index, (config, finite_terms) in enumerate(
                        config_terms
                    ):
                        component_vars = (
                            float(config.independent) * v0
                            + float(config.global_shared) * v1_global
                        )
                        for length_idx, weight in finite_terms:
                            component_vars = (
                                component_vars
                                + weight * v1_finite[length_idx]
                            )
                        crps = gaussian_mixture_crps(
                            target_proj,
                            comp_proj,
                            component_vars,
                        )
                        event_signed[candidate_index].append(
                            float(
                                (crps * valid).sum().item()
                                / total_valid
                            )
                        )
            per_event_signed.append(event_signed)
    signed_array = np.asarray(per_event_signed, dtype=np.float64)
    # shape: [n_windows, n_candidates, n_items]
    per_event_s = signed_array.mean(axis=2).T
    candidate_rows = []
    for index, candidate in enumerate(candidates):
        candidate_rows.append(
            {
                "family": candidate["family"],
                "name": candidate["name"],
                "weights": json.dumps(candidate["weights"]),
                "n_windows": len(event_ids),
                "mean_signed_crps": float(per_event_s[index].mean()),
            }
        )
    table = pd.DataFrame(candidate_rows).sort_values(
        "mean_signed_crps"
    )
    table.to_csv(args.out_csv, index=False)
    np.savez(
        args.out_per_event,
        event_ids=np.asarray(event_ids),
        scales=np.asarray(scales),
        projections=np.asarray(SIGNED_PROJECTIONS),
        candidate_names=np.asarray([row["name"] for row in candidates]),
        per_event_signed_crps=signed_array,
        per_event_signed_composite=per_event_s,
    )
    out_payload = {
        "checkpoint": str(args.checkpoint),
        "manifest_csv": str(args.manifest_csv),
        "n_windows": len(event_ids),
        "n_candidates": n_candidates,
        "scales": scales,
        "projections": list(SIGNED_PROJECTIONS),
        "elapsed_sec": time.time() - t0,
        "peak_cuda_memory_mb": (
            torch.cuda.max_memory_allocated(device) / 1e6
            if device.type == "cuda"
            else 0.0
        ),
    }
    Path(args.out_json).write_text(
        json.dumps(out_payload, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(out_payload, indent=2))


if __name__ == "__main__":
    main()
