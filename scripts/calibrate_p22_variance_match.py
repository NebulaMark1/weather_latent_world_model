#!/usr/bin/env python
"""Find per-scale global rho matching P2.1 Spatial regional-mean variance."""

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
from sevir_hwlm.evaluation.multiscale_noise import (  # noqa: E402
    SpatialNoiseConfig,
)
from sevir_hwlm.evaluation.spatial_correlation import (  # noqa: E402
    FiniteGaussianField,
)
from sevir_hwlm.evaluation.spatial_projection import (  # noqa: E402
    projection_variance_terms,
)
from sevir_hwlm.evaluation.variance_matching import (  # noqa: E402
    masked_mean,
    matched_global_rho,
    mixture_component_moments,
)
from sevir_hwlm.metrics.probabilistic import regional_mean  # noqa: E402
from sevir_hwlm.models.gaussian import clamp_logvar  # noqa: E402
from sevir_hwlm.models.world_model import build_world_model  # noqa: E402
from sevir_hwlm.trainers.checkpoint import load_torch_state  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest-csv", required=True)
    parser.add_argument(
        "--spatial-config-json",
        required=True,
        help="P2.1 Spatial noise config to match (e.g. l16 rho=0.5)",
    )
    parser.add_argument(
        "--scales",
        nargs="+",
        type=int,
        default=[8, 16, 32, 64, 128],
    )
    parser.add_argument("--mc-samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument(
        "--assert-rho-min",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--assert-rho-max",
        type=float,
        default=0.5,
    )
    args = parser.parse_args()

    checkpoint = load_torch_state(args.checkpoint)
    cfg = checkpoint["config"]
    if not cfg["model"].get("use_local_gaussian", False):
        raise SystemExit("variance matching requires local Gaussian latents")
    spatial_config = SpatialNoiseConfig.from_json_file(
        args.spatial_config_json
    )
    lengths = sorted(spatial_config.lengths)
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
    finite_terms = [
        (length_index[float(length)], float(weight))
        for length, weight in spatial_config.finite
    ]
    scales = [int(scale) for scale in args.scales]
    event_values = []
    component_sum_max_error = 0.0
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
            mask_expanded = target_mask.unsqueeze(0).expand_as(
                component_means
            )
            values = []
            for scale in scales:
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
                    values.append(
                        {
                            "v0": float("nan"),
                            "v1_global": float("nan"),
                            "v1_spatial": float("nan"),
                            "latent": float("nan"),
                            "spatial_pvar": float("nan"),
                        }
                    )
                    continue
                latent_var = component_region_means.var(
                    dim=0, unbiased=False
                )
                moments = mixture_component_moments(
                    terms, spatial_config, latent_var, valid
                )
                decoder_error = abs(
                    float(moments["decoder_masked"])
                    - float(
                        float(spatial_config.independent)
                        * masked_mean(
                            terms["v0"].mean(dim=0), valid
                        )
                        + float(spatial_config.global_shared)
                        * masked_mean(
                            terms["v1_global"].mean(dim=0), valid
                        )
                        + sum(
                            float(weight)
                            * masked_mean(
                                terms["v1_finite"][length_idx].mean(
                                    dim=0
                                ),
                                valid,
                            )
                            for length_idx, weight in finite_terms
                        )
                    )
                )
                sum_error = abs(
                    float(moments["total_masked"])
                    - float(moments["decoder_masked"])
                    - float(moments["latent_masked"])
                )
                component_sum_max_error = max(
                    component_sum_max_error,
                    decoder_error,
                    sum_error,
                )
                if decoder_error > 1e-7 or sum_error > 1e-7:
                    raise AssertionError(
                        "decoder components do not sum to total "
                        f"variance at scale {scale}: "
                        f"decoder_error={decoder_error}, "
                        f"sum_error={sum_error}"
                    )
                values.append(
                    {
                        "v0": float(
                            masked_mean(
                                terms["v0"].mean(dim=0), valid
                            ).item()
                        ),
                        "v1_global": float(
                            masked_mean(
                                terms["v1_global"].mean(dim=0),
                                valid,
                            ).item()
                        ),
                        "v1_spatial": float(
                            sum(
                                float(weight)
                                * masked_mean(
                                    terms["v1_finite"][length_idx].mean(
                                        dim=0
                                    ),
                                    valid,
                                )
                                for length_idx, weight in finite_terms
                            ).item()
                            if finite_terms
                            else 0.0
                        ),
                        "latent": float(moments["latent_masked"].item()),
                        "spatial_pvar": float(
                            moments["total_masked"].item()
                        ),
                    }
                )
            event_values.append(values)
    rows = []
    for scale_index, scale in enumerate(scales):
        values = [entry[scale_index] for entry in event_values]
        mean_v0 = float(
            np.nanmean([value["v0"] for value in values])
        )
        mean_v1g = float(
            np.nanmean([value["v1_global"] for value in values])
        )
        mean_v1s = float(
            np.nanmean([value["v1_spatial"] for value in values])
        )
        mean_latent = float(
            np.nanmean([value["latent"] for value in values])
        )
        mean_pvar = float(
            np.nanmean([value["spatial_pvar"] for value in values])
        )
        n_valid = int(
            np.isfinite(
                [value["spatial_pvar"] for value in values]
            ).sum()
        )
        # pvar = (1-rho)V0 + rho V1 + latent; solve for rho.
        rho_match = matched_global_rho(
            mean_v0,
            mean_v1g,
            mean_pvar,
            mean_latent,
        )
        matched_pvar = (
            (1.0 - rho_match) * mean_v0
            + rho_match * mean_v1g
            + mean_latent
        )
        if not np.allclose(
            matched_pvar,
            mean_pvar,
            rtol=1e-10,
            atol=1e-14,
        ):
            raise AssertionError(
                f"matched variance != target at scale {scale}: "
                f"{matched_pvar} vs {mean_pvar}"
            )
        if not (
            args.assert_rho_min - 1e-9
            <= rho_match
            <= args.assert_rho_max + 1e-9
        ):
            raise AssertionError(
                f"matched rho {rho_match} outside "
                f"[{args.assert_rho_min}, {args.assert_rho_max}] "
                f"at scale {scale}"
            )
        rows.append(
            {
                "scale": scale,
                "n_valid_windows": n_valid,
                "mean_v0": mean_v0,
                "mean_v1_global": mean_v1g,
                "mean_v1_spatial": mean_v1s,
                "mean_latent_variance": mean_latent,
                "mean_spatial_predictive_variance": mean_pvar,
                "matched_global_rho": rho_match,
                "matched_global_predictive_variance": matched_pvar,
                "matched_minus_target": matched_pvar - mean_pvar,
            }
        )
    table = pd.DataFrame(rows)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out_csv, index=False)
    payload = {
        "spatial_config": spatial_config.to_dict(),
        "manifest_csv": args.manifest_csv,
        "n_windows": len(event_values),
        "component_sum_max_error": component_sum_max_error,
        "assert_rho_range": [
            args.assert_rho_min,
            args.assert_rho_max,
        ],
        "mean_v0_masked": True,
        "mean_v1_global_masked": True,
        "mean_v1_spatial_masked": True,
        "mean_latent_masked": True,
        "matched_rho_by_scale": {
            str(row["scale"]): float(row["matched_global_rho"])
            for row in rows
        },
    }
    Path(args.out_json).write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
