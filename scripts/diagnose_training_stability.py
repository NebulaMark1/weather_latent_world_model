#!/usr/bin/env python
"""Extract training-curve and checkpoint stability diagnostics."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sevir_hwlm.data.datamodule import collate_batch, create_dataset
from sevir_hwlm.metrics.probabilistic import mixture_variance_decomposition
from sevir_hwlm.models.gaussian import clamp_logvar
from sevir_hwlm.models.world_model import build_world_model
from sevir_hwlm.trainers.checkpoint import load_torch_state


_GRAD_RE = re.compile(
    r"epoch\s+(\d+).*?grad=([^\s]+)"
)


def _parse_gradient_log(path: Path) -> pd.DataFrame:
    rows: dict[int, list[float]] = {}
    nonfinite: dict[int, int] = {}
    amp_skip: dict[int, int] = {}
    if path.is_file():
        for line in path.read_text(errors="replace").splitlines():
            match = _GRAD_RE.search(line)
            if not match:
                continue
            epoch = int(match.group(1))
            token = match.group(2)
            try:
                value = float(token)
            except ValueError:
                value = float("nan")
            rows.setdefault(epoch, []).append(value)
            if not math.isfinite(value):
                nonfinite[epoch] = nonfinite.get(epoch, 0) + 1
            if "amp_skip" in line:
                amp_skip[epoch] = amp_skip.get(epoch, 0) + 1
    out = []
    for epoch, values in sorted(rows.items()):
        finite = [value for value in values if math.isfinite(value)]
        out.append(
            {
                "epoch": epoch,
                "logged_grad_steps": len(values),
                "finite_grad_steps": len(finite),
                "nonfinite_grad_steps": nonfinite.get(epoch, 0),
                "amp_skip_logged": amp_skip.get(epoch, 0),
                "grad_mean": float(np.mean(finite)) if finite else None,
                "grad_min": float(np.min(finite)) if finite else None,
                "grad_max": float(np.max(finite)) if finite else None,
            }
        )
    return pd.DataFrame(out)


def _checkpoint_scan(
    checkpoint_path: Path,
    *,
    max_windows: int,
    mc_samples: int,
    device: torch.device,
    use_amp: bool,
    seed: int,
    manifest_csv: str | None,
) -> dict[str, Any]:
    checkpoint = load_torch_state(checkpoint_path)
    cfg = checkpoint["config"]
    model = build_world_model(cfg).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    model_cfg = cfg["model"]
    use_a2 = bool(model_cfg.get("use_a2_gaussian", False))
    use_global = bool(model_cfg.get("use_global_gaussian", False))
    dataset = create_dataset(
        cfg,
        "val",
        max_windows=None if manifest_csv else max_windows,
        manifest_path=manifest_csv,
        seed=seed,
    )
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_batch,
    )
    logvar_chunks: list[torch.Tensor] = []
    latent_vars: list[float] = []
    decoder_vars: list[float] = []
    total_vars: list[float] = []
    input_modalities = tuple(
        cfg["data"].get("input_modalities", ("vil", "ir069", "ir107"))
    )
    with torch.no_grad():
        for batch in loader:
            batch = {
                key: value.to(device) if torch.is_tensor(value) else value
                for key, value in batch.items()
            }
            target_mask = batch["vil_target_mask"].permute(
                0, 2, 1, 3, 4
            ).bool()
            component_means = []
            component_logvars = []
            for _ in range(1 if use_a2 else mc_samples):
                with torch.amp.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                    enabled=use_amp,
                ):
                    out = model(
                        **{
                            m: batch[f"{m}_input"]
                            for m in input_modalities
                        },
                        reconstruct=False,
                    )
                component_means.append(out["pred_mean"].float())
                component_logvars.append(
                    clamp_logvar(out["pred_logvar"].float())
                )
            means = torch.stack(component_means, dim=0)
            logvars = torch.stack(component_logvars, dim=0)
            # Subsample the pixel-grid for memory-safe quantiles.
            flat = logvars.reshape(-1)
            stride = max(1, flat.numel() // 200_000)
            logvar_chunks.append(flat[::stride].cpu())
            if use_a2:
                latent_vars.append(0.0)
                decoder_vars.append(
                    float(
                        (logvars[0].exp() * target_mask).sum().item()
                        / target_mask.sum().clamp_min(1).item()
                    )
                )
                total_vars.append(decoder_vars[-1])
            else:
                decomposition = mixture_variance_decomposition(
                    means, logvars
                )
                latent_vars.append(
                    float(
                        (
                            decomposition["latent_variance"]
                            * target_mask
                        ).sum().item()
                        / target_mask.sum().clamp_min(1).item()
                    )
                )
                decoder_vars.append(
                    float(
                        (
                            decomposition["decoder_variance"]
                            * target_mask
                        ).sum().item()
                        / target_mask.sum().clamp_min(1).item()
                    )
                )
                total_vars.append(
                    float(
                        (
                            decomposition["total_variance"]
                            * target_mask
                        ).sum().item()
                        / target_mask.sum().clamp_min(1).item()
                    )
                )
    values = torch.cat(logvar_chunks) if logvar_chunks else torch.zeros(1)
    quantiles = torch.quantile(
        values,
        torch.tensor([0.01, 0.05, 0.5, 0.95, 0.99]),
    )
    lower = float((values <= -10.0 + 1e-5).float().mean().item())
    upper = float((values >= 5.0 - 1e-5).float().mean().item())
    scaler = checkpoint.get("scaler")
    scaler_scale = None
    if isinstance(scaler, dict):
        scale = scaler.get("scale")
        if torch.is_tensor(scale):
            scaler_scale = float(scale.flatten()[0].item())
        elif isinstance(scale, (int, float)):
            scaler_scale = float(scale)
    return {
        "checkpoint": str(checkpoint_path),
        "epoch": checkpoint.get("epoch"),
        "best_epoch": checkpoint.get("best_epoch"),
        "batch_size": 1,
        "windows_scanned": len(dataset),
        "mc_samples": 1 if use_a2 else mc_samples,
        "model_type": (
            "a2_gaussian"
            if use_a2
            else "hierarchical_gaussian"
            if use_global
            else "local_gaussian"
        ),
        "pred_logvar_quantiles": {
            "q01": float(quantiles[0]),
            "q05": float(quantiles[1]),
            "q50": float(quantiles[2]),
            "q95": float(quantiles[3]),
            "q99": float(quantiles[4]),
            "mean": float(values.mean()),
            "min": float(values.min()),
            "max": float(values.max()),
        },
        "pred_logvar_clamp_fraction_lower": lower,
        "pred_logvar_clamp_fraction_upper": upper,
        "latent_variance_mean": float(np.mean(latent_vars)),
        "decoder_variance_mean": float(np.mean(decoder_vars)),
        "total_variance_mean": float(np.mean(total_vars)),
        "scaler_scale": scaler_scale,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--log", default=None)
    parser.add_argument("--out-prefix", required=True)
    parser.add_argument("--metrics-csv", default=None)
    parser.add_argument("--gradient-csv", default=None)
    parser.add_argument("--checkpoint-json", default=None)
    parser.add_argument("--checkpoints", nargs="+", default=[])
    parser.add_argument("--max-windows", type=int, default=8)
    parser.add_argument("--mc-samples", type=int, default=4)
    parser.add_argument("--device", default=None)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--manifest-csv", default=None)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    metrics_path = Path(args.metrics_csv) if args.metrics_csv else run_dir / "metrics.jsonl"
    rows = [json.loads(line) for line in metrics_path.read_text().splitlines() if line.strip()]
    wanted = [
        "epoch",
        "global_step",
        "optimizer_updates_epoch",
        "batches_read_epoch",
        "batches_read_total",
        "skipped_optimizer_steps_epoch",
        "skipped_optimizer_steps_total",
        "nonfinite_grad_steps_epoch",
        "grad_norm_finite_mean",
        "scaler_scale",
        "lr",
        "kl_beta",
        "train_forecast_nll",
        "train_recon_nll",
        "train_forecast_mse",
        "train_forecast_mae",
        "train_recon_total",
        "train_region_loss",
        "train_region_loss_r8",
        "train_region_loss_r32",
        "train_region_loss_r64",
        "train_kl_global",
        "train_kl_local",
        "train_kl_total",
        "val_forecast_nll",
        "val_forecast_mse",
        "val_forecast_mae",
        "val_forecast_crps",
        "val_forecast_latent_variance",
        "val_forecast_decoder_variance",
        "val_forecast_total_variance",
        "val_kl_global",
        "val_kl_local",
        "val_kl_total",
        "best_metric",
        "best_epoch",
        "improved",
        "epochs_without_improvement",
    ]
    metrics_rows = [
        {key: row.get(key) for key in wanted} for row in rows
    ]
    metrics_df = pd.DataFrame(metrics_rows)
    if args.metrics_csv is None:
        metrics_df.to_csv(out_prefix.with_suffix(".metrics.csv"), index=False)
    log_path = Path(args.log) if args.log else run_dir / "train.log"
    gradient_df = _parse_gradient_log(log_path)
    if args.gradient_csv is None and not gradient_df.empty:
        gradient_df.to_csv(out_prefix.with_suffix(".gradients.csv"), index=False)

    checkpoint_records = []
    if args.checkpoints:
        device = torch.device(
            args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        use_amp = bool(args.amp) and device.type == "cuda"
        for checkpoint in args.checkpoints:
            checkpoint_records.append(
                _checkpoint_scan(
                    Path(checkpoint),
                    max_windows=args.max_windows,
                    mc_samples=args.mc_samples,
                    device=device,
                    use_amp=use_amp,
                    seed=args.seed,
                    manifest_csv=args.manifest_csv,
                )
            )
    summary = {
        "run_dir": str(run_dir),
        "metrics_path": str(metrics_path),
        "log_path": str(log_path),
        "n_epochs": len(rows),
        "best_epoch": rows[-1].get("best_epoch") if rows else None,
        "best_metric": rows[-1].get("best_metric") if rows else None,
        "gradient_log": gradient_df.to_dict(orient="records"),
        "checkpoints": checkpoint_records,
    }
    out_prefix.with_suffix(".json").write_text(
        json.dumps(summary, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {out_prefix.with_suffix('.metrics.csv')}")
    if not gradient_df.empty:
        print(f"wrote {out_prefix.with_suffix('.gradients.csv')}")
    print(f"wrote {out_prefix.with_suffix('.json')}")


if __name__ == "__main__":
    main()
