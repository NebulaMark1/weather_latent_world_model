#!/usr/bin/env python
"""Overfit a handful of windows (plan Test F) without a validation split."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sevir_hwlm.config import load_config  # noqa: E402
from sevir_hwlm.data.datamodule import collate_batch, create_dataset  # noqa: E402
from sevir_hwlm.losses.gaussian_nll import masked_gaussian_nll  # noqa: E402
from sevir_hwlm.losses.masked import (  # noqa: E402
    forecast_deterministic_loss,
    masked_mae,
    masked_mse,
)
from sevir_hwlm.models.world_model import build_world_model  # noqa: E402
from sevir_hwlm.trainers.checkpoint import atomic_torch_save  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/deterministic.yaml")
    parser.add_argument("--manifest-dir", default=None)
    parser.add_argument("--ir-stats-path", default=None)
    parser.add_argument("--windows", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument(
        "--kl-beta",
        type=float,
        default=None,
        help="fixed KL weight for local Gaussian overfit; defaults to config kl_beta_max",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--output-dir", default="outputs/overfit")
    parser.add_argument("--log-every", type=int, default=10)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.manifest_dir is not None:
        cfg["data"]["manifest_dir"] = args.manifest_dir
    if args.ir_stats_path is not None:
        cfg["data"]["ir_stats_path"] = args.ir_stats_path
    local_gaussian = bool(cfg["model"].get("use_local_gaussian", False))
    if cfg["model"].get("use_global_gaussian", False):
        raise SystemExit("overfit smoke does not support hierarchical Gaussian yet")
    if args.seed is not None:
        cfg["seed"] = args.seed
    seed = int(cfg.get("seed", 0))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    training = cfg["training"]
    base_lr = float(args.learning_rate or training.get("learning_rate", 1e-4))
    weight_decay = float(training.get("weight_decay", 0.0))
    grad_clip = float(training.get("gradient_clip", 1.0))
    mse_weight = float(training.get("mse_weight", 1.0))
    mae_weight = float(training.get("mae_weight", 1.0))
    lambda_recon = float(training.get("lambda_recon", 0.0))
    kl_beta = (
        float(args.kl_beta)
        if args.kl_beta is not None
        else float(training.get("kl_beta_max", 0.0))
    )
    kl_reduction = str(training.get("kl_reduction", "mean"))
    kl_free_nats = float(training.get("kl_free_nats", 0.0))
    use_amp = not args.no_amp and bool(training.get("amp", True)) and device.type == "cuda"
    input_modalities = tuple(
        cfg["data"].get("input_modalities", ("vil", "ir069", "ir107"))
    )

    dataset = create_dataset(
        cfg, "train", max_windows=args.windows, seed=seed
    )
    if len(dataset) == 0:
        raise SystemExit("no training windows available for overfit")
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_batch,
        generator=generator,
        persistent_workers=args.num_workers > 0,
    )
    model = build_world_model(cfg).to(device)
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=base_lr, weight_decay=weight_decay
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history: list[dict[str, float]] = []
    iterator = iter(loader)
    t0 = time.time()
    for step in range(1, args.steps + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        batch = {
            key: value.to(device, non_blocking=True)
            if torch.is_tensor(value)
            else value
            for key, value in batch.items()
        }
        target = batch["vil_target"].permute(0, 2, 1, 3, 4)
        target_mask = batch["vil_target_mask"].permute(0, 2, 1, 3, 4)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(
            device_type="cuda", dtype=torch.float16, enabled=use_amp
        ):
            out = model(**{m: batch[f"{m}_input"] for m in input_modalities})
            if local_gaussian:
                forecast_nll = masked_gaussian_nll(
                    out["pred_mean"], out["pred_logvar"], target, target_mask
                )
                forecast_mse = masked_mse(out["pred_mean"], target, target_mask)
                forecast_mae = masked_mae(out["pred_mean"], target, target_mask)
                total = forecast_nll
                recon_total = 0.0
                if model.reconstruction:
                    recon = masked_gaussian_nll(
                        out["recon_mean"],
                        out["recon_logvar"],
                        batch["vil_input"].permute(0, 2, 1, 3, 4),
                        batch["vil_input_mask"].permute(0, 2, 1, 3, 4),
                    )
                    total = total + lambda_recon * recon
                    recon_total = float(recon.item())
                kl_step = (
                    out["kl_local_per_dim"]
                    if kl_reduction == "mean"
                    else out["kl_local_per_step"]
                )
                kl_local = kl_step.mean()
                kl_used = (
                    torch.clamp(kl_step - kl_free_nats, min=0.0).mean()
                    if kl_free_nats > 0
                    else kl_local
                )
                total = total + kl_beta * kl_used
                step_metrics = {
                    "forecast_nll": forecast_nll,
                    "forecast_mse": forecast_mse,
                    "forecast_mae": forecast_mae,
                    "recon_total": recon_total,
                    "kl_local": kl_local,
                    "kl_local_sum": out["kl_local_per_step"].mean(),
                    "kl_local_per_dim": out["kl_local_per_dim"].mean(),
                    "kl_used": kl_used,
                    "kl_beta": kl_beta,
                }
            else:
                forecast = forecast_deterministic_loss(
                    out["pred_mean"],
                    target,
                    target_mask,
                    mse_weight=mse_weight,
                    mae_weight=mae_weight,
                )
                total = forecast["total"]
                recon_total = 0.0
                if model.reconstruction:
                    recon = forecast_deterministic_loss(
                        out["recon_mean"],
                        batch["vil_input"].permute(0, 2, 1, 3, 4),
                        batch["vil_input_mask"].permute(0, 2, 1, 3, 4),
                        mse_weight=mse_weight,
                        mae_weight=mae_weight,
                    )
                    total = total + lambda_recon * recon["total"]
                    recon_total = float(recon["total"].item())
                step_metrics = {
                    "forecast_mse": forecast["mse"],
                    "forecast_mae": forecast["mae"],
                    "recon_total": recon_total,
                }
        if use_amp:
            scaler.scale(total).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        record = {
            "step": step,
            "total": float(total.item()),
            **{
                key: float(value) if torch.is_tensor(value) else value
                for key, value in step_metrics.items()
            },
            "lr": base_lr,
            "elapsed_sec": time.time() - t0,
        }
        history.append(record)
        if args.log_every > 0 and (step == 1 or step % args.log_every == 0 or step == args.steps):
            print(
                f"step {step}/{args.steps} total={record['total']:.5f} "
                f"forecast_mse={record['forecast_mse']:.5f} "
                f"forecast_mae={record['forecast_mae']:.5f} "
                f"recon={record['recon_total']:.5f}"
                + (
                    f" kl={record['kl_local']:.5f} "
                    f"forecast_nll={record['forecast_nll']:.5f}"
                    if "kl_local" in record
                    else ""
                ),
                flush=True,
            )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_torch_save(
        {
            "model": model.state_dict(),
            "config": cfg,
            "windows": len(dataset),
            "steps": args.steps,
            "history": history,
            "device": str(device),
        },
        out_dir / "overfit.pt",
    )
    with open(out_dir / "overfit_metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "windows": len(dataset),
                "batch_size": args.batch_size,
                "steps": args.steps,
                "seed": seed,
                "first": history[0],
                "last": history[-1],
                "history": history,
            },
            f,
            indent=2,
        )
    n_avg = max(1, min(5, len(history) // 2))
    first = sum(r["total"] for r in history[:n_avg]) / n_avg
    last = sum(r["total"] for r in history[-n_avg:]) / n_avg
    print(
        f"windows={len(dataset)} steps={args.steps} first_loss~={first:.5f} "
        f"last_loss~={last:.5f} saved={out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
