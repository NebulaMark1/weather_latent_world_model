#!/usr/bin/env python
"""Measure steady-state optimizer step time with random model inputs."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sevir_hwlm.config import load_config  # noqa: E402
from sevir_hwlm.losses.gaussian_nll import masked_gaussian_nll  # noqa: E402
from sevir_hwlm.losses.masked import forecast_deterministic_loss  # noqa: E402
from sevir_hwlm.models.world_model import build_world_model  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/deterministic.yaml")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required; run this inside a Slurm GPU allocation")
    cfg = load_config(args.config)
    local_gaussian = bool(cfg["model"].get("use_local_gaussian", False))
    use_global = bool(cfg["model"].get("use_global_gaussian", False))
    if use_global and not local_gaussian:
        raise SystemExit("global Gaussian requires local Gaussian")
    device = torch.device("cuda")
    model = build_world_model(cfg).to(device)
    model.train()
    torch.manual_seed(int(cfg.get("seed", 0)))

    training = cfg["training"]
    use_amp = not args.no_amp and bool(training.get("amp", True))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training.get("learning_rate", 1e-4)),
        weight_decay=float(training.get("weight_decay", 0.0)),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    modalities = tuple(
        cfg["data"].get("input_modalities", ("vil", "ir069", "ir107"))
    )
    b = args.batch_size
    s = args.size
    inputs = {
        modality: torch.randn(b, 1, 13, s, s, device=device)
        for modality in modalities
    }
    target = torch.rand(b, 1, 12, s, s, device=device)
    target_mask = torch.ones(b, 1, 12, s, s, dtype=torch.bool, device=device)
    input_mask = torch.ones(b, 1, 13, s, s, dtype=torch.bool, device=device)
    lambda_recon = float(training.get("lambda_recon", 0.0))
    kl_beta = float(training.get("kl_beta_max", 0.0))
    kl_reduction = str(training.get("kl_reduction", "mean"))
    target_t = target.permute(0, 2, 1, 3, 4)
    target_mask_t = target_mask.permute(0, 2, 1, 3, 4)
    vil_t = inputs["vil"].permute(0, 2, 1, 3, 4)
    input_mask_t = input_mask.permute(0, 2, 1, 3, 4)

    def step() -> torch.Tensor:
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            out = model(**inputs)
            if local_gaussian:
                total = masked_gaussian_nll(
                    out["pred_mean"], out["pred_logvar"], target_t, target_mask_t
                )
                if model.reconstruction:
                    recon = masked_gaussian_nll(
                        out["recon_mean"], out["recon_logvar"], vil_t, input_mask_t
                    )
                    total = total + lambda_recon * recon
            else:
                total = forecast_deterministic_loss(
                    out["pred_mean"], target_t, target_mask_t
                )["total"]
                if model.reconstruction:
                    recon = forecast_deterministic_loss(
                        out["recon_mean"], vil_t, input_mask_t
                    )["total"]
                    total = total + lambda_recon * recon
            if local_gaussian and "kl_local_per_step" in out:
                if "kl_global_per_step" in out:
                    kl_step = (
                        out["kl_total_per_dim"]
                        if kl_reduction == "mean"
                        else out["kl_total_per_step"]
                    )
                else:
                    kl_step = (
                        out["kl_local_per_dim"]
                        if kl_reduction == "mean"
                        else out["kl_local_per_step"]
                    )
                total = total + kl_beta * kl_step.mean()
        if use_amp:
            scaler.scale(total).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        return total

    for _ in range(args.warmup):
        step()
        torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(args.repeats):
        start = time.perf_counter()
        loss = step()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    peak = torch.cuda.max_memory_allocated() / 1e9
    print(
        f"local={local_gaussian} global={use_global} batch={b} size={s} "
        f"warmup={args.warmup} "
        f"repeats={args.repeats} avg={sum(times) / len(times):.3f}s "
        f"min={min(times):.3f}s max={max(times):.3f}s "
        f"peak_alloc={peak:.2f}GB last_loss={float(loss.item()):.5f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
