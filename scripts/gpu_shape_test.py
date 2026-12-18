#!/usr/bin/env python
"""Check 384x384 GPU memory/shape feasibility of the Stage A model.

Run inside a Slurm allocation, for example:
    run -g 1 -t 15m --name wlwm-shape-384 \
        ~/venv/bin/python scripts/gpu_shape_test.py --batch-sizes 1 2 4
"""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sevir_hwlm.config import load_config  # noqa: E402
from sevir_hwlm.losses.masked import forecast_deterministic_loss  # noqa: E402
from sevir_hwlm.models.world_model import build_deterministic_model  # noqa: E402


def _attempt(model, optimizer, scaler, cfg, batch_size: int, size: int, amp: bool) -> None:
    device = torch.device("cuda")
    modalities = tuple(cfg["data"].get("input_modalities", ("vil", "ir069", "ir107")))
    inputs = {
        m: torch.randn(batch_size, 1, 13, size, size, device=device)
        for m in modalities
    }
    target = torch.rand(batch_size, 1, 12, size, size, device=device)
    target_mask = torch.ones(batch_size, 1, 12, size, size, dtype=torch.bool, device=device)
    input_mask = torch.ones(batch_size, 1, 13, size, size, dtype=torch.bool, device=device)
    model.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    t0 = torch.cuda.Event(enable_timing=True)
    t1 = torch.cuda.Event(enable_timing=True)
    t0.record()
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp):
        out = model(**inputs)
        forecast = forecast_deterministic_loss(
            out["pred_mean"],
            target.permute(0, 2, 1, 3, 4),
            target_mask.permute(0, 2, 1, 3, 4),
        )["total"]
        recon = forecast_deterministic_loss(
            out["recon_mean"],
            inputs["vil"].permute(0, 2, 1, 3, 4),
            input_mask.permute(0, 2, 1, 3, 4),
        )["total"]
        loss = forecast + 0.1 * recon
    if amp:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    t1.record()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() / 1e9
    print(
        f"B={batch_size} size={size} amp={amp} OK: "
        f"loss={loss.item():.4f} peak_alloc={peak:.2f} GB "
        f"step_time={t0.elapsed_time(t1) / 1000:.2f}s",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/deterministic.yaml")
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required; run this inside a Slurm GPU allocation")
    cfg = load_config(args.config)
    device = torch.device("cuda")
    model = build_deterministic_model(cfg).to(device)
    torch.backends.cudnn.benchmark = True
    print(
        f"device={torch.cuda.get_device_name(0)} parameters="
        f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M",
        flush=True,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["training"].get("learning_rate", 1e-4)),
        weight_decay=float(cfg["training"].get("weight_decay", 0.0)),
    )
    amp = not args.no_amp and bool(cfg["training"].get("amp", True))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    for batch_size in args.batch_sizes:
        try:
            _attempt(model, optimizer, scaler, cfg, batch_size, args.size, amp)
        except torch.cuda.OutOfMemoryError as exc:
            print(f"B={batch_size} size={args.size}: OOM ({exc})", flush=True)
            torch.cuda.empty_cache()
            gc.collect()
        else:
            torch.cuda.empty_cache()
            gc.collect()


if __name__ == "__main__":
    main()
