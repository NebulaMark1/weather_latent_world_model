#!/usr/bin/env python
"""Inspect one SEVIR window and optionally render a diagnostic figure."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sevir_hwlm.config import load_config  # noqa: E402
from sevir_hwlm.data.datamodule import create_dataset  # noqa: E402
from sevir_hwlm.data.sevir_dataset import IR_MODALITIES  # noqa: E402


def _describe(name: str, tensor: torch.Tensor) -> None:
    x = tensor.detach().float()
    print(
        f"{name:24s} shape={tuple(x.shape)} dtype={tensor.dtype} "
        f"min={x.min().item():.4g} max={x.max().item():.4g} mean={x.mean().item():.4g}"
    )


def _plot(sample: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    for m in ("vil", "ir069", "ir107"):
        if f"{m}_input" in sample:
            x = sample[f"{m}_input"].float().squeeze(0).cpu().numpy()  # (T,H,W)
            rows.append((f"{m} input", x[[0, -1]], sample[f"{m}_input_mask"].squeeze(0).cpu().numpy()[[0, -1]]))
        if f"{m}_target" in sample:
            y = sample[f"{m}_target"].float().squeeze(0).cpu().numpy()
            rows.append((f"{m} target", y[[0, -1]], sample[f"{m}_target_mask"].squeeze(0).cpu().numpy()[[0, -1]]))
    if not rows:
        return
    ncols = 4
    fig, axes = plt.subplots(len(rows), ncols, figsize=(4 * ncols, 3.2 * len(rows)))
    axes = np.atleast_2d(axes)
    for r, (label, frames, masks) in enumerate(rows):
        for c in range(2):
            ax = axes[r, c]
            im = ax.imshow(frames[c], cmap="viridis", vmin=0 if "vil" in label else None)
            ax.set_title(f"{label} t={0 if c == 0 else frames.shape[0] - 1}")
            ax.axis("off")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            axm = axes[r, c + 2]
            axm.imshow(masks[c], cmap="gray", vmin=0, vmax=1)
            axm.set_title(f"{label} valid mask")
            axm.axis("off")
    fig.suptitle(f"{sample.get('event_id')} {sample.get('window_id')} ({sample.get('split')})")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"saved {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--split", default="val")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--stats", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    stats_path = args.stats or cfg["data"].get("ir_stats_path")
    if stats_path is not None and not Path(stats_path).exists() and args.stats is None:
        print(
            f"warning: IR stats {stats_path} not found; using mean=0,std=1 for inspection only",
            flush=True,
        )
        stats_path = {m: {"mean": 0.0, "std": 1.0} for m in IR_MODALITIES}
    ds = create_dataset(
        cfg,
        args.split,
        manifest_path=args.manifest,
        stats_path=stats_path,
        seed=0,
    )
    if len(ds) == 0:
        raise SystemExit(f"split {args.split!r} is empty")
    sample = ds[args.index]
    for key in sorted(sample):
        value = sample[key]
        if isinstance(value, torch.Tensor):
            _describe(key, value)
        else:
            print(f"{key:24s} {value}")
    if args.out:
        _plot(sample, Path(args.out))


if __name__ == "__main__":
    main()
