#!/usr/bin/env python
"""Check formal model output tensors for non-finite values on fixed events."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sevir_hwlm.data.datamodule import collate_batch, create_dataset  # noqa: E402
from sevir_hwlm.models.world_model import build_world_model  # noqa: E402
from sevir_hwlm.trainers.checkpoint import load_torch_state  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest-csv", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    checkpoint = load_torch_state(args.checkpoint)
    cfg = checkpoint["config"]
    device = torch.device(args.device)
    model = build_world_model(cfg).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    dataset = create_dataset(
        cfg,
        "val",
        manifest_path=args.manifest_csv,
        seed=args.seed,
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
    rows = []
    with torch.no_grad():
        for batch in loader:
            batch = {
                key: value.to(device) if torch.is_tensor(value) else value
                for key, value in batch.items()
            }
            out = model(
                **{
                    m: batch[f"{m}_input"]
                    for m in input_modalities
                },
                reconstruct=True,
            )
            tensor_stats = {}
            for key, value in out.items():
                if torch.is_tensor(value):
                    finite = int(torch.isfinite(value).sum().item())
                    total = int(value.numel())
                    tensor_stats[key] = {
                        "numel": total,
                        "nonfinite": total - finite,
                        "all_finite": total == finite,
                    }
            rows.append(
                {
                    "event_id": str(batch["event_id"][0]),
                    "window_id": str(batch["window_id"][0]),
                    "tensors": tensor_stats,
                }
            )
    summary = {
        "checkpoint": str(args.checkpoint),
        "n_windows": len(rows),
        "rows": rows,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {args.out_json} ({len(rows)} windows)")


if __name__ == "__main__":
    main()
