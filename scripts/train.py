#!/usr/bin/env python
"""Train the deterministic or local-Gaussian multimodal latent world model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sevir_hwlm.config import load_config  # noqa: E402
from sevir_hwlm.trainers.trainer import WorldModelTrainer  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/deterministic.yaml")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--manifest-dir", default=None)
    parser.add_argument("--ir-stats-path", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--max-train-windows", type=int, default=None)
    parser.add_argument("--max-val-windows", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--log-every-steps", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--init-from",
        default=None,
        help="Stage A checkpoint used to initialize shared weights",
    )
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    training = cfg.setdefault("training", {})
    if args.epochs is not None:
        training["epochs"] = args.epochs
    if args.batch_size is not None:
        training["batch_size"] = args.batch_size
    if args.num_workers is not None:
        training["num_workers"] = args.num_workers
    if args.max_train_windows is not None:
        training["max_train_windows"] = args.max_train_windows
    if args.max_val_windows is not None:
        training["max_val_windows"] = args.max_val_windows
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.learning_rate is not None:
        training["learning_rate"] = args.learning_rate
    if args.log_every_steps is not None:
        training["log_every_steps"] = args.log_every_steps
    if args.no_amp:
        training["amp"] = False
    if args.manifest_dir is not None:
        cfg["data"]["manifest_dir"] = args.manifest_dir
    if args.ir_stats_path is not None:
        cfg["data"]["ir_stats_path"] = args.ir_stats_path

    output_dir = args.output_dir or str(
        ROOT / "outputs" / Path(args.config).stem
    )
    trainer = WorldModelTrainer(
        cfg, output_dir, device=args.device, init_from=args.init_from
    )
    status = trainer.train()
    print(f"status={status} output_dir={output_dir}", flush=True)


if __name__ == "__main__":
    main()
