#!/usr/bin/env python
"""Plot train/val curves from trainer metrics.jsonl files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _series(rows: list[dict], key: str) -> tuple[list[int], list[float]]:
    xs, ys = [], []
    for row in rows:
        if key in row and row[key] is not None:
            xs.append(int(row["epoch"]))
            ys.append(float(row[key]))
    return xs, ys


def _plot_panel(
    axis,
    rows: list[dict],
    train_key: str,
    val_key: str,
    title: str,
    ylabel: str,
) -> bool:
    shown = False
    for key, style, label in (
        (train_key, "--", "train"),
        (val_key, "-", "val"),
    ):
        xs, ys = _series(rows, key)
        if xs:
            axis.plot(xs, ys, style, label=label)
            shown = True
    if shown:
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.set_xlabel("epoch")
        axis.grid(alpha=0.3)
        axis.legend()
    return shown


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", nargs="+")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    if args.out and len(args.metrics) > 1:
        raise SystemExit("--out can only be used with one metrics file")
    if not args.out and not args.out_dir:
        raise SystemExit("provide --out or --out-dir")
    out_dir = Path(args.out_dir) if args.out_dir else None

    for raw in args.metrics:
        path = Path(raw)
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not rows:
            print(f"skip empty {path}")
            continue
        fig, axes = plt.subplots(2, 2, figsize=(11, 7))
        _plot_panel(
            axes[0, 0],
            rows,
            "train_forecast_total",
            "val_forecast_total",
            "Forecast loss/total",
            "loss",
        )
        _plot_panel(
            axes[0, 1],
            rows,
            "train_forecast_mse",
            "val_forecast_mse",
            "Forecast MSE",
            "normalized MSE",
        )
        _plot_panel(
            axes[1, 0],
            rows,
            "train_forecast_mae",
            "val_forecast_mae",
            "Forecast MAE",
            "normalized MAE",
        )
        kl_keys = (
            "train_kl_total_per_dim",
            "val_kl_total_per_dim",
            "train_kl_global_per_dim",
            "val_kl_global_per_dim",
            "train_kl_local_per_dim",
            "val_kl_local_per_dim",
        )
        has_kl = any(any(key in row for key in kl_keys) for row in rows)
        if has_kl:
            for key, style in (
                ("train_kl_total_per_dim", "--"),
                ("val_kl_total_per_dim", "-"),
                ("train_kl_global_per_dim", ":"),
                ("val_kl_global_per_dim", "-."),
                ("train_kl_local_per_dim", ":"),
                ("val_kl_local_per_dim", "-."),
            ):
                xs, ys = _series(rows, key)
                if xs:
                    axes[1, 1].plot(xs, ys, style, label=key)
            axes[1, 1].set_title("KL per latent dim")
            axes[1, 1].set_ylabel("KL")
            axes[1, 1].set_xlabel("epoch")
            axes[1, 1].grid(alpha=0.3)
            axes[1, 1].legend(fontsize=8)
        else:
            _plot_panel(
                axes[1, 1],
                rows,
                "train_kl_used",
                "val_kl_used",
                "KL used",
                "KL",
            )
        fig.suptitle(path.parent.name)
        fig.tight_layout()
        if args.out:
            out_path = Path(args.out)
        else:
            assert out_dir is not None
            out_path = out_dir / f"{path.parent.name}_training_curves.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=140)
        plt.close(fig)
        print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
