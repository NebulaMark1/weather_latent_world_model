"""DataLoader helpers for SEVIR windows."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch.utils.data import DataLoader

from .sevir_dataset import IR_MODALITIES, SEVIRWindowDataset, load_ir_stats


def collate_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Stack tensor fields and keep metadata fields as Python lists."""
    out: dict[str, Any] = {}
    keys = list(batch[0].keys())
    for key in keys:
        values = [item[key] for item in batch]
        if isinstance(values[0], torch.Tensor):
            out[key] = torch.stack(values)
        else:
            out[key] = values
    return out


def create_dataset(
    config: Mapping[str, Any],
    split: str,
    *,
    manifest_path: str | Path | None = None,
    stats_path: str | Path | None = None,
    max_windows: int | None = None,
    seed: int = 0,
) -> SEVIRWindowDataset:
    data = config["data"]
    manifest_dir = Path(data["manifest_dir"])
    input_modalities = tuple(data.get("input_modalities", ("vil", "ir069", "ir107")))
    target = data.get("target_modality", "vil")
    read_modalities = set(input_modalities) | {target}
    ir_stats: Any = None
    if read_modalities.intersection(IR_MODALITIES):
        ir_stats = load_ir_stats(stats_path or data.get("ir_stats_path"))
    return SEVIRWindowDataset(
        manifest_path or manifest_dir / "windows.csv",
        data_root=data["root"],
        ir_stats=ir_stats,
        input_modalities=input_modalities,
        target_modality=target,
        input_frames=int(data.get("input_frames", 13)),
        forecast_frames=int(data.get("forecast_frames", 12)),
        ir_input_size=tuple(data.get("ir_input_size", (384, 384))),
        ir_scale=float(data.get("ir_scale", 0.01)),
        split=split,
        max_windows=max_windows,
        seed=seed,
    )


def create_dataloaders(
    config: Mapping[str, Any],
    splits: Sequence[str] = ("train", "val"),
    *,
    batch_size: int | None = None,
    num_workers: int | None = None,
    manifest_path: str | Path | None = None,
    stats_path: str | Path | None = None,
    max_windows: int | None = None,
) -> dict[str, DataLoader]:
    data = config["data"]
    training = config.get("training", {})
    batch_size = int(batch_size or training.get("batch_size", 4))
    num_workers = int(num_workers if num_workers is not None else data.get("num_workers", 4))
    seed = int(config.get("seed", 0))
    loaders: dict[str, DataLoader] = {}
    for split in splits:
        dataset = create_dataset(
            config,
            split,
            manifest_path=manifest_path,
            stats_path=stats_path,
            max_windows=max_windows,
            seed=seed,
        )
        if len(dataset) == 0:
            continue
        generator = torch.Generator()
        generator.manual_seed(seed)
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=True,
            collate_fn=collate_batch,
            persistent_workers=num_workers > 0,
            generator=generator,
        )
    return loaders
