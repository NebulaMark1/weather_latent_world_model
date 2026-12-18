from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from sevir_hwlm.data.catalog import build_event_table, build_window_table
from sevir_hwlm.data.datamodule import collate_batch
from sevir_hwlm.data.sevir_dataset import SEVIRWindowDataset


def _make_raw_files(root: Path) -> None:
    for sub in ("vil", "ir069", "ir107"):
        (root / sub / "2018").mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(0)
    vil = rng.integers(0, 50, size=(2, 384, 384, 49), dtype=np.uint8)
    # A distinctive frame value makes window alignment easy to verify.
    vil[:] = np.arange(49, dtype=np.uint8)[None, None, None, :]
    # Missing patches: one in the input range, one in the target range.
    vil[0, 200:205, 200:205, 0:13] = 255
    vil[0, 100:105, 100:105, 13:25] = 255
    with h5py.File(root / "vil/2018/test.h5", "w") as h5:
        h5.create_dataset("vil", data=vil)

    for modality, seed in (("ir069", 1), ("ir107", 2)):
        rng = np.random.default_rng(seed)
        ir = rng.integers(-7000, -4000, size=(2, 192, 192, 49), dtype=np.int16)
        ir[0, 0:10, 0:10, 0:13] = np.iinfo(np.int16).min
        with h5py.File(root / modality / "2018/test.h5", "w") as h5:
            h5.create_dataset(modality, data=ir)


def _manifest():
    rows = []
    for i, (event_id, time) in enumerate(
        [("E0", "2018-06-01"), ("E1", "2018-07-01")]
    ):
        for modality, suffix in (("vil", "vil"), ("ir069", "ir069"), ("ir107", "ir107")):
            rows.append(
                {
                    "id": event_id,
                    "file_name": f"{modality}/2018/test.h5",
                    "file_index": i,
                    "img_type": modality,
                    "time_utc": time,
                    "pct_missing": 0.0,
                    "event_type": "",
                }
            )
    catalog = pd.DataFrame(rows)
    events, _ = build_event_table(catalog)
    return build_window_table(events)


def test_dataset_shapes_and_alignment(tmp_path: Path) -> None:
    root = tmp_path / "sevir"
    _make_raw_files(root)
    windows = _manifest()
    stats = {"ir069": {"mean": 0.0, "std": 1.0}, "ir107": {"mean": 0.0, "std": 1.0}}
    ds = SEVIRWindowDataset(windows, root, ir_stats=stats)
    assert len(ds) == 6

    sample = ds[0]  # E0, start_frame 0
    assert sample["vil_input"].shape == (1, 13, 384, 384)
    assert sample["vil_target"].shape == (1, 12, 384, 384)
    assert sample["vil_target_mask"].dtype == torch.bool
    assert sample["ir069_input"].shape == (1, 13, 384, 384)
    assert sample["ir069_input_mask"].shape == (1, 13, 384, 384)
    assert sample["ir107_input"].shape == (1, 13, 384, 384)

    # window alignment at a pixel away from the missing patches
    assert torch.isclose(sample["vil_input"][0, 0, 0, 0], torch.tensor(0.0 / 254.0))
    assert torch.isclose(sample["vil_input"][0, 12, 0, 0], torch.tensor(12.0 / 254.0))
    assert torch.isclose(sample["vil_target"][0, 0, 0, 0], torch.tensor(13.0 / 254.0))
    assert torch.isclose(sample["vil_target"][0, 11, 0, 0], torch.tensor(24.0 / 254.0))
    assert sample["vil_input_mask"][0, 0, 200, 200].item() is False
    assert sample["vil_target_mask"][0, 0, 100, 100].item() is False
    assert sample["vil_target_mask"][0, 0, 0, 0].item() is True
    # IR missing patch survives the 192 -> 384 resize
    assert sample["ir069_input_mask"][0, 0, 0, 0].item() is False
    assert sample["ir069_input_mask"][0, 0, 383, 383].item() is True

    sample2 = ds[1]  # E0, start_frame 12
    assert torch.isclose(sample2["vil_input"][0, 0, 0, 0], torch.tensor(12.0 / 254.0))
    assert torch.isclose(sample2["vil_target"][0, 0, 0, 0], torch.tensor(25.0 / 254.0))


def test_dataset_vil_only_and_collate(tmp_path: Path) -> None:
    root = tmp_path / "sevir"
    _make_raw_files(root)
    windows = _manifest()
    ds = SEVIRWindowDataset(
        windows, root, input_modalities=("vil",), ir_stats=None
    )
    sample = ds[0]
    assert "vil_input" in sample
    assert "ir069_input" not in sample
    loader = DataLoader(
        ds, batch_size=2, shuffle=False, num_workers=0, collate_fn=collate_batch
    )
    batch = next(iter(loader))
    assert batch["vil_input"].shape == (2, 1, 13, 384, 384)
    assert batch["vil_target"].shape == (2, 1, 12, 384, 384)
    assert isinstance(batch["event_id"], list)
    assert len(batch["event_id"]) == 2
