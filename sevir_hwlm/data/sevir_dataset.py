"""PyTorch dataset for raw SEVIR HDF5 windows."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .preprocessing import IR_DEFAULT_SCALE, decode_ir, decode_vil

IR_MODALITIES = ("ir069", "ir107")


def load_ir_stats(
    path: str | Path | Mapping[str, Mapping[str, float]] | None,
) -> dict[str, dict[str, float]]:
    """Load or copy per-modality IR standardization statistics."""
    if path is None:
        return {}
    if isinstance(path, Mapping):
        return {k: dict(v) for k, v in path.items()}
    with open(path, "r", encoding="utf-8") as f:
        stats = json.load(f)
    return {k: dict(v) for k, v in stats.items() if k in IR_MODALITIES}


class SEVIRWindowDataset(Dataset):
    """Yield one 13-frame input / 12-frame target VIL window per item.

    Raw HDF5 layout (verified against the official SEVIRSequence reader):

    ``file[modality][file_index]`` has shape ``(H, W, 49)``.  The catalog gives
    the relative file name and the index for every modality.

    Returns a dictionary.  Per-sample tensors use ``[C, T, H, W]``; stacking
    over a batch gives the model's ``[B, C, T, H, W]`` convention.  Validity
    masks are boolean tensors with the same shape as their modality.
    """

    def __init__(
        self,
        manifest: str | Path | pd.DataFrame,
        data_root: str | Path,
        ir_stats: str | Path | Mapping[str, Mapping[str, float]] | None = None,
        *,
        input_modalities: Sequence[str] = ("vil", "ir069", "ir107"),
        target_modality: str = "vil",
        input_frames: int = 13,
        forecast_frames: int = 12,
        ir_input_size: Sequence[int] = (384, 384),
        ir_scale: float = IR_DEFAULT_SCALE,
        split: str | None = None,
        max_windows: int | None = None,
        seed: int = 0,
    ) -> None:
        if isinstance(manifest, pd.DataFrame):
            self.manifest = manifest.copy()
        else:
            self.manifest = pd.read_csv(manifest)
        if split is not None:
            self.manifest = self.manifest[self.manifest["split"] == split]
        self.manifest = self.manifest.reset_index(drop=True)
        if max_windows is not None and len(self.manifest) > max_windows:
            self.manifest = self.manifest.sample(
                n=max_windows, random_state=seed
            ).reset_index(drop=True)

        self.data_root = Path(data_root)
        self.input_modalities = tuple(input_modalities)
        self.target_modality = target_modality
        self.read_modalities = tuple(dict.fromkeys([*self.input_modalities, target_modality]))
        self.input_frames = int(input_frames)
        self.forecast_frames = int(forecast_frames)
        self.window_frames = self.input_frames + self.forecast_frames
        self.ir_input_size = tuple(int(x) for x in ir_input_size)
        self.ir_scale = float(ir_scale)
        self.ir_stats = load_ir_stats(ir_stats)
        self._handles: dict[str, h5py.File] = {}

        needed = [f"{m}_{k}" for m in self.read_modalities for k in ("file", "index")]
        needed += ["start_frame", "split", "event_id"]
        missing = [c for c in needed if c not in self.manifest.columns]
        if missing:
            raise ValueError(f"manifest is missing columns: {missing}")
        for m in self.read_modalities:
            if m in IR_MODALITIES:
                stats = self.ir_stats.get(m)
                if stats is None or "mean" not in stats or "std" not in stats:
                    raise ValueError(
                        f"IR statistics for {m} are missing; "
                        "run scripts/compute_ir_stats.py or pass ir_stats explicitly"
                    )

    # ------------------------------------------------------------------ IO
    def _get_handle(self, rel_path: str) -> h5py.File:
        handle = self._handles.get(rel_path)
        if handle is None:
            path = self.data_root / rel_path
            if not path.exists():
                raise FileNotFoundError(
                    f"raw SEVIR file not found: {path}. "
                    "See README.md for the expected data layout."
                )
            handle = h5py.File(path, "r")
            self._handles[rel_path] = handle
        return handle

    def close(self) -> None:
        for handle in self._handles.values():
            try:
                handle.close()
            except Exception:
                pass
        self._handles.clear()

    def __del__(self) -> None:  # pragma: no cover - best effort cleanup
        try:
            self.close()
        except Exception:
            pass

    def __getstate__(self):  # avoid pickling open HDF5 handles to workers
        state = self.__dict__.copy()
        state["_handles"] = {}
        return state

    def __len__(self) -> int:
        return len(self.manifest)

    def _read_sequence(
        self, modality: str, row: pd.Series, n_frames: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Read and decode ``n_frames`` frames of a window for one modality.

        Returns values/mask with shape ``(T, H, W)`` in the modality's model
        representation (VIL scaled to [0,1]; IR standardized and resized).
        """
        rel_path = str(row[f"{modality}_file"])
        index = int(row[f"{modality}_index"])
        start = int(row["start_frame"])
        end = start + n_frames
        h5 = self._get_handle(rel_path)
        if modality not in h5:
            raise KeyError(f"{rel_path} has no dataset {modality!r}; keys={list(h5.keys())}")
        raw = h5[modality][index, :, :, start:end]
        raw = np.asarray(raw)
        if raw.ndim != 3:
            raise ValueError(
                f"unexpected raw shape for {modality}: {raw.shape} "
                f"(expected (H, W, T))"
            )
        # (H, W, T) -> (T, H, W)
        raw = np.ascontiguousarray(raw.transpose(2, 0, 1))
        if modality == "vil":
            values, mask = decode_vil(raw)
        elif modality in IR_MODALITIES:
            stats = self.ir_stats[modality]
            values, mask = decode_ir(
                raw,
                mean=float(stats["mean"]),
                std=float(stats["std"]),
                scale=self.ir_scale,
            )
        else:
            raise ValueError(f"unsupported modality {modality!r}")

        values_t = torch.from_numpy(np.ascontiguousarray(values))
        mask_t = torch.from_numpy(np.ascontiguousarray(mask))

        if modality in IR_MODALITIES:
            values_t, mask_t = self._resize(values_t, mask_t)
        elif modality == "vil":
            # The plan fixes VIL at its native 384x384 grid.
            if tuple(values_t.shape[1:]) != (384, 384):
                raise ValueError(
                    f"VIL spatial shape {tuple(values_t.shape[1:])} != (384, 384)"
                )
        return values_t, mask_t

    def _resize(
        self, values: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if tuple(values.shape[1:]) == self.ir_input_size:
            return values, mask
        v = values.unsqueeze(1)  # (T, 1, H, W)
        v = F.interpolate(
            v, size=self.ir_input_size, mode="bilinear", align_corners=False
        ).squeeze(1)
        m = mask.float().unsqueeze(1)
        m = (
            F.interpolate(m, size=self.ir_input_size, mode="nearest").squeeze(1) > 0.5
        )
        return v, m

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.manifest.iloc[index]
        out: dict[str, Any] = {}
        for modality in self.read_modalities:
            # Input-only modalities only need the 13 input frames; the VIL
            # target (also an input) needs the full 25-frame window.
            n_frames = (
                self.window_frames
                if modality == self.target_modality
                else self.input_frames
            )
            values, mask = self._read_sequence(modality, row, n_frames)
            if modality in self.input_modalities:
                out[f"{modality}_input"] = values[: self.input_frames].unsqueeze(0)
                out[f"{modality}_input_mask"] = mask[: self.input_frames].unsqueeze(0)
            if modality == self.target_modality:
                out[f"{modality}_target"] = values[
                    self.input_frames : self.window_frames
                ].unsqueeze(0)
                out[f"{modality}_target_mask"] = mask[
                    self.input_frames : self.window_frames
                ].unsqueeze(0)

        out["event_id"] = str(row["event_id"])
        out["window_id"] = str(row.get("window_id", f"{row['event_id']}_{row['start_frame']}"))
        out["split"] = str(row["split"])
        out["start_frame"] = int(row["start_frame"])
        if "time_utc" in row:
            out["time_utc"] = str(row["time_utc"])
        return out
