"""SEVIR catalog parsing, event-level splits, and 13+12 window manifests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

DEFAULT_MODALITIES = ("vil", "ir069", "ir107")
DEFAULT_TRAIN_END = "2019-01-01"
DEFAULT_VAL_END = "2019-06-01"
EVENT_FRAMES = 49

_CATALOG_COLUMNS = {
    "id",
    "file_name",
    "file_index",
    "img_type",
    "time_utc",
    "pct_missing",
}


def load_catalog(path: str | Path) -> pd.DataFrame:
    """Load ``CATALOG.csv`` and parse its date column."""
    df = pd.read_csv(path, low_memory=False)
    missing = _CATALOG_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"catalog is missing columns: {sorted(missing)}")
    df["time_utc"] = pd.to_datetime(df["time_utc"], errors="raise")
    return df


def _drop_duplicate_event_ids(
    catalog: pd.DataFrame, modalities: Sequence[str]
) -> tuple[pd.DataFrame, int]:
    """Drop events with repeated rows for a modality (follows official SEVIRSequence).

    The SEVIR catalog contains a small number of events whose ID appears more
    than once for the same modality, at different file indices.  The official
    reader removes those events because the intended source row is ambiguous.
    """
    sub = catalog[catalog["img_type"].isin(modalities)]
    counts = sub.groupby(["id", "img_type"]).size()
    bad_ids = set(counts[counts > 1].index.get_level_values("id"))
    if not bad_ids:
        return sub, 0
    return sub[~sub["id"].isin(bad_ids)], len(bad_ids)


def _assign_split(
    times: pd.Series,
    split_dates: Mapping[str, str],
    split_mode: str,
) -> pd.Series:
    if split_mode == "three_way":
        train_end = pd.Timestamp(split_dates.get("train_end", DEFAULT_TRAIN_END))
        val_end = pd.Timestamp(split_dates.get("val_end", DEFAULT_VAL_END))
        if not train_end < val_end:
            raise ValueError("train_end must be earlier than val_end")
        split = np.where(times < train_end, "train", np.where(times < val_end, "val", "test"))
    elif split_mode == "official":
        cutoff = pd.Timestamp(split_dates.get("cutoff", "2019-06-01"))
        split = np.where(times < cutoff, "train", "test")
    else:
        raise ValueError(f"unknown split_mode {split_mode!r}")
    return pd.Series(split, index=times.index, name="split")


def build_event_table(
    catalog: pd.DataFrame,
    modalities: Sequence[str] = DEFAULT_MODALITIES,
    split_dates: Mapping[str, str] | None = None,
    split_mode: str = "three_way",
    drop_duplicate_ids: bool = True,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Build one row per event with all required modalities and its split.

    Returns the event table and a small dict of filtering statistics.
    """
    modalities = tuple(modalities)
    split_dates = dict(split_dates or {})
    catalog = catalog.copy()
    catalog["time_utc"] = pd.to_datetime(catalog["time_utc"])

    original_ids = int(catalog["id"].nunique())
    if drop_duplicate_ids:
        sub, n_duplicate_ids = _drop_duplicate_event_ids(catalog, modalities)
    else:
        sub = catalog[catalog["img_type"].isin(modalities)].copy()
        # Keep one deterministic row per (id, img_type) as a fallback.
        sub = sub.sort_values(
            ["id", "img_type", "file_name", "file_index"], kind="mergesort"
        ).drop_duplicates(["id", "img_type"], keep="first")
        n_duplicate_ids = 0

    per_modality = []
    for modality in modalities:
        m = (
            sub[sub["img_type"] == modality]
            .set_index("id")[["file_name", "file_index", "pct_missing"]]
            .rename(
                columns={
                    "file_name": f"{modality}_file",
                    "file_index": f"{modality}_index",
                    "pct_missing": f"{modality}_pct_missing",
                }
            )
        )
        per_modality.append(m)

    events = per_modality[0]
    for m in per_modality[1:]:
        events = events.join(m, how="inner")

    # One metadata row per event; time_utc is identical across modalities.
    meta = (
        sub.drop_duplicates("id")
        .set_index("id")[["time_utc", "event_type"]]
        .rename(columns={"event_type": "event_type"})
    )
    events = events.join(meta, how="inner").reset_index()
    events = events.rename(columns={"id": "event_id"})
    for modality in modalities:
        events[f"{modality}_index"] = events[f"{modality}_index"].astype("int64")
    events["time_utc"] = pd.to_datetime(events["time_utc"])
    events["split"] = _assign_split(events["time_utc"], split_dates, split_mode)
    events = events.sort_values(["time_utc", "event_id"]).reset_index(drop=True)

    stats = {
        "catalog_unique_ids": original_ids,
        "events_with_complete_modalities": int(len(events)),
        "events_with_duplicate_modality_rows": int(n_duplicate_ids),
    }
    return events, stats


def resolve_window_starts(
    mode: str = "official3",
    starts: Iterable[int] | None = None,
    event_frames: int = EVENT_FRAMES,
    input_frames: int = 13,
    forecast_frames: int = 12,
) -> list[int]:
    """Return the starting frame of every 13+12 window."""
    window = input_frames + forecast_frames
    max_start = event_frames - window
    if max_start < 0:
        raise ValueError("event_frames is shorter than input+forecast frames")

    if starts is not None:
        resolved = [int(s) for s in starts]
    elif mode == "official3":
        resolved = [0, 12, 24]
    elif mode == "all":
        resolved = list(range(max_start + 1))
    elif mode.startswith("stride:"):
        stride = int(mode.split(":", 1)[1])
        if stride <= 0:
            raise ValueError("stride must be positive")
        resolved = list(range(0, max_start + 1, stride))
    else:
        raise ValueError(f"unknown window mode {mode!r}")

    for s in resolved:
        if s < 0 or s > max_start:
            raise ValueError(f"window start {s} is outside [0, {max_start}]")
    return resolved


def build_window_table(
    events: pd.DataFrame,
    input_frames: int = 13,
    forecast_frames: int = 12,
    window_starts: Sequence[int] | None = None,
    window_mode: str = "official3",
    event_frames: int = EVENT_FRAMES,
) -> pd.DataFrame:
    """Expand each event into one row per 13+12 window."""
    starts = resolve_window_starts(
        window_mode,
        window_starts,
        event_frames=event_frames,
        input_frames=input_frames,
        forecast_frames=forecast_frames,
    )
    frames = []
    for start in starts:
        w = events.copy()
        w["start_frame"] = start
        w["end_frame"] = start + input_frames + forecast_frames
        w["window_id"] = w["event_id"].astype(str) + "_" + str(start)
        frames.append(w)
    windows = pd.concat(frames, ignore_index=True)
    windows = windows.sort_values(["split", "time_utc", "event_id", "start_frame"]).reset_index(
        drop=True
    )
    return windows


def summarize_manifest(
    events: pd.DataFrame,
    windows: pd.DataFrame,
    catalog: pd.DataFrame | None = None,
    modalities: Sequence[str] = DEFAULT_MODALITIES,
    filter_stats: Mapping[str, int] | None = None,
) -> dict:
    """JSON-serializable summary used for provenance and sanity checks."""
    split_order = ["train", "val", "test"]
    by_split = {}
    for split in split_order:
        e = events[events["split"] == split]
        w = windows[windows["split"] == split]
        if len(e) == 0:
            continue
        by_split[split] = {
            "events": int(len(e)),
            "windows": int(len(w)),
            "first_event_time": str(e["time_utc"].min()),
            "last_event_time": str(e["time_utc"].max()),
        }

    summary: dict = {
        "n_events": int(len(events)),
        "n_windows": int(len(windows)),
        "by_split": by_split,
        "modalities": list(modalities),
        "filter_stats": dict(filter_stats or {}),
    }
    if catalog is not None:
        available = {
            m: {
                "rows": int((catalog["img_type"] == m).sum()),
                "unique_ids": int(catalog.loc[catalog["img_type"] == m, "id"].nunique()),
            }
            for m in modalities
        }
        summary["catalog"] = {
            "rows": int(len(catalog)),
            "unique_ids": int(catalog["id"].nunique()),
            "available": available,
            "time_min": str(catalog["time_utc"].min()),
            "time_max": str(catalog["time_utc"].max()),
        }
    for m in modalities:
        if f"{m}_pct_missing" in events.columns:
            summary.setdefault("missing", {})[m] = {
                "events_with_missing": int((events[f"{m}_pct_missing"] > 0).sum()),
                "events_zero_missing": int((events[f"{m}_pct_missing"] == 0).sum()),
            }
    return summary


def write_manifest(
    events: pd.DataFrame,
    windows: pd.DataFrame,
    summary: Mapping,
    out_dir: str | Path,
) -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "events": out_dir / "events.csv",
        "windows": out_dir / "windows.csv",
        "summary": out_dir / "summary.json",
    }
    events.to_csv(paths["events"], index=False)
    windows.to_csv(paths["windows"], index=False)
    with open(paths["summary"], "w", encoding="utf-8") as f:
        json.dump(dict(summary), f, indent=2, ensure_ascii=False)
    return paths
