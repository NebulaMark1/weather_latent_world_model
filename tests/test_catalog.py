from __future__ import annotations

import pandas as pd

from sevir_hwlm.data.catalog import (
    build_event_table,
    build_window_table,
    resolve_window_starts,
    summarize_manifest,
)


def _catalog() -> pd.DataFrame:
    rows = []

    def add(event_id: str, time: str, skip: set[str] | None = None) -> None:
        skip = skip or set()
        for modality, suffix in (("vil", "v"), ("ir069", "a"), ("ir107", "b")):
            if modality in skip:
                continue
            rows.append(
                {
                    "id": event_id,
                    "file_name": f"{modality}/2018/fake_{suffix}.h5",
                    "file_index": 0,
                    "img_type": modality,
                    "time_utc": time,
                    "pct_missing": 0.0,
                    "event_type": "",
                }
            )

    add("TRAIN_A", "2018-12-31 23:59:59")
    add("VAL_B", "2019-01-01 00:00:00")
    add("VAL_C", "2019-05-31 23:59:59")
    add("TEST_D", "2019-06-01 00:00:00")
    add("MISSING_E", "2018-07-01 00:00:00", skip={"ir107"})
    add("DUPLICATE_F", "2018-08-01 00:00:00")
    rows.append(
        {
            "id": "DUPLICATE_F",
            "file_name": "vil/2018/fake_v.h5",
            "file_index": 1,
            "img_type": "vil",
            "time_utc": "2018-08-01 00:00:00",
            "pct_missing": 0.0,
            "event_type": "",
        }
    )
    return pd.DataFrame(rows)


def test_event_split_and_filtering() -> None:
    events, stats = build_event_table(_catalog())
    assert set(events["event_id"]) == {"TRAIN_A", "VAL_B", "VAL_C", "TEST_D"}
    assert stats["events_with_duplicate_modality_rows"] == 1
    splits = dict(zip(events["event_id"], events["split"]))
    assert splits == {
        "TRAIN_A": "train",
        "VAL_B": "val",
        "VAL_C": "val",
        "TEST_D": "test",
    }


def test_official_split_mode() -> None:
    events, _ = build_event_table(_catalog(), split_mode="official")
    splits = dict(zip(events["event_id"], events["split"]))
    assert splits["TRAIN_A"] == "train"
    assert splits["VAL_C"] == "train"
    assert splits["TEST_D"] == "test"
    assert "val" not in set(events["split"])


def test_window_generation() -> None:
    events, _ = build_event_table(_catalog())
    assert resolve_window_starts("official3") == [0, 12, 24]
    assert resolve_window_starts("all") == list(range(25))
    windows = build_window_table(events)
    assert len(windows) == 4 * 3
    assert sorted(set(windows["start_frame"])) == [0, 12, 24]
    assert (windows["end_frame"] - windows["start_frame"] == 25).all()
    # every event stays in exactly one split across all of its windows
    assert windows.groupby("event_id")["split"].nunique().max() == 1
    summary = summarize_manifest(events, windows, catalog=_catalog())
    assert summary["by_split"]["train"]["windows"] == 3
    assert summary["by_split"]["val"]["windows"] == 6
    assert summary["by_split"]["test"]["windows"] == 3
