from __future__ import annotations

import numpy as np

from sevir_hwlm.data.preprocessing import (
    decode_ir,
    decode_vil,
    resize_ir_spatial,
)


def test_decode_vil() -> None:
    raw = np.array([[0, 127, 254, 255]], dtype=np.uint8)
    values, mask = decode_vil(raw)
    assert mask.tolist() == [[True, True, True, False]]
    assert values.dtype == np.float32
    assert values[0, 0] == 0.0
    assert values[0, 1] == np.float32(127 / 254)
    assert values[0, 2] == 1.0
    assert values[0, 3] == 0.0
    assert np.isfinite(values).all()


def test_decode_ir_missing_and_scale() -> None:
    raw = np.array([[np.iinfo(np.int16).min, 0, 10000]], dtype=np.int16)
    values, mask = decode_ir(raw, mean=0.0, std=1.0)
    assert mask.tolist() == [[False, True, True]]
    assert values[0, 0] == 0.0
    assert values[0, 1] == 0.0
    assert np.isclose(values[0, 2], 100.0)
    assert np.isfinite(values).all()


def test_resize_ir_spatial() -> None:
    values = np.random.default_rng(0).normal(size=(2, 4, 4)).astype(np.float32)
    mask = np.ones((2, 4, 4), dtype=bool)
    mask[0, :2, :2] = False
    rv, rm = resize_ir_spatial(values, mask, size=(8, 8))
    assert rv.shape == (2, 8, 8)
    assert rm.shape == (2, 8, 8)
    assert rm.dtype == bool
    assert not rm[0, 0, 0]
    assert rm[1].all()
