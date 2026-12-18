from __future__ import annotations

from pathlib import Path

from sevir_hwlm.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def test_config_inheritance() -> None:
    base = load_config(ROOT / "configs/base.yaml")
    det = load_config(ROOT / "configs/deterministic.yaml")
    hier = load_config(ROOT / "configs/hierarchical_rssm.yaml")
    assert det["model"]["use_local_gaussian"] is False
    assert det["model"]["latent_channels"] == base["model"]["latent_channels"]
    assert hier["model"]["use_global_gaussian"] is True
    assert hier["training"]["learning_rate"] == base["training"]["learning_rate"]
