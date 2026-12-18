from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

import sevir_hwlm.trainers.trainer as trainer_module
from sevir_hwlm.config import load_config
from sevir_hwlm.trainers.trainer import DeterministicTrainer

ROOT = Path(__file__).resolve().parents[1]


class TinyDataset(torch.utils.data.Dataset):
    def __init__(self, n: int = 8, size: int = 8) -> None:
        g = torch.Generator().manual_seed(0)
        self.inputs = torch.rand(n, 1, 13, size, size, generator=g)
        self.targets = torch.rand(n, 1, 12, size, size, generator=g)
        self.masks = torch.ones(n, 1, 13, size, size, dtype=torch.bool)
        self.tmasks = torch.ones(n, 1, 12, size, size, dtype=torch.bool)

    def __len__(self) -> int:
        return self.inputs.shape[0]

    def __getitem__(self, index: int) -> dict:
        return {
            "vil_input": self.inputs[index],
            "vil_input_mask": self.masks[index],
            "vil_target": self.targets[index],
            "vil_target_mask": self.tmasks[index],
            "event_id": f"E{index}",
            "split": "train",
            "start_frame": 0,
        }


class TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1))
        self.on_forward = None

    def forward(
        self,
        vil,
        ir069=None,
        ir107=None,
        target=None,
        reconstruct=None,
    ):
        b, c, t, h, w = vil.shape
        base = torch.sigmoid(vil[:, :, -1:]) + self.bias  # [B, C, 1, H, W]
        pred = base.permute(0, 2, 1, 3, 4).expand(b, 12, c, h, w)
        out = {"pred_mean": pred}
        if reconstruct is not False:
            out["recon_mean"] = torch.sigmoid(vil.permute(0, 2, 1, 3, 4)) + self.bias
        if self.on_forward is not None:
            self.on_forward()
        return out


def _config(tmp_path: Path) -> dict:
    cfg = load_config(ROOT / "configs/deterministic.yaml")
    cfg["data"]["input_modalities"] = ["vil"]
    cfg["data"]["manifest_modalities"] = ["vil"]
    cfg["data"]["manifest_dir"] = str(tmp_path / "manifests")
    cfg["data"]["root"] = str(tmp_path / "sevir")
    cfg["data"]["ir_stats_path"] = str(tmp_path / "ir_stats.json")
    cfg["training"].update(
        {
            "epochs": 2,
            "batch_size": 2,
            "num_workers": 0,
            "warmup_epochs": 0,
            "early_stopping_patience": 0,
            "log_every_steps": 0,
            "amp": False,
            "max_train_windows": None,
            "max_val_windows": None,
        }
    )
    return cfg


def test_trainer_checkpoint_resume_smoke(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        trainer_module,
        "create_dataset",
        lambda config, split, **kwargs: TinyDataset(),
    )
    monkeypatch.setattr(
        trainer_module,
        "build_deterministic_model",
        lambda config: TinyModel(),
    )
    cfg = _config(tmp_path)
    out_dir = tmp_path / "run"

    trainer1 = DeterministicTrainer(cfg, out_dir, device="cpu")
    assert trainer1.steps_per_epoch == 4

    def trigger():
        trainer1.preemption._requested = True

    trainer1.model.on_forward = trigger
    assert trainer1.train() == "preempted"
    assert trainer1.epoch == 0
    assert trainer1.batches_done == 1
    assert trainer1.global_step == 1
    assert (out_dir / "latest.pt").exists()

    trainer2 = DeterministicTrainer(cfg, out_dir, device="cpu")
    assert trainer2.epoch == 0
    assert trainer2.batches_done == 1
    assert trainer2.global_step == 1
    assert trainer2.model.on_forward is None
    assert trainer2.train() == "complete"
    assert trainer2.epoch == 2
    lines = [
        json.loads(line)
        for line in (out_dir / "metrics.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert [line["epoch"] for line in lines] == [1, 2]
    assert (out_dir / "best.pt").exists()
