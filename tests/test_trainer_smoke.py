from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from torch import nn

import sevir_hwlm.trainers.trainer as trainer_module
from sevir_hwlm.config import load_config
from sevir_hwlm.losses.masked import (
    average_valid_frames,
    masked_mae,
    masked_mse,
    per_frame_masked_mean,
)
from sevir_hwlm.metrics.probabilistic import mixture_gaussian_nll
from sevir_hwlm.trainers.trainer import WorldModelTrainer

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


class TinyGaussianModel(TinyModel):
    def forward(
        self,
        vil,
        ir069=None,
        ir107=None,
        target=None,
        reconstruct=None,
    ):
        b, c, t, h, w = vil.shape
        base = torch.sigmoid(vil[:, :, -1:]) + self.bias
        pred_mean = base.permute(0, 2, 1, 3, 4).expand(b, 12, c, h, w)
        out = {
            "pred_mean": pred_mean,
            "pred_logvar": torch.zeros_like(pred_mean),
        }
        if reconstruct is not False:
            recon = torch.sigmoid(vil.permute(0, 2, 1, 3, 4)) + self.bias
            out["recon_mean"] = recon
            out["recon_logvar"] = torch.zeros_like(recon)
        kl = torch.full((b, t), 0.1)
        out["kl_local_per_step"] = kl
        out["kl_local_per_dim"] = kl / 100.0
        out["kl_local"] = kl.mean(dim=1)
        if self.on_forward is not None:
            self.on_forward()
        return out


class TinyA2Model(TinyModel):
    def forward(
        self,
        vil,
        ir069=None,
        ir107=None,
        target=None,
        reconstruct=None,
        sample=None,
    ):
        b, c, t, h, w = vil.shape
        base = torch.sigmoid(vil[:, :, -1:]) + self.bias
        pred_mean = base.permute(0, 2, 1, 3, 4).expand(b, 12, c, h, w)
        out = {
            "pred_mean": pred_mean,
            "pred_logvar": torch.zeros_like(pred_mean),
        }
        if reconstruct is not False:
            recon = torch.sigmoid(vil.permute(0, 2, 1, 3, 4)) + self.bias
            out["recon_mean"] = recon
            out["recon_logvar"] = torch.zeros_like(recon)
        return out


class AlternatingGaussianModel(TinyGaussianModel):
    """Test model with two distinct component means per validation batch."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def forward(self, *args, **kwargs):
        out = super().forward(*args, **kwargs)
        offset = float(self.calls % 2)
        self.calls += 1
        out["pred_mean"] = out["pred_mean"] + offset
        return out


class TinyHierarchicalModel(TinyGaussianModel):
    def forward(
        self,
        vil,
        ir069=None,
        ir107=None,
        target=None,
        reconstruct=None,
    ):
        b, c, t, h, w = vil.shape
        base = torch.sigmoid(vil[:, :, -1:]) + self.bias
        pred_mean = base.permute(0, 2, 1, 3, 4).expand(b, 12, c, h, w)
        out = {
            "pred_mean": pred_mean,
            "pred_logvar": torch.zeros_like(pred_mean),
        }
        if reconstruct is not False:
            recon = torch.sigmoid(vil.permute(0, 2, 1, 3, 4)) + self.bias
            out["recon_mean"] = recon
            out["recon_logvar"] = torch.zeros_like(recon)
        kl_global = torch.full((b, t), 0.05)
        kl_local = torch.full((b, t), 1.0)
        kl_total = kl_global + kl_local
        out.update(
            {
                "kl_global_per_step": kl_global,
                "kl_local_per_step": kl_local,
                "kl_total_per_step": kl_total,
                "kl_global_per_dim": kl_global / 8.0,
                "kl_local_per_dim": kl_local / 100.0,
                "kl_total_per_dim": kl_total / 108.0,
                "kl_global": kl_global.mean(dim=1),
                "kl_local": kl_local.mean(dim=1),
                "kl_total": kl_total.mean(dim=1),
            }
        )
        if self.on_forward is not None:
            self.on_forward()
        return out


def _config(tmp_path: Path, config_name: str = "deterministic.yaml") -> dict:
    cfg = load_config(ROOT / "configs" / config_name)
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
            "regional_selection_scales": [4, 8],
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
        "build_world_model",
        lambda config: TinyModel(),
    )
    cfg = _config(tmp_path)
    out_dir = tmp_path / "run"

    trainer1 = WorldModelTrainer(cfg, out_dir, device="cpu")
    assert trainer1.steps_per_epoch == 4

    def trigger():
        trainer1.preemption._requested = True

    trainer1.model.on_forward = trigger
    assert trainer1.train() == "preempted"
    assert trainer1.epoch == 0
    assert trainer1.batches_done == 1
    assert trainer1.global_step == 1
    assert (out_dir / "latest.pt").exists()

    trainer2 = WorldModelTrainer(cfg, out_dir, device="cpu")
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


def test_local_gaussian_trainer_smoke(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        trainer_module,
        "create_dataset",
        lambda config, split, **kwargs: TinyDataset(),
    )
    monkeypatch.setattr(
        trainer_module,
        "build_world_model",
        lambda config: TinyGaussianModel(),
    )
    cfg = _config(tmp_path, "local_rssm.yaml")
    cfg["training"]["epochs"] = 1
    out_dir = tmp_path / "run_local"
    trainer = WorldModelTrainer(cfg, out_dir, device="cpu")
    assert trainer.train() == "complete"
    line = json.loads((out_dir / "metrics.jsonl").read_text().splitlines()[0])
    assert line["epoch"] == 1
    assert "train_kl_local" in line
    assert "val_kl_local" in line
    assert "val_forecast_nll" in line
    assert "val_forecast_mse" in line
    assert "val_forecast_mae" in line


def test_a2_trainer_smoke(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        trainer_module,
        "create_dataset",
        lambda config, split, **kwargs: TinyDataset(),
    )
    monkeypatch.setattr(
        trainer_module,
        "build_world_model",
        lambda config: TinyA2Model(),
    )
    cfg = _config(tmp_path, "a2_gaussian.yaml")
    cfg["training"]["epochs"] = 1
    out_dir = tmp_path / "run_a2"
    trainer = WorldModelTrainer(cfg, out_dir, device="cpu")
    assert trainer.train() == "complete"
    line = json.loads((out_dir / "metrics.jsonl").read_text().splitlines()[0])
    assert "val_forecast_crps" in line
    assert "val_forecast_nll" in line
    assert "val_region_crps" in line
    assert "best_region_epoch" in line
    assert (out_dir / "best_region.pt").exists()
    assert not any(key.startswith("val_kl_") for key in line)


def test_a2_regional_gaussian_crps_trainer_smoke(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(
        trainer_module,
        "create_dataset",
        lambda config, split, **kwargs: TinyDataset(),
    )
    monkeypatch.setattr(
        trainer_module,
        "build_world_model",
        lambda config: TinyA2Model(),
    )
    cfg = _config(tmp_path, "a2_gaussian.yaml")
    cfg["training"]["epochs"] = 1
    cfg["training"]["lambda_region"] = 0.1
    cfg["training"]["region_loss_scales"] = [4, 8]
    out_dir = tmp_path / "run_a2_region"
    trainer = WorldModelTrainer(cfg, out_dir, device="cpu")
    assert trainer.train() == "complete"
    line = json.loads((out_dir / "metrics.jsonl").read_text().splitlines()[0])
    assert "train_region_loss" in line
    assert "train_region_loss_r4" in line
    assert "train_region_loss_r8" in line


def test_validation_mixture_metrics_and_rng_isolation(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(
        trainer_module,
        "create_dataset",
        lambda config, split, **kwargs: TinyDataset(),
    )
    model = AlternatingGaussianModel()
    monkeypatch.setattr(
        trainer_module,
        "build_world_model",
        lambda config: model,
    )
    cfg = _config(tmp_path, "local_rssm.yaml")
    cfg["training"]["val_mc_samples"] = 2
    trainer = WorldModelTrainer(cfg, tmp_path / "run_mc_val", device="cpu")

    torch.manual_seed(1234)
    rng_before = torch.get_rng_state().clone()
    val = trainer.validate()
    rng_after = torch.get_rng_state()
    assert torch.equal(rng_before, rng_after)
    # 4 validation batches x 2 complete stochastic rollouts.
    assert model.calls == 8

    dataset = TinyDataset()
    target = dataset.targets.permute(0, 2, 1, 3, 4).float()
    mask = dataset.tmasks.permute(0, 2, 1, 3, 4)
    base = torch.sigmoid(dataset.inputs[:, :, -1:]).permute(
        0, 2, 1, 3, 4
    ).expand(8, 12, 1, 8, 8)
    mixture_mean = base + 0.5
    expected_mse = masked_mse(mixture_mean, target, mask).item()
    expected_mae = masked_mae(mixture_mean, target, mask).item()
    component_means = torch.stack([base, base + 1.0], dim=0)
    component_logvars = torch.zeros_like(component_means)
    mixture_nll = mixture_gaussian_nll(
        target, component_means, component_logvars
    )
    nll_frame, nll_valid = per_frame_masked_mean(mixture_nll, mask)
    expected_nll = average_valid_frames(nll_frame, nll_valid).item()

    assert abs(val["forecast_mse"] - expected_mse) < 1e-6
    assert abs(val["forecast_mae"] - expected_mae) < 1e-6
    assert abs(val["forecast_nll"] - expected_nll) < 1e-6
    assert math.isfinite(val["forecast_crps"])
    # Var_s(component means) = 0.25; mean decoder variance = 1.
    assert abs(val["forecast_latent_variance"] - 0.25) < 1e-6
    assert abs(val["forecast_decoder_variance"] - 1.0) < 1e-6
    assert abs(val["forecast_total_variance"] - 1.25) < 1e-6


def test_local_trainer_init_from_checkpoint(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        trainer_module,
        "create_dataset",
        lambda config, split, **kwargs: TinyDataset(),
    )
    monkeypatch.setattr(
        trainer_module,
        "build_world_model",
        lambda config: TinyGaussianModel(),
    )
    cfg = _config(tmp_path, "local_rssm.yaml")
    cfg["training"]["epochs"] = 1
    source = TinyGaussianModel()
    with torch.no_grad():
        source.bias.fill_(0.25)
    init_path = tmp_path / "stage_a.pt"
    torch.save({"model": source.state_dict()}, init_path)

    out_dir = tmp_path / "run_init"
    trainer = WorldModelTrainer(
        cfg, out_dir, device="cpu", init_from=init_path
    )
    assert torch.allclose(trainer.model.bias, torch.tensor([0.25]))
    assert trainer.train() == "complete"
    meta = json.loads((out_dir / "run_meta.json").read_text())
    assert meta["init_from"] == str(init_path.resolve())


def test_hierarchical_trainer_smoke(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        trainer_module,
        "create_dataset",
        lambda config, split, **kwargs: TinyDataset(),
    )
    monkeypatch.setattr(
        trainer_module,
        "build_world_model",
        lambda config: TinyHierarchicalModel(),
    )
    cfg = _config(tmp_path, "hierarchical_rssm.yaml")
    cfg["training"]["epochs"] = 1
    out_dir = tmp_path / "run_hierarchical"
    trainer = WorldModelTrainer(cfg, out_dir, device="cpu")
    assert trainer.train() == "complete"
    line = json.loads((out_dir / "metrics.jsonl").read_text().splitlines()[0])
    assert line["epoch"] == 1
    assert "val_kl_global" in line
    assert "val_kl_local" in line
    assert "val_kl_used" in line
    assert "val_kl_total_per_dim" in line


def test_hierarchical_regional_crps_trainer_smoke(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(
        trainer_module,
        "create_dataset",
        lambda config, split, **kwargs: TinyDataset(),
    )
    monkeypatch.setattr(
        trainer_module,
        "build_world_model",
        lambda config: TinyHierarchicalModel(),
    )
    cfg = _config(tmp_path, "hierarchical_rssm.yaml")
    cfg["training"]["epochs"] = 1
    cfg["training"]["train_mc_samples"] = 2
    cfg["training"]["lambda_region"] = 0.1
    cfg["training"]["region_loss_scales"] = [4, 8]
    out_dir = tmp_path / "run_region"
    trainer = WorldModelTrainer(cfg, out_dir, device="cpu")
    assert trainer.train() == "complete"
    line = json.loads((out_dir / "metrics.jsonl").read_text().splitlines()[0])
    assert "train_region_loss" in line
    assert "train_region_loss_r4" in line
    assert "train_region_loss_r8" in line
