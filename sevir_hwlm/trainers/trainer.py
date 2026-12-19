"""Trainer for deterministic and local-Gaussian latent world models."""

from __future__ import annotations

import json
import math
import random
import shutil
import signal
import time
import uuid
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler

from ..config import save_config
from ..data.datamodule import collate_batch, create_dataset
from ..losses.gaussian_nll import masked_gaussian_nll
from ..losses.masked import (
    average_valid_frames,
    forecast_deterministic_loss,
    masked_mae,
    masked_mse,
    per_frame_masked_mean,
)
from ..metrics.probabilistic import (
    ensemble_crps,
    gaussian_crps,
    gaussian_mixture_crps,
    gaussian_mixture_crps_u_statistic,
    regional_gaussian_mixture_moments,
    regional_mean,
)
from ..models.gaussian import clamp_logvar
from ..models.world_model import build_world_model, load_stage_a_weights
from .checkpoint import (
    atomic_torch_save,
    capture_rng_state,
    get_git_commit,
    load_torch_state,
    make_fingerprint,
    restore_rng_state,
    sha256_file,
)
from .scheduler import WarmupCosineLR

CHECKPOINT_VERSION = 1


class EpochPermutationSampler(Sampler[int]):
    """Epoch-seeded permutation sampler with resumable batch offsets."""

    def __init__(self, num_samples: int, seed: int, batch_size: int) -> None:
        if num_samples <= 0:
            raise ValueError("num_samples must be positive")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.num_samples = int(num_samples)
        self.seed = int(seed)
        self.batch_size = int(batch_size)
        self.epoch = 0
        self.offset_batches = 0
        self._indices: list[int] = []
        self.set_epoch(0, 0)

    def set_epoch(self, epoch: int, offset_batches: int = 0) -> None:
        if offset_batches < 0:
            raise ValueError("offset_batches must be non-negative")
        self.epoch = int(epoch)
        self.offset_batches = int(offset_batches)
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        permutation = torch.randperm(self.num_samples, generator=generator).tolist()
        start = min(self.offset_batches * self.batch_size, self.num_samples)
        self._indices = permutation[start:]

    def __iter__(self) -> Iterator[int]:
        return iter(self._indices)

    def __len__(self) -> int:
        return len(self._indices)


class PreemptionFlag:
    """SIGUSR1 handler that only sets a flag; the trainer saves at a safe point."""

    def __init__(self) -> None:
        self._requested = False
        self.installed = False

    def install(self) -> None:
        if not hasattr(signal, "SIGUSR1"):
            return

        def _handler(signum, frame):  # noqa: ANN001, ARG001
            self._requested = True

        signal.signal(signal.SIGUSR1, _handler)
        self.installed = True

    @property
    def requested(self) -> bool:
        return self._requested


class WorldModelTrainer:
    def __init__(
        self,
        config: Mapping[str, Any],
        output_dir: str | Path,
        *,
        device: str | None = None,
        init_from: str | Path | None = None,
    ) -> None:
        self.config = dict(config)
        self.training = dict(self.config["training"])
        self.data_cfg = dict(self.config["data"])
        self.model_cfg = dict(self.config["model"])
        self._validate_supported_config()

        self.output_dir = Path(output_dir)
        self.init_from = Path(init_from).resolve() if init_from is not None else None
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.output_dir / "metrics.jsonl"
        self.latest_path = self.output_dir / "latest.pt"
        self.best_path = self.output_dir / "best.pt"
        self.best_region_path = self.output_dir / "best_region.pt"

        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.seed = int(self.config.get("seed", 0))
        self.epochs = int(self.training.get("epochs", 80))
        self.batch_size = int(self.training.get("batch_size", 4))
        self.num_workers = int(self.training.get("num_workers", 4))
        self.learning_rate = float(self.training.get("learning_rate", 1e-4))
        self.weight_decay = float(self.training.get("weight_decay", 0.0))
        self.grad_clip = float(self.training.get("gradient_clip", 1.0))
        self.warmup_epochs = int(self.training.get("warmup_epochs", 0))
        self.patience = int(self.training.get("early_stopping_patience", 12))
        self.use_amp = bool(self.training.get("amp", True)) and self.device.type == "cuda"
        self.mse_weight = float(self.training.get("mse_weight", 1.0))
        self.mae_weight = float(self.training.get("mae_weight", 1.0))
        self.lambda_recon = float(self.training.get("lambda_recon", 0.0))
        self.log_every_steps = int(self.training.get("log_every_steps", 50))
        self.input_modalities = tuple(
            self.data_cfg.get("input_modalities", ("vil", "ir069", "ir107"))
        )
        self.reconstruction = bool(self.model_cfg.get("reconstruction", True))
        self.loss_mode = str(self.training.get("loss_mode", "mse_mae"))
        self.use_a2_gaussian = bool(
            self.model_cfg.get("use_a2_gaussian", False)
        )
        self.kl_beta_max = float(self.training.get("kl_beta_max", 0.0))
        self.kl_warmup_epochs = int(self.training.get("kl_warmup_epochs", 0))
        self.kl_free_nats = float(self.training.get("kl_free_nats", 0.0))
        self.kl_reduction = str(self.training.get("kl_reduction", "mean"))
        self.val_mc_samples = int(self.training.get("val_mc_samples", 1))
        if self.val_mc_samples <= 0:
            raise ValueError("training.val_mc_samples must be positive")
        self.validation_seed = int(
            self.training.get("validation_seed", self.seed + 100003)
        )
        self.train_mc_samples = int(
            self.training.get("train_mc_samples", 1)
        )
        if self.train_mc_samples <= 0:
            raise ValueError("training.train_mc_samples must be positive")
        self.lambda_region = float(self.training.get("lambda_region", 0.0))
        self.region_loss_scales = [
            int(value)
            for value in self.training.get(
                "region_loss_scales", [8, 32, 64]
            )
        ]
        region_weights = self.training.get("region_loss_weights")
        if region_weights is None:
            self.region_loss_weights = [
                1.0 for _ in self.region_loss_scales
            ]
        else:
            self.region_loss_weights = [
                float(value) for value in region_weights
            ]
        if len(self.region_loss_weights) != len(self.region_loss_scales):
            raise ValueError(
                "region_loss_weights must match region_loss_scales"
            )
        self.region_loss_type = str(
            self.training.get("regional_crps_type", "u_statistic")
        )
        if self.region_loss_type not in {
            "u_statistic",
            "finite_mixture",
            "gaussian",
        }:
            raise ValueError("training.regional_crps_type is invalid")
        self.regional_selection_scales = [
            int(value)
            for value in self.training.get(
                "regional_selection_scales", [8, 32, 64]
            )
        ]
        if any(scale <= 0 for scale in self.regional_selection_scales):
            raise ValueError(
                "training.regional_selection_scales must be positive"
            )

        self._set_seed()

        max_train = self.training.get("max_train_windows")
        max_val = self.training.get("max_val_windows")
        self.train_dataset = create_dataset(
            self.config,
            "train",
            max_windows=int(max_train) if max_train is not None else None,
            seed=self.seed,
        )
        self.val_dataset = create_dataset(
            self.config,
            "val",
            max_windows=int(max_val) if max_val is not None else None,
            seed=self.seed,
        )
        if len(self.train_dataset) == 0:
            raise ValueError("training split is empty")
        if len(self.val_dataset) == 0:
            raise ValueError("validation split is empty")

        self.steps_per_epoch = math.ceil(len(self.train_dataset) / self.batch_size)
        self.total_steps = self.epochs * self.steps_per_epoch
        self.train_sampler = EpochPermutationSampler(
            len(self.train_dataset), self.seed, self.batch_size
        )
        pin_memory = self.device.type == "cuda"
        loader_kwargs: dict[str, Any] = {}
        if self.num_workers > 0:
            loader_kwargs["persistent_workers"] = True
            loader_kwargs["prefetch_factor"] = 2
        self._data_generator = torch.Generator()
        self._data_generator.manual_seed(self.seed)
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            sampler=self.train_sampler,
            num_workers=self.num_workers,
            pin_memory=pin_memory,
            collate_fn=collate_batch,
            generator=self._data_generator,
            **loader_kwargs,
        )
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=pin_memory,
            collate_fn=collate_batch,
            generator=torch.Generator().manual_seed(self.seed + 1),
            **loader_kwargs,
        )

        self.model = build_world_model(self.config).to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        self.scheduler = WarmupCosineLR(
            self.optimizer,
            total_steps=self.total_steps,
            warmup_steps=self.warmup_epochs * self.steps_per_epoch,
            base_lr=self.learning_rate,
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        self.data_hashes = self._compute_data_hashes()
        self.fingerprint = make_fingerprint(self.config, {"data_hashes": self.data_hashes})
        self.preemption = PreemptionFlag()

        self.epoch = 0
        self.batches_done = 0
        self.global_step = 0
        self.total_batches_read = 0
        self.skipped_optimizer_steps = 0
        self.nonfinite_grad_steps = 0
        self.best_metric = float("inf")
        self.best_epoch = -1
        self.best_region_metric = float("inf")
        self.best_region_epoch = -1
        self.epochs_without_improvement = 0
        self.finished = False
        self.run_id = ""
        self._load_or_init()

    # --------------------------------------------------------------- setup
    def _validate_supported_config(self) -> None:
        if self.model_cfg.get("input_mask_channels", False):
            raise NotImplementedError("mask input channels are not implemented yet")
        local = bool(self.model_cfg.get("use_local_gaussian", False))
        use_global = bool(self.model_cfg.get("use_global_gaussian", False))
        use_a2 = bool(self.model_cfg.get("use_a2_gaussian", False))
        if use_global and not local:
            raise ValueError(
                "hierarchical Gaussian requires use_local_gaussian: true"
            )
        loss_mode = str(self.training.get("loss_mode", "mse_mae"))
        if self.training.get("kl_reduction", "mean") not in {"sum", "mean"}:
            raise ValueError("training.kl_reduction must be 'sum' or 'mean'")
        if use_a2 and (local or use_global):
            raise ValueError(
                "A2 Gaussian requires use_local_gaussian=false and "
                "use_global_gaussian=false"
            )
        if use_a2 and loss_mode != "gaussian_nll":
            raise ValueError("A2 Gaussian requires training.loss_mode='gaussian_nll'")
        if local and use_a2:
            raise ValueError("use_local_gaussian and use_a2_gaussian are exclusive")
        if local and not use_a2 and loss_mode != "nll_kl":
            raise ValueError(
                "local Gaussian RSSM requires training.loss_mode='nll_kl'"
            )
        if not local and not use_a2 and loss_mode != "mse_mae":
            raise ValueError(
                "deterministic Stage A requires training.loss_mode='mse_mae'"
            )
        train_mc = int(self.training.get("train_mc_samples", 1))
        if train_mc <= 0:
            raise ValueError("training.train_mc_samples must be positive")
        lambda_region = float(self.training.get("lambda_region", 0.0))
        if use_a2 and train_mc != 1:
            raise ValueError("A2 requires training.train_mc_samples=1")
        if lambda_region > 0 and local and train_mc < 2:
            raise ValueError(
                "stochastic regional CRPS requires training.train_mc_samples>=2"
            )
        if self.data_cfg.get("target_modality", "vil") != "vil":
            raise ValueError("v1 only supports VIL as the target modality")
        target = self.data_cfg.get("target_modality", "vil")
        if bool(self.model_cfg.get("reconstruction", True)) and target not in tuple(
            self.data_cfg.get("input_modalities", ("vil", "ir069", "ir107"))
        ):
            raise ValueError("reconstruction requires the target modality as an input")

    def _set_seed(self) -> None:
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

    def _compute_data_hashes(self) -> dict[str, str | None]:
        manifest_dir = Path(self.data_cfg["manifest_dir"])
        candidates = {
            "events": manifest_dir / "events.csv",
            "windows": manifest_dir / "windows.csv",
            "summary": manifest_dir / "summary.json",
            "ir_stats": Path(self.data_cfg.get("ir_stats_path", "")),
        }
        hashes: dict[str, str | None] = {}
        for name, path in candidates.items():
            if str(path) and path.is_file():
                hashes[name] = sha256_file(path)
            else:
                hashes[name] = None
        return hashes

    # --------------------------------------------------------------- checkpoint
    def _checkpoint_state(self) -> dict[str, Any]:
        return {
            "format_version": CHECKPOINT_VERSION,
            "run_id": self.run_id,
            "fingerprint": self.fingerprint,
            "config": self.config,
            "data_hashes": self.data_hashes,
            "git_commit": get_git_commit(Path(__file__).resolve().parents[2]),
            "epoch": self.epoch,
            "batches_done": self.batches_done,
            "global_step": self.global_step,
            "total_batches_read": self.total_batches_read,
            "skipped_optimizer_steps": self.skipped_optimizer_steps,
            "nonfinite_grad_steps": self.nonfinite_grad_steps,
            "best_metric": self.best_metric,
            "best_epoch": self.best_epoch,
            "best_region_metric": self.best_region_metric,
            "best_region_epoch": self.best_region_epoch,
            "epochs_without_improvement": self.epochs_without_improvement,
            "finished": self.finished,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict() if self.use_amp else None,
            "rng": capture_rng_state(),
            "saved_at": time.time(),
        }

    def _save_latest(self) -> None:
        atomic_torch_save(self._checkpoint_state(), self.latest_path)

    def _save_best(self) -> None:
        atomic_torch_save(self._checkpoint_state(), self.best_path)

    def _save_best_region(self) -> None:
        atomic_torch_save(self._checkpoint_state(), self.best_region_path)

    def _new_run_metadata(self) -> None:
        now = datetime.now(timezone.utc).isoformat()
        self.run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
        save_config(self.config, self.output_dir / "config.yaml")
        summary = Path(self.data_cfg["manifest_dir"]) / "summary.json"
        if summary.is_file():
            shutil.copyfile(summary, self.output_dir / "manifest_summary.json")
        meta = {
            "run_id": self.run_id,
            "created_at": now,
            "git_commit": get_git_commit(Path(__file__).resolve().parents[2]),
            "torch_version": torch.__version__,
            "device": str(self.device),
            "data_hashes": self.data_hashes,
            "fingerprint": self.fingerprint,
            "init_from": str(self.init_from) if self.init_from is not None else None,
        }
        with open(self.output_dir / "run_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    def _load_stage_a_init(self) -> None:
        if self.init_from is None:
            return
        if not self.init_from.is_file():
            raise FileNotFoundError(f"init checkpoint not found: {self.init_from}")
        checkpoint = load_torch_state(self.init_from)
        if "model" not in checkpoint:
            raise RuntimeError("init checkpoint does not contain a model state")
        missing = load_stage_a_weights(self.model, checkpoint["model"])
        print(
            f"initialized model from {self.init_from}; "
            f"{len(missing)} newly initialized keys",
            flush=True,
        )

    def _load_or_init(self) -> None:
        if self.latest_path.exists():
            if self.init_from is not None:
                print(
                    "latest checkpoint found; ignoring --init-from for resumed run",
                    flush=True,
                )
            checkpoint = load_torch_state(self.latest_path)
            if checkpoint.get("format_version") != CHECKPOINT_VERSION:
                raise RuntimeError("unsupported checkpoint format version")
            if checkpoint.get("fingerprint") != self.fingerprint:
                raise RuntimeError(
                    "checkpoint fingerprint differs from the current config/data. "
                    "Use a new output directory or restore the original config."
                )
            self.run_id = str(checkpoint.get("run_id", ""))
            self.model.load_state_dict(checkpoint["model"])
            self.optimizer.load_state_dict(checkpoint["optimizer"])
            self._move_optimizer_state_to_device()
            self.scheduler.load_state_dict(checkpoint["scheduler"])
            if self.use_amp and checkpoint.get("scaler") is not None:
                self.scaler.load_state_dict(checkpoint["scaler"])
            self.epoch = int(checkpoint["epoch"])
            self.batches_done = int(checkpoint["batches_done"])
            self.global_step = int(checkpoint["global_step"])
            self.total_batches_read = int(
                checkpoint.get("total_batches_read", self.global_step)
            )
            self.skipped_optimizer_steps = int(
                checkpoint.get("skipped_optimizer_steps", 0)
            )
            self.nonfinite_grad_steps = int(
                checkpoint.get("nonfinite_grad_steps", 0)
            )
            if self.scheduler.step_count != self.global_step:
                raise RuntimeError("scheduler step count and global_step disagree")
            self.best_metric = float(checkpoint.get("best_metric", float("inf")))
            self.best_epoch = int(checkpoint.get("best_epoch", -1))
            self.best_region_metric = float(
                checkpoint.get("best_region_metric", float("inf"))
            )
            self.best_region_epoch = int(
                checkpoint.get("best_region_epoch", -1)
            )
            self.epochs_without_improvement = int(
                checkpoint.get("epochs_without_improvement", 0)
            )
            self.finished = bool(checkpoint.get("finished", False))
            restore_rng_state(checkpoint["rng"])
            print(
                f"resumed run {self.run_id} at epoch {self.epoch} "
                f"batch {self.batches_done}/{self.steps_per_epoch} "
                f"global_step {self.global_step}",
                flush=True,
            )
        else:
            self._load_stage_a_init()
            self._new_run_metadata()
            print(f"starting run {self.run_id} in {self.output_dir}", flush=True)

    def _move_optimizer_state_to_device(self) -> None:
        for state in self.optimizer.state.values():
            for key, value in list(state.items()):
                if torch.is_tensor(value):
                    state[key] = value.to(self.device)

    # --------------------------------------------------------------- batch helpers
    def _to_device(self, batch: Mapping[str, Any]) -> dict[str, Any]:
        return {
            key: value.to(self.device, non_blocking=True)
            if torch.is_tensor(value)
            else value
            for key, value in batch.items()
        }

    def _autocast(self):
        if self.use_amp:
            return torch.amp.autocast(device_type="cuda", dtype=torch.float16)
        return nullcontext()

    def _model_inputs(self, batch: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        return {m: batch[f"{m}_input"] for m in self.input_modalities}

    def _kl_beta(self) -> float:
        if self.loss_mode != "nll_kl" or self.kl_beta_max <= 0:
            return 0.0
        if self.kl_warmup_epochs <= 0:
            return self.kl_beta_max
        warmup_steps = self.kl_warmup_epochs * self.steps_per_epoch
        if warmup_steps <= 0:
            return self.kl_beta_max
        return self.kl_beta_max * min(1.0, self.global_step / float(warmup_steps))

    def _loss_terms(
        self,
        out: Mapping[str, torch.Tensor],
        batch: Mapping[str, Any],
        include_recon: bool,
        kl_beta: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        target = batch["vil_target"].permute(0, 2, 1, 3, 4)
        target_mask = batch["vil_target_mask"].permute(0, 2, 1, 3, 4)
        if self.loss_mode == "mse_mae":
            forecast = forecast_deterministic_loss(
                out["pred_mean"],
                target,
                target_mask,
                mse_weight=self.mse_weight,
                mae_weight=self.mae_weight,
            )
            total = forecast["total"]
            terms = {
                "forecast_mse": forecast["mse"],
                "forecast_mae": forecast["mae"],
                "forecast_total": forecast["total"],
            }
            if include_recon and self.reconstruction:
                if "recon_mean" not in out:
                    raise RuntimeError("model did not return reconstruction predictions")
                recon_target = batch["vil_input"].permute(0, 2, 1, 3, 4)
                recon_mask = batch["vil_input_mask"].permute(0, 2, 1, 3, 4)
                recon = forecast_deterministic_loss(
                    out["recon_mean"],
                    recon_target,
                    recon_mask,
                    mse_weight=self.mse_weight,
                    mae_weight=self.mae_weight,
                )
                total = total + self.lambda_recon * recon["total"]
                terms.update(
                    {
                        "recon_mse": recon["mse"],
                        "recon_mae": recon["mae"],
                        "recon_total": recon["total"],
                    }
                )
            terms["total"] = total
            return terms

        if "pred_logvar" not in out:
            raise RuntimeError("local Gaussian model did not return pred_logvar")
        forecast_nll = masked_gaussian_nll(
            out["pred_mean"], out["pred_logvar"], target, target_mask
        )
        forecast_mse = masked_mse(out["pred_mean"], target, target_mask)
        forecast_mae = masked_mae(out["pred_mean"], target, target_mask)
        total = forecast_nll
        terms = {
            "forecast_nll": forecast_nll,
            "forecast_mse": forecast_mse,
            "forecast_mae": forecast_mae,
            "forecast_total": forecast_nll,
        }
        if include_recon and self.reconstruction:
            if "recon_mean" not in out or "recon_logvar" not in out:
                raise RuntimeError("model did not return reconstruction distribution")
            recon_target = batch["vil_input"].permute(0, 2, 1, 3, 4)
            recon_mask = batch["vil_input_mask"].permute(0, 2, 1, 3, 4)
            recon_nll = masked_gaussian_nll(
                out["recon_mean"], out["recon_logvar"], recon_target, recon_mask
            )
            total = total + self.lambda_recon * recon_nll
            terms["recon_nll"] = recon_nll
            terms["recon_total"] = recon_nll
        if "kl_global_per_step" in out and "kl_total_per_step" in out:
            kl_global_step = out["kl_global_per_step"]
            kl_local_step = out["kl_local_per_step"]
            kl_total_step = out["kl_total_per_step"]
            kl_step = (
                out["kl_total_per_dim"]
                if self.kl_reduction == "mean"
                else kl_total_step
            )
            kl_raw = kl_step.mean()
            kl_used = (
                torch.clamp(kl_step - self.kl_free_nats, min=0.0).mean()
                if self.kl_free_nats > 0
                else kl_raw
            )
            total = total + float(kl_beta) * kl_used
            terms["kl_global"] = kl_global_step.mean()
            terms["kl_local"] = kl_local_step.mean()
            terms["kl_total"] = kl_total_step.mean()
            if "kl_global_per_dim" in out:
                terms["kl_global_per_dim"] = out["kl_global_per_dim"].mean()
            if "kl_local_per_dim" in out:
                terms["kl_local_per_dim"] = out["kl_local_per_dim"].mean()
            if "kl_total_per_dim" in out:
                terms["kl_total_per_dim"] = out["kl_total_per_dim"].mean()
            terms["kl_used"] = kl_used
        elif "kl_local_per_step" in out:
            kl_sum_step = out["kl_local_per_step"]
            kl_step = (
                out["kl_local_per_dim"]
                if self.kl_reduction == "mean"
                else kl_sum_step
            )
            kl_raw = kl_step.mean()
            kl_used = (
                torch.clamp(kl_step - self.kl_free_nats, min=0.0).mean()
                if self.kl_free_nats > 0
                else kl_raw
            )
            total = total + float(kl_beta) * kl_used
            terms["kl_local"] = kl_raw
            terms["kl_local_sum"] = kl_sum_step.mean()
            if "kl_local_per_dim" in out:
                terms["kl_local_per_dim"] = out["kl_local_per_dim"].mean()
            terms["kl_used"] = kl_used
        terms["total"] = total
        return terms

    def _regional_loss(
        self,
        outs: list[Mapping[str, torch.Tensor]],
        batch: Mapping[str, Any],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Differentiable multi-scale regional CRPS supervision."""
        target = batch["vil_target"].permute(0, 2, 1, 3, 4).float()
        target_mask = batch["vil_target_mask"].permute(0, 2, 1, 3, 4).bool()
        if len(outs) < 2 and not self.use_a2_gaussian:
            raise ValueError(
                "regional U-statistic loss requires at least two rollouts"
            )
        component_means = torch.stack(
            [out["pred_mean"].float() for out in outs], dim=0
        )
        component_logvars = torch.stack(
            [out["pred_logvar"].float() for out in outs], dim=0
        )
        total = target.new_zeros(())
        per_scale: dict[str, torch.Tensor] = {}
        for scale, weight in zip(
            self.region_loss_scales, self.region_loss_weights
        ):
            moments = regional_gaussian_mixture_moments(
                component_means,
                component_logvars,
                target_mask,
                scale,
                return_components=True,
            )
            target_region, counts = regional_mean(
                target, target_mask, scale
            )
            region_means = moments["component_means"]
            region_vars = moments["component_vars"]
            if self.use_a2_gaussian:
                losses = gaussian_mixture_crps(
                    target_region, region_means, region_vars
                )
            elif self.region_loss_type == "finite_mixture":
                losses = gaussian_mixture_crps(
                    target_region, region_means, region_vars
                )
            else:
                losses = gaussian_mixture_crps_u_statistic(
                    target_region, region_means, region_vars
                )
            valid = counts > 0
            if bool(valid.any().item()):
                loss_scale = (losses * valid).sum() / valid.sum()
            else:
                loss_scale = losses.sum() * 0.0
            per_scale[f"region_loss_r{scale}"] = loss_scale
            total = total + float(weight) * loss_scale
        return total, per_scale

    def _regional_selection_terms(
        self,
        component_means: torch.Tensor,
        component_logvars: torch.Tensor,
        target: torch.Tensor,
        target_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Validation regional mixture CRPS used for an auxiliary checkpoint."""
        terms: dict[str, torch.Tensor] = {}
        losses = []
        for scale in self.regional_selection_scales:
            moments = regional_gaussian_mixture_moments(
                component_means,
                component_logvars,
                target_mask,
                scale,
                return_components=True,
            )
            target_region, counts = regional_mean(
                target, target_mask, scale
            )
            losses_scale = gaussian_mixture_crps(
                target_region,
                moments["component_means"],
                moments["component_vars"],
            )
            valid = counts > 0
            if bool(valid.any().item()):
                loss = (losses_scale * valid).sum() / valid.sum()
            else:
                loss = losses_scale.sum() * 0.0
            terms[f"region_crps_r{scale}"] = loss
            losses.append(loss)
        terms["region_crps"] = (
            torch.stack(losses).mean()
            if losses
            else target.new_zeros(())
        )
        return terms

    # --------------------------------------------------------------- loops
    @torch.no_grad()
    def _validate_deterministic(self) -> dict[str, float]:
        self.model.eval()
        sums: dict[str, float] = {}
        n_samples = 0
        for batch in self.val_loader:
            batch = self._to_device(batch)
            with self._autocast():
                out = self.model(**self._model_inputs(batch), reconstruct=False)
                terms = self._loss_terms(
                    out, batch, include_recon=False, kl_beta=0.0
                )
            bs = int(batch["vil_target"].shape[0])
            for key, value in terms.items():
                sums[key] = sums.get(key, 0.0) + float(value.item()) * bs
            n_samples += bs
        self.model.train()
        return {key: value / max(n_samples, 1) for key, value in sums.items()}

    @torch.no_grad()
    def _validate_a2(self) -> dict[str, float]:
        """Analytic Gaussian validation for A2; no repeated backbone forward."""
        self.model.eval()
        sums: dict[str, float] = {}
        n_samples = 0
        for batch in self.val_loader:
            batch = self._to_device(batch)
            with self._autocast():
                out = self.model(**self._model_inputs(batch), reconstruct=False)
                terms = self._loss_terms(
                    out, batch, include_recon=False, kl_beta=0.0
                )
                target = batch["vil_target"].permute(0, 2, 1, 3, 4).float()
                target_mask = batch["vil_target_mask"].permute(0, 2, 1, 3, 4)
                crps = gaussian_crps(
                    target,
                    out["pred_mean"].float(),
                    out["pred_logvar"].float(),
                )
                crps_frame, crps_valid = per_frame_masked_mean(
                    crps, target_mask
                )
                terms["forecast_crps"] = average_valid_frames(
                    crps_frame, crps_valid
                )
                terms.update(
                    self._regional_selection_terms(
                        out["pred_mean"].float().unsqueeze(0),
                        clamp_logvar(out["pred_logvar"].float()).unsqueeze(0),
                        target,
                        target_mask,
                    )
                )
            bs = int(target.shape[0])
            for key, value in terms.items():
                sums[key] = sums.get(key, 0.0) + float(value.item()) * bs
            n_samples += bs
        self.model.train()
        return {key: value / max(n_samples, 1) for key, value in sums.items()}

    @torch.no_grad()
    def _validate_probabilistic(self) -> dict[str, float]:
        """Validate with multiple complete stochastic rollouts.

        The predictive mixture mean is the mean of component means, mixture
        NLL is computed with logsumexp, and CRPS is the pooled ensemble CRPS
        over sampled decoder fields.  Validation uses a fixed seed without
        consuming the training RNG state.
        """
        rng_state = capture_rng_state()
        self.model.eval()
        sums: dict[str, float] = {}
        n_samples = 0
        try:
            random.seed(self.validation_seed)
            np.random.seed(self.validation_seed)
            torch.manual_seed(self.validation_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(self.validation_seed)
            for batch in self.val_loader:
                batch = self._to_device(batch)
                target = batch["vil_target"].permute(0, 2, 1, 3, 4).float()
                target_mask = batch["vil_target_mask"].permute(0, 2, 1, 3, 4)
                mean_sum = torch.zeros_like(target)
                mean_sq_sum = torch.zeros_like(target)
                decoder_var_sum = torch.zeros_like(target)
                logsumexp = None
                field_samples = torch.empty(
                    (self.val_mc_samples, *target.shape),
                    device=self.device,
                    dtype=torch.float32,
                )
                region_components = {
                    scale: {"means": [], "vars": []}
                    for scale in self.regional_selection_scales
                }
                kl_sums: dict[str, float] = {}
                for sample in range(self.val_mc_samples):
                    with self._autocast():
                        out = self.model(
                            **self._model_inputs(batch), reconstruct=False
                        )
                    pred_mean = out["pred_mean"].float()
                    pred_logvar = clamp_logvar(out["pred_logvar"].float())
                    for scale in self.regional_selection_scales:
                        moments = regional_gaussian_mixture_moments(
                            pred_mean.unsqueeze(0),
                            pred_logvar.unsqueeze(0),
                            target_mask,
                            scale,
                            return_components=True,
                        )
                        region_components[scale]["means"].append(
                            moments["component_means"][0]
                        )
                        region_components[scale]["vars"].append(
                            moments["component_vars"][0]
                        )
                    mean_sum += pred_mean
                    mean_sq_sum += pred_mean.pow(2)
                    decoder_var_sum += torch.exp(pred_logvar)
                    component_nll = 0.5 * (
                        pred_logvar
                        + (target - pred_mean).pow(2) * torch.exp(-pred_logvar)
                    )
                    logsumexp = (
                        -component_nll
                        if logsumexp is None
                        else torch.logaddexp(logsumexp, -component_nll)
                    )
                    field_samples[sample] = pred_mean + torch.exp(
                        0.5 * pred_logvar
                    ) * torch.randn_like(pred_mean)
                    terms = self._loss_terms(
                        out, batch, include_recon=False, kl_beta=0.0
                    )
                    for key, value in terms.items():
                        if key.startswith("kl_"):
                            kl_sums[key] = kl_sums.get(key, 0.0) + float(
                                value.item()
                            )
                mixture_mean = mean_sum / float(self.val_mc_samples)
                mixture_nll = -logsumexp + math.log(float(self.val_mc_samples))
                crps = ensemble_crps(target, field_samples)
                latent_variance = (
                    mean_sq_sum / float(self.val_mc_samples)
                    - mixture_mean.pow(2)
                ).clamp_min(0.0)
                decoder_variance = decoder_var_sum / float(self.val_mc_samples)
                total_variance = latent_variance + decoder_variance
                nll_frame, nll_valid = per_frame_masked_mean(
                    mixture_nll, target_mask
                )
                crps_frame, crps_valid = per_frame_masked_mean(
                    crps, target_mask
                )
                latent_frame, latent_valid = per_frame_masked_mean(
                    latent_variance, target_mask
                )
                decoder_frame, decoder_valid = per_frame_masked_mean(
                    decoder_variance, target_mask
                )
                total_frame, total_valid = per_frame_masked_mean(
                    total_variance, target_mask
                )
                batch_terms = {
                    "forecast_nll": average_valid_frames(
                        nll_frame, nll_valid
                    ),
                    "forecast_crps": average_valid_frames(
                        crps_frame, crps_valid
                    ),
                    "forecast_mse": masked_mse(
                        mixture_mean, target, target_mask
                    ),
                    "forecast_mae": masked_mae(
                        mixture_mean, target, target_mask
                    ),
                    "forecast_latent_variance": average_valid_frames(
                        latent_frame, latent_valid
                    ),
                    "forecast_decoder_variance": average_valid_frames(
                        decoder_frame, decoder_valid
                    ),
                    "forecast_total_variance": average_valid_frames(
                        total_frame, total_valid
                    ),
                }
                batch_terms["forecast_total"] = batch_terms["forecast_nll"]
                region_losses = []
                for scale in self.regional_selection_scales:
                    target_region, counts = regional_mean(
                        target, target_mask, scale
                    )
                    component_region_means = torch.stack(
                        region_components[scale]["means"], dim=0
                    )
                    component_region_vars = torch.stack(
                        region_components[scale]["vars"], dim=0
                    )
                    region_crps = gaussian_mixture_crps(
                        target_region,
                        component_region_means,
                        component_region_vars,
                    )
                    valid = counts > 0
                    if bool(valid.any().item()):
                        loss = (region_crps * valid).sum() / valid.sum()
                    else:
                        loss = region_crps.sum() * 0.0
                    batch_terms[f"region_crps_r{scale}"] = loss
                    region_losses.append(loss)
                batch_terms["region_crps"] = torch.stack(
                    region_losses
                ).mean()
                batch_terms.update(
                    {
                        key: value / float(self.val_mc_samples)
                        for key, value in kl_sums.items()
                    }
                )
                bs = int(target.shape[0])
                for key, value in batch_terms.items():
                    if torch.is_tensor(value):
                        value = float(value.item())
                    sums[key] = sums.get(key, 0.0) + float(value) * bs
                n_samples += bs
        finally:
            restore_rng_state(rng_state)
            self.model.train()
        return {key: value / max(n_samples, 1) for key, value in sums.items()}

    @torch.no_grad()
    def validate(self) -> dict[str, float]:
        if self.use_a2_gaussian:
            return self._validate_a2()
        if bool(self.model_cfg.get("use_local_gaussian", False)):
            return self._validate_probabilistic()
        return self._validate_deterministic()

    def _append_metrics(self, record: Mapping[str, Any]) -> None:
        with open(self.metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(dict(record)) + "\n")

    def train(self) -> str:
        self.preemption.install()
        if self.epoch >= self.epochs or self.finished:
            print(f"run {self.run_id} already completed {self.epoch} epochs", flush=True)
            return "complete"

        start_time = time.time()
        while self.epoch < self.epochs:
            if self.preemption.requested:
                self._save_latest()
                print("SIGUSR1 received; saved checkpoint and exiting", flush=True)
                return "preempted"

            self.train_sampler.set_epoch(self.epoch, self.batches_done)
            self.model.train()
            epoch_train_sums: dict[str, float] = {}
            steps_this_epoch = 0
            epoch_optimizer_updates = 0
            epoch_skipped_steps = 0
            epoch_nonfinite_grad = 0
            epoch_finite_grad_sum = 0.0
            epoch_finite_grad_count = 0
            self.optimizer.zero_grad(set_to_none=True)
            last_log_time = time.time()
            for batch in self.train_loader:
                if self.preemption.requested:
                    self._save_latest()
                    print("SIGUSR1 received; saved checkpoint and exiting", flush=True)
                    return "preempted"

                batch = self._to_device(batch)
                rollout_count = (
                    1 if self.use_a2_gaussian else self.train_mc_samples
                )
                rollout_outs: list[Mapping[str, torch.Tensor]] = []
                rollout_terms: list[dict[str, torch.Tensor]] = []
                with self._autocast():
                    for _ in range(rollout_count):
                        out = self.model(**self._model_inputs(batch))
                        rollout_terms.append(
                            self._loss_terms(
                                out,
                                batch,
                                include_recon=True,
                                kl_beta=self._kl_beta(),
                            )
                        )
                        compact_out = {"pred_mean": out["pred_mean"]}
                        if "pred_logvar" in out:
                            compact_out["pred_logvar"] = out["pred_logvar"]
                        rollout_outs.append(compact_out)
                terms = {
                    key: torch.stack(
                        [term[key] for term in rollout_terms]
                    ).mean()
                    for key in rollout_terms[0]
                }
                if self.lambda_region > 0:
                    region_loss, region_terms = self._regional_loss(
                        rollout_outs, batch
                    )
                    terms["region_loss"] = region_loss
                    terms.update(region_terms)
                    terms["total"] = (
                        terms["total"]
                        + self.lambda_region * region_loss
                    )
                loss = terms["total"]

                if self.use_amp:
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(self.optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.grad_clip
                    )
                    self.scaler.step(self.optimizer)
                    scaler_state = getattr(
                        self.scaler, "_per_optimizer_states", {}
                    ).get(id(self.optimizer), {})
                    found_inf = scaler_state.get(
                        "found_inf_per_device", {}
                    )
                    optimizer_applied = not any(
                        float(value) > 0.0 for value in found_inf.values()
                    )
                    self.scaler.update()
                else:
                    loss.backward()
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.grad_clip
                    )
                    self.optimizer.step()
                    optimizer_applied = True
                self.optimizer.zero_grad(set_to_none=True)
                if torch.isfinite(grad_norm):
                    epoch_finite_grad_sum += float(grad_norm.item())
                    epoch_finite_grad_count += 1
                else:
                    epoch_nonfinite_grad += 1
                    self.nonfinite_grad_steps += 1
                if optimizer_applied:
                    lr = self.scheduler.step()
                    self.global_step += 1
                    epoch_optimizer_updates += 1
                else:
                    lr = self.scheduler.last_lr
                    epoch_skipped_steps += 1
                    self.skipped_optimizer_steps += 1
                self.batches_done += 1
                self.total_batches_read += 1
                steps_this_epoch += 1
                for key, value in terms.items():
                    epoch_train_sums[key] = epoch_train_sums.get(key, 0.0) + float(
                        value.item()
                    )
                if self.log_every_steps > 0 and self.batches_done % self.log_every_steps == 0:
                    now = time.time()
                    message = (
                        f"epoch {self.epoch + 1} batch {self.batches_done}/"
                        f"{self.steps_per_epoch} step {self.global_step} "
                        f"loss={loss.item():.5f} "
                        f"forecast={float(terms['forecast_total'].item()):.5f} "
                    )
                    if "kl_used" in terms:
                        message += f"kl={float(terms['kl_used'].item()):.5f} "
                    if "region_loss" in terms:
                        message += (
                            f"region={float(terms['region_loss'].item()):.5f} "
                        )
                    message += (
                        f"grad={float(grad_norm):.3f} lr={lr:.2e} "
                        f"elapsed={now - last_log_time:.1f}s"
                    )
                    if self.use_amp and not optimizer_applied:
                        message += " amp_skip"
                    print(message, flush=True)
                    last_log_time = now

            # Training for this epoch is complete.  Under preemption, skip
            # validation and checkpoint the completed epoch rather than spend
            # the grace period on evaluation.
            if self.preemption.requested:
                self.epoch += 1
                self.batches_done = 0
                self._save_latest()
                print("SIGUSR1 received after epoch training; saved checkpoint", flush=True)
                return "preempted"

            val = self.validate()
            improved = val["forecast_total"] < self.best_metric
            if improved:
                self.best_metric = val["forecast_total"]
                self.best_epoch = self.epoch + 1
                self.epochs_without_improvement = 0
            else:
                self.epochs_without_improvement += 1
            region_metric = val.get("region_crps")
            region_improved = False
            if (
                region_metric is not None
                and region_metric < self.best_region_metric
            ):
                self.best_region_metric = float(region_metric)
                self.best_region_epoch = self.epoch + 1
                region_improved = True

            train_avg = {
                k: v / max(steps_this_epoch, 1) for k, v in epoch_train_sums.items()
            }
            self.epoch += 1
            self.batches_done = 0
            should_stop_early = (
                self.patience > 0
                and self.epochs_without_improvement >= self.patience
            )
            self.finished = bool(self.epoch >= self.epochs or should_stop_early)
            if improved:
                self._save_best()
            if region_improved:
                self._save_best_region()
            self._save_latest()

            record = {
                "epoch": self.epoch,
                "global_step": self.global_step,
                "optimizer_updates_epoch": epoch_optimizer_updates,
                "batches_read_epoch": steps_this_epoch,
                "batches_read_total": self.total_batches_read,
                "skipped_optimizer_steps_epoch": epoch_skipped_steps,
                "skipped_optimizer_steps_total": self.skipped_optimizer_steps,
                "nonfinite_grad_steps_epoch": epoch_nonfinite_grad,
                "nonfinite_grad_steps_total": self.nonfinite_grad_steps,
                "grad_norm_finite_mean": (
                    epoch_finite_grad_sum / epoch_finite_grad_count
                    if epoch_finite_grad_count > 0
                    else None
                ),
                "grad_norm_finite_steps": epoch_finite_grad_count,
                "scaler_scale": (
                    self.scaler.get_scale() if self.use_amp else None
                ),
                **{f"train_{key}": float(value) for key, value in train_avg.items()},
                **{f"val_{key}": float(value) for key, value in val.items()},
                "lr": self.scheduler.last_lr,
                "kl_beta": self._kl_beta(),
                "best_metric": self.best_metric,
                "best_epoch": self.best_epoch,
                "best_region_metric": self.best_region_metric,
                "best_region_epoch": self.best_region_epoch,
                "improved": bool(improved),
                "epochs_without_improvement": self.epochs_without_improvement,
                "elapsed_sec": time.time() - start_time,
            }
            self._append_metrics(record)
            print(
                f"epoch {self.epoch}/{self.epochs} "
                f"train={train_avg['total']:.5f} "
                f"val_total={val['forecast_total']:.5f} "
                f"val_mse={val['forecast_mse']:.5f} "
                f"val_mae={val['forecast_mae']:.5f} "
                f"best={self.best_metric:.5f}"
                + (
                    f" kl={val['kl_used']:.5f}"
                    if "kl_used" in val
                    else ""
                )
                + (" *" if improved else ""),
                flush=True,
            )

            if should_stop_early:
                print(
                    f"early stopping after {self.epochs_without_improvement} epochs "
                    "without improvement",
                    flush=True,
                )
                break

        print(f"run {self.run_id} finished at epoch {self.epoch}", flush=True)
        return "complete"


# Backwards-compatible name for early-stage scripts/tests.
DeterministicTrainer = WorldModelTrainer
