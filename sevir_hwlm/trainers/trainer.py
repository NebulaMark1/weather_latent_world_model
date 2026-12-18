"""Milestone 2 trainer for the deterministic latent world model."""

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
from ..losses.masked import forecast_deterministic_loss
from ..models.world_model import build_deterministic_model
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


class DeterministicTrainer:
    def __init__(
        self,
        config: Mapping[str, Any],
        output_dir: str | Path,
        *,
        device: str | None = None,
    ) -> None:
        self.config = dict(config)
        self.training = dict(self.config["training"])
        self.data_cfg = dict(self.config["data"])
        self.model_cfg = dict(self.config["model"])
        self._validate_supported_config()

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.output_dir / "metrics.jsonl"
        self.latest_path = self.output_dir / "latest.pt"
        self.best_path = self.output_dir / "best.pt"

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

        self.model = build_deterministic_model(self.config).to(self.device)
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
        self.best_metric = float("inf")
        self.best_epoch = -1
        self.epochs_without_improvement = 0
        self.finished = False
        self.run_id = ""
        self._load_or_init()

    # --------------------------------------------------------------- setup
    def _validate_supported_config(self) -> None:
        if self.model_cfg.get("use_local_gaussian", False):
            raise NotImplementedError(
                "Local Gaussian RSSM is Milestone 3 and is not implemented yet"
            )
        if self.model_cfg.get("use_global_gaussian", False):
            raise NotImplementedError(
                "Hierarchical Gaussian RSSM is Milestone 4 and is not implemented yet"
            )
        if self.model_cfg.get("input_mask_channels", False):
            raise NotImplementedError("mask input channels are not implemented yet")
        if self.training.get("loss_mode", "mse_mae") != "mse_mae":
            raise NotImplementedError("only the deterministic MSE+MAE objective is implemented")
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
            "best_metric": self.best_metric,
            "best_epoch": self.best_epoch,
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
        }
        with open(self.output_dir / "run_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    def _load_or_init(self) -> None:
        if self.latest_path.exists():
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
            if self.scheduler.step_count != self.global_step:
                raise RuntimeError("scheduler step count and global_step disagree")
            self.best_metric = float(checkpoint.get("best_metric", float("inf")))
            self.best_epoch = int(checkpoint.get("best_epoch", -1))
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

    def _loss_terms(
        self, out: Mapping[str, torch.Tensor], batch: Mapping[str, Any], include_recon: bool
    ) -> dict[str, torch.Tensor]:
        target = batch["vil_target"].permute(0, 2, 1, 3, 4)
        target_mask = batch["vil_target_mask"].permute(0, 2, 1, 3, 4)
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

    # --------------------------------------------------------------- loops
    @torch.no_grad()
    def validate(self) -> dict[str, float]:
        self.model.eval()
        sums = {"forecast_total": 0.0, "forecast_mse": 0.0, "forecast_mae": 0.0}
        n_samples = 0
        for batch in self.val_loader:
            batch = self._to_device(batch)
            with self._autocast():
                out = self.model(**self._model_inputs(batch), reconstruct=False)
                terms = self._loss_terms(out, batch, include_recon=False)
            bs = int(batch["vil_target"].shape[0])
            for key in sums:
                sums[key] += float(terms[key].item()) * bs
            n_samples += bs
        self.model.train()
        return {key: value / max(n_samples, 1) for key, value in sums.items()}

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
            epoch_train_sums: dict[str, float] = {
                "total": 0.0,
                "forecast_total": 0.0,
                "forecast_mse": 0.0,
                "forecast_mae": 0.0,
                "recon_total": 0.0,
            }
            steps_this_epoch = 0
            self.optimizer.zero_grad(set_to_none=True)
            last_log_time = time.time()
            for batch in self.train_loader:
                if self.preemption.requested:
                    self._save_latest()
                    print("SIGUSR1 received; saved checkpoint and exiting", flush=True)
                    return "preempted"

                batch = self._to_device(batch)
                with self._autocast():
                    out = self.model(**self._model_inputs(batch))
                    terms = self._loss_terms(out, batch, include_recon=True)
                loss = terms["total"]

                if self.use_amp:
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(self.optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.grad_clip
                    )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    loss.backward()
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.grad_clip
                    )
                    self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                lr = self.scheduler.step()

                self.global_step += 1
                self.batches_done += 1
                steps_this_epoch += 1
                for key in epoch_train_sums:
                    if key in terms:
                        epoch_train_sums[key] += float(terms[key].item())
                if self.log_every_steps > 0 and self.batches_done % self.log_every_steps == 0:
                    now = time.time()
                    print(
                        f"epoch {self.epoch + 1} batch {self.batches_done}/"
                        f"{self.steps_per_epoch} step {self.global_step} "
                        f"loss={loss.item():.5f} "
                        f"grad={float(grad_norm):.3f} lr={lr:.2e} "
                        f"elapsed={now - last_log_time:.1f}s",
                        flush=True,
                    )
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
            self._save_latest()

            record = {
                "epoch": self.epoch,
                "global_step": self.global_step,
                "train_total": train_avg["total"],
                "train_forecast_total": train_avg["forecast_total"],
                "train_forecast_mse": train_avg["forecast_mse"],
                "train_forecast_mae": train_avg["forecast_mae"],
                "train_recon_total": train_avg["recon_total"],
                "val_forecast_total": val["forecast_total"],
                "val_forecast_mse": val["forecast_mse"],
                "val_forecast_mae": val["forecast_mae"],
                "lr": self.scheduler.last_lr,
                "best_metric": self.best_metric,
                "best_epoch": self.best_epoch,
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
