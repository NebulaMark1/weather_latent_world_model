"""Deterministic warmup + cosine learning-rate schedule."""

from __future__ import annotations

import math
from typing import Any

import torch


class WarmupCosineLR:
    """Linear warmup followed by cosine decay, indexed by optimizer step."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        total_steps: int,
        warmup_steps: int,
        base_lr: float | None = None,
        min_lr: float = 0.0,
    ) -> None:
        if total_steps <= 0:
            raise ValueError("total_steps must be positive")
        self.optimizer = optimizer
        self.total_steps = int(total_steps)
        self.warmup_steps = max(0, min(int(warmup_steps), self.total_steps))
        if base_lr is None:
            base_lr = optimizer.param_groups[0]["lr"]
        self.base_lr = float(base_lr)
        self.min_lr = float(min_lr)
        self.step_count = 0
        self._apply(self.lr_at(0))

    def lr_at(self, step: int) -> float:
        step = max(0, int(step))
        if step >= self.total_steps:
            return self.min_lr
        if self.warmup_steps > 0 and step < self.warmup_steps:
            scale = (step + 1) / float(self.warmup_steps)
        elif self.total_steps <= self.warmup_steps:
            scale = 1.0
        else:
            denom = max(1, self.total_steps - self.warmup_steps)
            progress = min(max((step - self.warmup_steps) / denom, 0.0), 1.0)
            scale = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr + (self.base_lr - self.min_lr) * scale

    def _apply(self, lr: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def step(self) -> float:
        self.step_count += 1
        lr = self.lr_at(self.step_count)
        self._apply(lr)
        return lr

    @property
    def last_lr(self) -> float:
        return float(self.optimizer.param_groups[0]["lr"])

    def state_dict(self) -> dict[str, Any]:
        return {
            "total_steps": self.total_steps,
            "warmup_steps": self.warmup_steps,
            "base_lr": self.base_lr,
            "min_lr": self.min_lr,
            "step_count": self.step_count,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        for key in ("total_steps", "warmup_steps", "base_lr", "min_lr"):
            if key in state and state[key] != getattr(self, key):
                raise ValueError(
                    f"scheduler {key} mismatch: checkpoint={state[key]} "
                    f"current={getattr(self, key)}"
                )
        self.step_count = int(state["step_count"])
        self._apply(self.lr_at(self.step_count))
