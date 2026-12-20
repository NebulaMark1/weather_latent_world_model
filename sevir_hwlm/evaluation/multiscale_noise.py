"""Multi-scale Gaussian decoder-noise configurations and sampling."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import torch

from .spatial_correlation import FiniteGaussianField


@dataclass(frozen=True)
class SpatialNoiseConfig:
    """Weights over an independent, finite-kernel, and global-shared basis."""

    independent: float
    finite: tuple[tuple[float, float], ...] = ()
    global_shared: float = 0.0

    def __post_init__(self) -> None:
        weights = [float(self.independent), float(self.global_shared)]
        weights.extend(float(weight) for _, weight in self.finite)
        if any(not math.isfinite(weight) or weight < 0.0 for weight in weights):
            raise ValueError("noise weights must be finite and nonnegative")
        if abs(sum(weights) - 1.0) > 1e-8:
            raise ValueError(
                f"noise weights must sum to 1, got {sum(weights)}"
            )
        lengths = [float(length) for length, _ in self.finite]
        if any(not math.isfinite(length) or length <= 0 for length in lengths):
            raise ValueError("finite correlation lengths must be positive")
        if len(set(lengths)) != len(lengths):
            raise ValueError("duplicate finite correlation lengths")

    @property
    def lengths(self) -> tuple[float, ...]:
        return tuple(float(length) for length, _ in self.finite)

    def to_dict(self) -> dict[str, object]:
        return {
            "independent": float(self.independent),
            "finite": [
                {"length": float(length), "weight": float(weight)}
                for length, weight in self.finite
            ],
            "global_shared": float(self.global_shared),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "SpatialNoiseConfig":
        finite_payload = payload.get("finite", [])
        finite = []
        if isinstance(finite_payload, Mapping):
            for length, weight in finite_payload.items():
                finite.append((float(length), float(weight)))
        else:
            for item in finite_payload:  # type: ignore[iteration-over-any]
                finite.append(
                    (float(item["length"]), float(item["weight"]))
                )
        return cls(
            independent=float(payload.get("independent", 0.0)),
            finite=tuple(finite),
            global_shared=float(payload.get("global_shared", 0.0)),
        )

    @classmethod
    def from_json_file(cls, path: str | Path) -> "SpatialNoiseConfig":
        return cls.from_dict(
            json.loads(Path(path).read_text(encoding="utf-8"))
        )

    @classmethod
    def from_legacy(
        cls,
        rho: float,
        correlation_length: float | None = None,
    ) -> "SpatialNoiseConfig":
        rho = float(rho)
        if not 0.0 <= rho <= 1.0:
            raise ValueError("rho must be in [0, 1]")
        if correlation_length is not None:
            return cls(
                independent=1.0 - rho,
                finite=((float(correlation_length), rho),),
                global_shared=0.0,
            )
        if rho > 0.0:
            return cls(
                independent=1.0 - rho,
                finite=(),
                global_shared=rho,
            )
        return cls(independent=1.0)

    def move_fields(
        self,
        *,
        height: int,
        width: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> dict[float, FiniteGaussianField]:
        return {
            length: FiniteGaussianField(
                height,
                width,
                length,
                device=device,
                dtype=dtype,
            )
            for length in self.lengths
        }


def combine_projection_variance(
    terms: Mapping[str, object],
    config: SpatialNoiseConfig,
) -> torch.Tensor:
    """Combine cached basis projection variances using noise weights."""
    v0 = terms["v0"]
    v1_global = terms["v1_global"]
    v1_finite = terms["v1_finite"]
    if not isinstance(v0, torch.Tensor) or not isinstance(
        v1_global, torch.Tensor
    ):
        raise TypeError("projection variance terms are missing")
    component_vars = (
        float(config.independent) * v0
        + float(config.global_shared) * v1_global
    )
    if v1_finite is not None:
        if isinstance(v1_finite, torch.Tensor):
            finite_terms = list(v1_finite)
        elif isinstance(v1_finite, (list, tuple)):
            finite_terms = list(v1_finite)
        else:
            raise TypeError("v1_finite must be a tensor or sequence")
        if len(finite_terms) != len(config.finite):
            raise ValueError(
                "finite variance terms do not match config lengths"
            )
        for index, (_, weight) in enumerate(config.finite):
            component_vars = (
                component_vars + float(weight) * finite_terms[index]
            )
    return component_vars


def sample_multiscale_noise(
    pred_mean: torch.Tensor,
    config: SpatialNoiseConfig,
    fields: Mapping[float, FiniteGaussianField],
    generator: torch.Generator,
) -> torch.Tensor:
    """Draw independent decoder noise with the requested multi-scale weights."""
    epsilon = torch.randn(
        pred_mean.shape,
        device=pred_mean.device,
        dtype=pred_mean.dtype,
        generator=generator,
    )
    noise = math.sqrt(float(config.independent)) * epsilon
    for length, weight in config.finite:
        if float(weight) == 0.0:
            continue
        white = torch.randn(
            pred_mean.shape,
            device=pred_mean.device,
            dtype=pred_mean.dtype,
            generator=generator,
        )
        spatial_noise = fields[length].sample(
            white.reshape(
                -1, pred_mean.shape[-2], pred_mean.shape[-1]
            )
        ).reshape_as(pred_mean)
        noise = noise + math.sqrt(float(weight)) * spatial_noise
    if float(config.global_shared) > 0.0:
        shared_noise = torch.randn(
            (*pred_mean.shape[:3], 1, 1),
            device=pred_mean.device,
            dtype=pred_mean.dtype,
            generator=generator,
        )
        noise = (
            noise
            + math.sqrt(float(config.global_shared)) * shared_noise
        )
    return noise
