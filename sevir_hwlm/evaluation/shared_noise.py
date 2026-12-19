"""Evaluation-only shared Gaussian noise utilities."""

from __future__ import annotations

import math

import torch


def make_noise_generator(device: torch.device, seed: int) -> torch.Generator:
    """Create a private RNG stream for decoder shared noise."""
    generator = torch.Generator(device=device.type)
    generator.manual_seed(int(seed))
    return generator


def draw_shared_noise(
    shape: tuple[int, ...],
    *,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator,
) -> torch.Tensor:
    """Draw one spatial scalar per member/lead/channel."""
    return torch.randn(
        shape,
        device=device,
        dtype=dtype,
        generator=generator,
    )


def combine_decoder_noise(
    epsilon: torch.Tensor,
    shared_noise: torch.Tensor | None,
    rho: float,
) -> torch.Tensor:
    """Combine local and spatially shared noise, broadcasting shared scalar."""
    rho = float(rho)
    if not 0.0 <= rho <= 1.0:
        raise ValueError("rho must be in [0, 1]")
    if rho == 0.0:
        return epsilon
    if shared_noise is None:
        raise ValueError("shared_noise is required when rho > 0")
    return (
        math.sqrt(1.0 - rho) * epsilon
        + math.sqrt(rho) * shared_noise
    )
