"""Shared 2D decoder from the latent grid to VIL."""

from __future__ import annotations

import torch
import torch.nn as nn


class Decoder(nn.Module):
    def __init__(
        self,
        latent_channels: int = 128,
        out_channels: int = 1,
        norm_groups: int = 8,
    ) -> None:
        super().__init__()
        self.latent_channels = int(latent_channels)
        self.out_channels = int(out_channels)
        self.net = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(latent_channels, 128, 3, padding=1),
            nn.GroupNorm(norm_groups, 128),
            nn.GELU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.GroupNorm(norm_groups, 64),
            nn.GELU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.GroupNorm(norm_groups, 32),
            nn.GELU(),
            nn.Conv2d(32, out_channels, 3, padding=1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Decode ``[B, C, H, W]`` to ``[B, out_channels, 8H, 8W]``."""
        if z.ndim != 4:
            raise ValueError(f"expected [B, C, H, W], got {tuple(z.shape)}")
        return self.net(z)

    def decode_sequence(self, z: torch.Tensor) -> torch.Tensor:
        """Decode ``[B, T, C, H, W]`` to ``[B, T, out_channels, 8H, 8W]``."""
        if z.ndim != 5:
            raise ValueError(f"expected [B, T, C, H, W], got {tuple(z.shape)}")
        b, t, c, h, w = z.shape
        frames = self.net(z.reshape(b * t, c, h, w))
        return frames.reshape(b, t, self.out_channels, frames.shape[-2], frames.shape[-1])
