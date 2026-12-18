"""Shared 2D decoder from the latent grid to VIL."""

from __future__ import annotations

import torch
import torch.nn as nn

from .gaussian import LOGVAR_MAX, LOGVAR_MIN, clamp_logvar


class Decoder(nn.Module):
    def __init__(
        self,
        latent_channels: int = 128,
        out_channels: int = 1,
        norm_groups: int = 8,
        predict_logvar: bool = False,
        logvar_min: float = LOGVAR_MIN,
        logvar_max: float = LOGVAR_MAX,
    ) -> None:
        super().__init__()
        self.latent_channels = int(latent_channels)
        self.out_channels = int(out_channels)
        self.predict_logvar = bool(predict_logvar)
        self.logvar_min = float(logvar_min)
        self.logvar_max = float(logvar_max)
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
        self.logvar_head = (
            nn.Conv2d(32, out_channels, 3, padding=1) if self.predict_logvar else None
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Decode ``[B, C, H, W]`` to ``[B, out_channels, 8H, 8W]``."""
        if z.ndim != 4:
            raise ValueError(f"expected [B, C, H, W], got {tuple(z.shape)}")
        return self.net(z)

    def forward_gaussian(
        self, z: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.logvar_head is None:
            raise RuntimeError("decoder was created without predict_logvar=True")
        if z.ndim != 4:
            raise ValueError(f"expected [B, C, H, W], got {tuple(z.shape)}")
        features = self.net[:-1](z)
        mean = self.net[-1](features)
        logvar = clamp_logvar(
            self.logvar_head(features), self.logvar_min, self.logvar_max
        )
        return mean, logvar

    def decode_sequence(self, z: torch.Tensor) -> torch.Tensor:
        """Decode ``[B, T, C, H, W]`` to ``[B, T, out_channels, 8H, 8W]``."""
        if z.ndim != 5:
            raise ValueError(f"expected [B, T, C, H, W], got {tuple(z.shape)}")
        b, t, c, h, w = z.shape
        frames = self.net(z.reshape(b * t, c, h, w))
        return frames.reshape(b, t, self.out_channels, frames.shape[-2], frames.shape[-1])

    def decode_sequence_gaussian(
        self, z: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.logvar_head is None:
            raise RuntimeError("decoder was created without predict_logvar=True")
        if z.ndim != 5:
            raise ValueError(f"expected [B, T, C, H, W], got {tuple(z.shape)}")
        b, t, c, h, w = z.shape
        flat = z.reshape(b * t, c, h, w)
        features = self.net[:-1](flat)
        mean = self.net[-1](features)
        logvar = clamp_logvar(
            self.logvar_head(features), self.logvar_min, self.logvar_max
        )
        out_h, out_w = mean.shape[-2], mean.shape[-1]
        return (
            mean.reshape(b, t, self.out_channels, out_h, out_w),
            logvar.reshape(b, t, self.out_channels, out_h, out_w),
        )
