"""Multimodal causal 3D observation encoder."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from .causal_conv import CausalConv3d, PerTimeGroupNorm3d
from .fusion import GatedFusion


class CausalConv3dBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: tuple[int, int, int],
        norm_groups: int = 8,
    ) -> None:
        super().__init__()
        self.conv = CausalConv3d(
            in_channels, out_channels, kernel_size=3, stride=stride
        )
        self.norm = PerTimeGroupNorm3d(norm_groups, out_channels)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class ResidualBlock3d(nn.Module):
    def __init__(self, channels: int, norm_groups: int = 8) -> None:
        super().__init__()
        self.conv1 = CausalConv3d(channels, channels, kernel_size=3)
        self.norm1 = PerTimeGroupNorm3d(norm_groups, channels)
        self.conv2 = CausalConv3d(channels, channels, kernel_size=3)
        self.norm2 = PerTimeGroupNorm3d(norm_groups, channels)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return self.act(x + h)


class Causal3DCNN(nn.Module):
    """One-modality causal 3D CNN: 384x384 -> 48x48, 13 timesteps preserved."""

    def __init__(
        self,
        in_channels: int = 1,
        latent_channels: int = 128,
        num_res_blocks: int = 2,
        norm_groups: int = 8,
    ) -> None:
        super().__init__()
        self.latent_channels = int(latent_channels)
        self.stem = nn.Sequential(
            CausalConv3dBlock(in_channels, 32, (1, 2, 2), norm_groups),
            CausalConv3dBlock(32, 64, (1, 2, 2), norm_groups),
            CausalConv3dBlock(64, latent_channels, (1, 2, 2), norm_groups),
            *[
                ResidualBlock3d(latent_channels, norm_groups)
                for _ in range(int(num_res_blocks))
            ],
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError(f"expected [B, C, T, H, W], got {tuple(x.shape)}")
        return self.stem(x)


class ObservationEncoder(nn.Module):
    """Independent modality encoders followed by per-timestep gated fusion."""

    def __init__(
        self,
        modalities: Sequence[str] = ("vil", "ir069", "ir107"),
        in_channels: int = 1,
        latent_channels: int = 128,
        num_res_blocks: int = 2,
        norm_groups: int = 8,
    ) -> None:
        super().__init__()
        self.modalities = tuple(modalities)
        if not self.modalities:
            raise ValueError("at least one modality is required")
        self.encoders = nn.ModuleDict(
            {
                m: Causal3DCNN(
                    in_channels=in_channels,
                    latent_channels=latent_channels,
                    num_res_blocks=num_res_blocks,
                    norm_groups=norm_groups,
                )
                for m in self.modalities
            }
        )
        self.fusion = GatedFusion(
            channels=latent_channels, num_modalities=len(self.modalities)
        )

    def forward(
        self,
        vil: torch.Tensor,
        ir069: torch.Tensor | None = None,
        ir107: torch.Tensor | None = None,
        *,
        modality_mask: torch.Tensor | None = None,
        return_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        available = {"vil": vil, "ir069": ir069, "ir107": ir107}
        features = []
        for modality in self.modalities:
            x = available.get(modality)
            if x is None:
                raise ValueError(f"missing observation for modality {modality!r}")
            features.append(self.encoders[modality](x))
        fused, weights = self.fusion(features, modality_mask=modality_mask)
        if return_weights:
            return fused, weights
        return fused
