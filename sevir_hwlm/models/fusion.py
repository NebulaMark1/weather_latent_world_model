"""Per-timestep gated fusion of independently encoded modalities."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


class GatedFusion(nn.Module):
    def __init__(
        self,
        channels: int,
        num_modalities: int,
        hidden_channels: int | None = None,
    ) -> None:
        super().__init__()
        hidden_channels = hidden_channels or channels
        self.num_modalities = int(num_modalities)
        self.channels = int(channels)
        self.mlp = nn.Sequential(
            nn.Linear(channels * num_modalities, hidden_channels),
            nn.GELU(),
            nn.Linear(hidden_channels, num_modalities),
        )

    def forward(
        self, features: Sequence[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fuse a list of ``[B, C, T, H, W]`` feature maps.

        Returns the fused feature map and the modality weights ``[B, T, M]``.
        The GAP is spatial and computed independently for every timestamp, so
        the gate does not mix future frames into earlier timestamps.
        """
        if len(features) != self.num_modalities:
            raise ValueError(
                f"expected {self.num_modalities} feature maps, got {len(features)}"
            )
        ref = features[0]
        for i, f in enumerate(features):
            if f.shape != ref.shape:
                raise ValueError(f"feature {i} shape {f.shape} != {ref.shape}")
        b, c, t, h, w = ref.shape
        if c != self.channels:
            raise ValueError(f"expected {self.channels} channels, got {c}")

        pooled = torch.stack(
            [f.mean(dim=(-2, -1)) for f in features], dim=1
        )  # [B, M, C, T]
        flat = pooled.permute(0, 3, 1, 2).reshape(b * t, self.num_modalities * c)
        alpha = torch.softmax(self.mlp(flat), dim=-1).reshape(
            b, t, self.num_modalities
        )
        out = ref.new_zeros(ref.shape)
        for i, f in enumerate(features):
            weight = alpha[:, :, i].unsqueeze(1).unsqueeze(-1).unsqueeze(-1)
            out = out + weight * f
        return out, alpha
