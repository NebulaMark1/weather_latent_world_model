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
        self,
        features: Sequence[torch.Tensor],
        modality_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fuse a list of ``[B, C, T, H, W]`` feature maps.

        Returns the fused feature map and the modality weights ``[B, T, M]``.
        The GAP is spatial and computed independently for every timestamp, so
        the gate does not mix future frames into earlier timestamps.  An
        optional ``modality_mask`` ([B, M] or [M], 1=present) zeroes missing
        modality features and renormalizes the gates over present modalities.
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
        if modality_mask is None:
            mask = ref.new_ones((b, self.num_modalities))
        else:
            mask = modality_mask.to(device=ref.device, dtype=ref.dtype)
            if mask.ndim == 1:
                mask = mask.unsqueeze(0).expand(b, -1)
            if mask.shape != (b, self.num_modalities):
                raise ValueError(
                    f"modality_mask must have shape {(b, self.num_modalities)}, "
                    f"got {tuple(mask.shape)}"
                )
            mask = (mask > 0).to(ref.dtype)
        features = [
            feature * mask[:, i].reshape(b, 1, 1, 1, 1)
            for i, feature in enumerate(features)
        ]

        pooled = torch.stack(
            [f.mean(dim=(-2, -1)) for f in features], dim=1
        )  # [B, M, C, T]
        flat = pooled.permute(0, 3, 1, 2).reshape(b * t, self.num_modalities * c)
        logits = self.mlp(flat).reshape(
            b, t, self.num_modalities
        )
        logits = logits.masked_fill(
            mask.unsqueeze(1) <= 0, torch.finfo(logits.dtype).min
        )
        alpha = torch.softmax(logits, dim=-1)
        alpha = alpha * mask.unsqueeze(1)
        alpha = alpha / alpha.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        out = ref.new_zeros(ref.shape)
        for i, f in enumerate(features):
            weight = alpha[:, :, i].unsqueeze(1).unsqueeze(-1).unsqueeze(-1)
            out = out + weight * f
        return out, alpha
