"""Deterministic prior/posterior latent transition networks (Stage A)."""

from __future__ import annotations

import torch
import torch.nn as nn

from .gaussian import LOGVAR_MAX, LOGVAR_MIN, clamp_logvar


class Conv2dResBlock(nn.Module):
    def __init__(self, channels: int, norm_groups: int = 8) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(norm_groups, channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(norm_groups, channels)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return self.act(x + h)


class LatentConvNet(nn.Module):
    def __init__(
        self,
        input_channels: int,
        latent_channels: int = 128,
        num_blocks: int = 2,
        norm_groups: int = 8,
        predict_logvar: bool = False,
        logvar_min: float = LOGVAR_MIN,
        logvar_max: float = LOGVAR_MAX,
    ) -> None:
        super().__init__()
        self.latent_channels = int(latent_channels)
        self.in_projection = nn.Sequential(
            nn.Conv2d(input_channels, latent_channels, 3, padding=1),
            nn.GroupNorm(norm_groups, latent_channels),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            *[Conv2dResBlock(latent_channels, norm_groups) for _ in range(num_blocks)]
        )
        self.out_projection = nn.Conv2d(latent_channels, latent_channels, 3, padding=1)
        self.predict_logvar = bool(predict_logvar)
        self.logvar_min = float(logvar_min)
        self.logvar_max = float(logvar_max)
        self.logvar_projection = (
            nn.Conv2d(latent_channels, latent_channels, 3, padding=1)
            if self.predict_logvar
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        features = self.blocks(self.in_projection(x))
        mean = self.out_projection(features)
        if self.logvar_projection is None:
            return mean
        logvar = clamp_logvar(
            self.logvar_projection(features), self.logvar_min, self.logvar_max
        )
        return mean, logvar


class DeterministicPrior(LatentConvNet):
    """Predict the next latent state from the previous deterministic state."""

    def __init__(
        self,
        latent_channels: int = 128,
        num_blocks: int = 2,
        norm_groups: int = 8,
    ) -> None:
        super().__init__(
            input_channels=latent_channels,
            latent_channels=latent_channels,
            num_blocks=num_blocks,
            norm_groups=norm_groups,
        )

    def forward(self, s_prev: torch.Tensor) -> torch.Tensor:
        return super().forward(s_prev)


class DeterministicPosterior(LatentConvNet):
    """Predict the current latent state from the previous state and observation."""

    def __init__(
        self,
        latent_channels: int = 128,
        obs_channels: int = 128,
        num_blocks: int = 2,
        norm_groups: int = 8,
    ) -> None:
        super().__init__(
            input_channels=latent_channels + obs_channels,
            latent_channels=latent_channels,
            num_blocks=num_blocks,
            norm_groups=norm_groups,
        )

    def forward(self, s_prev: torch.Tensor, e_t: torch.Tensor) -> torch.Tensor:
        return super().forward(torch.cat([s_prev, e_t], dim=1))


class LocalGaussianPrior(LatentConvNet):
    """Diagonal Gaussian prior over the local latent state (Milestone 3)."""

    def __init__(
        self,
        latent_channels: int = 128,
        num_blocks: int = 2,
        norm_groups: int = 8,
        logvar_min: float = LOGVAR_MIN,
        logvar_max: float = LOGVAR_MAX,
    ) -> None:
        super().__init__(
            input_channels=latent_channels,
            latent_channels=latent_channels,
            num_blocks=num_blocks,
            norm_groups=norm_groups,
            predict_logvar=True,
            logvar_min=logvar_min,
            logvar_max=logvar_max,
        )

    def forward(self, s_prev: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return super().forward(s_prev)  # type: ignore[return-value]


class LocalGaussianPosterior(LatentConvNet):
    """Diagonal Gaussian posterior conditioned on s_prev and the observation."""

    def __init__(
        self,
        latent_channels: int = 128,
        obs_channels: int = 128,
        num_blocks: int = 2,
        norm_groups: int = 8,
        logvar_min: float = LOGVAR_MIN,
        logvar_max: float = LOGVAR_MAX,
    ) -> None:
        super().__init__(
            input_channels=latent_channels + obs_channels,
            latent_channels=latent_channels,
            num_blocks=num_blocks,
            norm_groups=norm_groups,
            predict_logvar=True,
            logvar_min=logvar_min,
            logvar_max=logvar_max,
        )

    def forward(
        self, s_prev: torch.Tensor, e_t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return super().forward(torch.cat([s_prev, e_t], dim=1))  # type: ignore[return-value]
