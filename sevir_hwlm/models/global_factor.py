"""Global factor generators and local loading generators (Milestone 4)."""

from __future__ import annotations

import torch
import torch.nn as nn

from .gaussian import LOGVAR_MAX, LOGVAR_MIN, clamp_logvar


class GlobalFactorPrior(nn.Module):
    """Produce diagonal Gaussian global prior parameters from s_prev."""

    def __init__(
        self,
        latent_channels: int = 128,
        global_dim: int = 8,
        hidden_channels: int | None = None,
        logvar_min: float = LOGVAR_MIN,
        logvar_max: float = LOGVAR_MAX,
    ) -> None:
        super().__init__()
        hidden = int(hidden_channels or latent_channels)
        self.global_dim = int(global_dim)
        self.logvar_min = float(logvar_min)
        self.logvar_max = float(logvar_max)
        self.mlp = nn.Sequential(
            nn.Linear(latent_channels, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 2 * self.global_dim),
        )

    def forward(self, s_prev: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pooled = s_prev.mean(dim=(2, 3))
        params = self.mlp(pooled)
        mean, logvar = params.chunk(2, dim=-1)
        return mean, clamp_logvar(logvar, self.logvar_min, self.logvar_max)


class GlobalFactorPosterior(nn.Module):
    """Produce global posterior parameters from s_prev and the observation."""

    def __init__(
        self,
        latent_channels: int = 128,
        obs_channels: int = 128,
        global_dim: int = 8,
        hidden_channels: int | None = None,
        logvar_min: float = LOGVAR_MIN,
        logvar_max: float = LOGVAR_MAX,
    ) -> None:
        super().__init__()
        hidden = int(hidden_channels or latent_channels)
        self.global_dim = int(global_dim)
        self.logvar_min = float(logvar_min)
        self.logvar_max = float(logvar_max)
        self.mlp = nn.Sequential(
            nn.Linear(latent_channels + obs_channels, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 2 * self.global_dim),
        )

    def forward(
        self, s_prev: torch.Tensor, e_t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pooled = torch.cat(
            [s_prev.mean(dim=(2, 3)), e_t.mean(dim=(2, 3))], dim=1
        )
        params = self.mlp(pooled)
        mean, logvar = params.chunk(2, dim=-1)
        return mean, clamp_logvar(logvar, self.logvar_min, self.logvar_max)


class LoadingNet(nn.Module):
    """Map a spatial feature to ``[B, C, H, W, K]`` factor loadings."""

    def __init__(
        self,
        input_channels: int,
        latent_channels: int = 128,
        global_dim: int = 8,
        hidden_channels: int = 64,
        norm_groups: int = 8,
    ) -> None:
        super().__init__()
        self.latent_channels = int(latent_channels)
        self.global_dim = int(global_dim)
        self.net = nn.Sequential(
            nn.Conv2d(input_channels, hidden_channels, 3, padding=1),
            nn.GroupNorm(norm_groups, hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.GroupNorm(norm_groups, hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, self.latent_channels * self.global_dim, 1),
        )
        nn.init.normal_(self.net[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        out = self.net(x)
        # Channel order is (latent channel, global factor); expose K last.
        out = out.view(
            b, self.latent_channels, self.global_dim, h, w
        )
        return out.permute(0, 1, 3, 4, 2).contiguous()


class LoadingPrior(LoadingNet):
    def __init__(
        self,
        latent_channels: int = 128,
        global_dim: int = 8,
        hidden_channels: int = 64,
        norm_groups: int = 8,
    ) -> None:
        super().__init__(
            input_channels=latent_channels,
            latent_channels=latent_channels,
            global_dim=global_dim,
            hidden_channels=hidden_channels,
            norm_groups=norm_groups,
        )


class LoadingPosterior(LoadingNet):
    def __init__(
        self,
        latent_channels: int = 128,
        obs_channels: int = 128,
        global_dim: int = 8,
        hidden_channels: int = 64,
        norm_groups: int = 8,
    ) -> None:
        super().__init__(
            input_channels=latent_channels + obs_channels,
            latent_channels=latent_channels,
            global_dim=global_dim,
            hidden_channels=hidden_channels,
            norm_groups=norm_groups,
        )

    def forward(
        self, s_prev: torch.Tensor, e_t: torch.Tensor
    ) -> torch.Tensor:
        return super().forward(torch.cat([s_prev, e_t], dim=1))
