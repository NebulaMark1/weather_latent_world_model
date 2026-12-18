"""Standard convolution GRU used for the deterministic RSSM state."""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvGRU(nn.Module):
    def __init__(
        self,
        hidden_channels: int = 128,
        input_channels: int | None = None,
        kernel_size: int = 3,
    ) -> None:
        super().__init__()
        input_channels = hidden_channels if input_channels is None else input_channels
        self.hidden_channels = int(hidden_channels)
        self.input_channels = int(input_channels)
        padding = kernel_size // 2
        self.conv_rz = nn.Conv2d(
            input_channels + hidden_channels,
            2 * hidden_channels,
            kernel_size,
            padding=padding,
        )
        self.conv_h = nn.Conv2d(
            input_channels + hidden_channels,
            hidden_channels,
            kernel_size,
            padding=padding,
        )

    def init_state(self, reference: torch.Tensor) -> torch.Tensor:
        b, _, h, w = reference.shape
        return reference.new_zeros(b, self.hidden_channels, h, w)

    def forward(self, hidden: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        if hidden.shape[1] != self.hidden_channels:
            raise ValueError("hidden state channel mismatch")
        if x.shape[0] != hidden.shape[0] or x.shape[2:] != hidden.shape[2:]:
            raise ValueError("input and hidden state batch/spatial shapes differ")
        combined = torch.cat([x, hidden], dim=1)
        reset, update = torch.sigmoid(self.conv_rz(combined)).chunk(2, dim=1)
        candidate = torch.tanh(self.conv_h(torch.cat([x, reset * hidden], dim=1)))
        return (1.0 - update) * hidden + update * candidate
