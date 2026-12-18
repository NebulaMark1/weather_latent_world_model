"""Temporal-causal 3D convolution and causality-preserving normalization."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalConv3d(nn.Module):
    """3D convolution with left-only padding on the temporal axis.

    The spatial axes use standard symmetric padding.  Temporal stride must be
    1 so the output keeps one feature map per input frame.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int, int] = 3,
        stride: int | tuple[int, int, int] = 1,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size, kernel_size)
        if isinstance(stride, int):
            stride = (stride, stride, stride)
        if stride[0] != 1:
            raise ValueError("CausalConv3d only supports temporal stride 1")
        self.kernel_size = tuple(kernel_size)
        self.temporal_pad = self.kernel_size[0] - 1
        self.spatial_pad = (
            self.kernel_size[1] // 2,
            self.kernel_size[2] // 2,
        )
        self.conv = nn.Conv3d(
            in_channels,
            out_channels,
            kernel_size=self.kernel_size,
            stride=tuple(stride),
            padding=0,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pad_h, pad_w = self.spatial_pad
        # F.pad for (N, C, D, H, W) takes (Wl, Wr, Hl, Hr, Dl, Dr).
        x = F.pad(
            x,
            (pad_w, pad_w, pad_h, pad_h, self.temporal_pad, 0),
        )
        return self.conv(x)


class PerTimeGroupNorm3d(nn.Module):
    """GroupNorm applied independently to every time slice.

    A normal ``GroupNorm`` over a 5D tensor would normalize across the time
    axis and leak future frames into earlier representations.  Reshaping the
    time axis into the batch dimension keeps the temporal causal property.
    """

    def __init__(
        self,
        num_groups: int,
        num_channels: int,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(num_groups, num_channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = x.shape
        y = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        y = self.norm(y)
        return y.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)
