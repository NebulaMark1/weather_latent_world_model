"""Zero-padded separable Gaussian random-field operators."""

from __future__ import annotations

import math

import torch


def _gaussian_toeplitz(
    size: int,
    correlation_length: float,
    *,
    truncate: float = 4.0,
    dtype: torch.dtype = torch.float64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return zero-padded Gaussian convolution operator and its edge norm."""
    if correlation_length <= 0:
        raise ValueError("correlation_length must be positive")
    # The final covariance kernel has standard deviation `correlation_length`;
    # a Gaussian convolution kernel with std L/sqrt(2) produces that field.
    kernel_std = float(correlation_length) / math.sqrt(2.0)
    radius = min(
        int(math.ceil(float(truncate) * kernel_std)),
        size - 1,
    )
    operator = torch.zeros((size, size), dtype=dtype)
    for offset in range(-radius, radius + 1):
        weight = math.exp(-(offset * offset) / (2.0 * kernel_std * kernel_std))
        if offset >= 0:
            operator[
                torch.arange(0, size - offset),
                torch.arange(offset, size),
            ] = weight
        else:
            operator[
                torch.arange(-offset, size),
                torch.arange(0, size + offset),
            ] = weight
    return operator, (operator * operator).sum(dim=1)


class FiniteGaussianField:
    """Spatially correlated unit-variance Gaussian field on a fixed grid."""

    def __init__(
        self,
        height: int,
        width: int,
        correlation_length: float,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
        truncate: float = 4.0,
    ) -> None:
        self.height = int(height)
        self.width = int(width)
        self.correlation_length = float(correlation_length)
        self.kernel_std = self.correlation_length / math.sqrt(2.0)
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        self.dtype = dtype
        self._a_y, d_y = _gaussian_toeplitz(
            self.height,
            self.correlation_length,
            truncate=truncate,
            dtype=torch.float64,
        )
        self._a_x, d_x = _gaussian_toeplitz(
            self.width,
            self.correlation_length,
            truncate=truncate,
            dtype=torch.float64,
        )
        self.d_y = d_y.to(self.device, self.dtype)
        self.d_x = d_x.to(self.device, self.dtype)
        self.a_y = self._a_y.to(self.device, self.dtype)
        self.a_x = self._a_x.to(self.device, self.dtype)
        self.c_y = self._covariance_1d(self._a_y, d_y).to(
            self.device, self.dtype
        )
        self.c_x = self._covariance_1d(self._a_x, d_x).to(
            self.device, self.dtype
        )
        self._block_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    @staticmethod
    def _covariance_1d(
        operator: torch.Tensor,
        norm_sq: torch.Tensor,
    ) -> torch.Tensor:
        covariance = operator @ operator.T
        inv = norm_sq.rsqrt()
        return covariance * inv[:, None] * inv[None, :]

    def covariance_blocks(
        self, scale: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return block-diagonal 1D covariance submatrices for a tile scale."""
        if scale <= 0 or self.height % scale or self.width % scale:
            raise ValueError("scale must divide the spatial size")
        if scale not in self._block_cache:
            rows = self.height // scale
            cols = self.width // scale
            self._block_cache[scale] = (
                torch.stack(
                    [
                        self.c_y[
                            row * scale : (row + 1) * scale,
                            row * scale : (row + 1) * scale,
                        ]
                        for row in range(rows)
                    ],
                    dim=0,
                ),
                torch.stack(
                    [
                        self.c_x[
                            col * scale : (col + 1) * scale,
                            col * scale : (col + 1) * scale,
                        ]
                        for col in range(cols)
                    ],
                    dim=0,
                ),
            )
        return self._block_cache[scale]

    def normalize(self, field: torch.Tensor) -> torch.Tensor:
        """Divide a convolved field by sqrt(diag(A A^T))."""
        return (
            field
            / self.d_y.sqrt()[None, :, None]
            / self.d_x.sqrt()[None, None, :]
        )

    def apply_operator(self, field: torch.Tensor) -> torch.Tensor:
        """Apply zero-padded separable Gaussian convolution to [N,H,W]."""
        if field.ndim != 3 or field.shape[1:] != (
            self.height,
            self.width,
        ):
            raise ValueError("field must have shape [N, H, W]")
        y = torch.einsum("ij,njk->nik", self.a_y, field)
        return torch.einsum("nij,kj->nik", y, self.a_x)

    def sample(self, white: torch.Tensor) -> torch.Tensor:
        """Draw a unit-marginal-variance correlated field from white noise."""
        return self.normalize(self.apply_operator(white))

    def block_quadratic_form(
        self,
        field: torch.Tensor,
        scale: int,
    ) -> torch.Tensor:
        """Compute v_R^T (C_y x C_x) v_R per tile for [N,H,W]."""
        if field.ndim != 3 or field.shape[1:] != (
            self.height,
            self.width,
        ):
            raise ValueError("field must have shape [N, H, W]")
        rows = self.height // scale
        cols = self.width // scale
        c_y_blocks, c_x_blocks = self.covariance_blocks(scale)
        blocks = field.reshape(
            field.shape[0], rows, scale, cols, scale
        ).permute(0, 1, 3, 2, 4)
        y = torch.matmul(c_y_blocks[None, :, None], blocks)
        z = torch.matmul(y, c_x_blocks[None, None, :])
        return (blocks * z).sum(dim=(-2, -1))
