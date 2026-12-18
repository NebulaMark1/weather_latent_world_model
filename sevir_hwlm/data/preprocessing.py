"""VIL / IR decoding and missing-value masks for SEVIR.

Conventions (SEVIR paper + supplement):

- VIL: uint8 on the encoded scale 0..254, 255 = missing.  v1 keeps the
  official encoded scale and divides by 254.
- IR069 / IR107: int16 stored as degrees C * 100; the minimum int16 value
  (-32768) marks missing pixels.  The official scaling factor is 1e-2 degC.
"""

from __future__ import annotations

import numpy as np

VIL_MISSING = 255
VIL_MAX_VALID = 254
IR_MISSING = np.iinfo(np.int16).min  # -32768
IR_DEFAULT_SCALE = 0.01


def decode_vil(vil: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (float32 values in [0, 1], boolean valid mask).

    Missing pixels are set to 0.  The mask is ``True`` for valid pixels.
    """
    if vil.dtype != np.uint8:
        # Be tolerant of integer types from tests or converted caches.
        if not np.issubdtype(vil.dtype, np.integer):
            raise TypeError(f"VIL must be integer encoded, got {vil.dtype}")
    mask = vil != VIL_MISSING
    values = vil.astype(np.float32) / float(VIL_MAX_VALID)
    values[~mask] = 0.0
    return values, mask


def decode_ir(
    ir: np.ndarray,
    mean: float,
    std: float,
    scale: float = IR_DEFAULT_SCALE,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (standardized float32 values, boolean valid mask).

    ``mean`` and ``std`` are in degrees C (i.e. after multiplying by
    ``scale``).  Missing pixels are set to 0 after standardization.
    """
    if not np.issubdtype(ir.dtype, np.integer):
        raise TypeError(f"IR must be integer encoded, got {ir.dtype}")
    if std <= 0:
        raise ValueError("IR std must be positive")
    mask = ir != IR_MISSING
    values = ir.astype(np.float32) * float(scale)
    values = (values - float(mean)) / float(std)
    values[~mask] = 0.0
    return values, mask


def resize_ir_spatial(
    values: np.ndarray,
    mask: np.ndarray,
    size: tuple[int, int] = (384, 384),
) -> tuple[np.ndarray, np.ndarray]:
    """Bilinear resize (nearest for the mask) of an IR sequence.

    Inputs are ``(T, H, W)`` arrays.  This is a NumPy/SciPy convenience used
    outside the training hot path; the PyTorch dataset uses its own
    torch.nn.functional implementation.
    """
    from scipy.ndimage import zoom

    h, w = values.shape[-2:]
    if (h, w) == tuple(size):
        return values, mask
    factors = (size[0] / h, size[1] / w)
    # zoom is applied per frame so that the time axis is untouched
    out_values = np.stack(
        [zoom(frame, factors, order=1) for frame in values], axis=0
    ).astype(np.float32)
    out_mask = np.stack(
        [zoom(frame.astype(np.float32), factors, order=0) > 0.5 for frame in mask],
        axis=0,
    )
    return out_values, out_mask
