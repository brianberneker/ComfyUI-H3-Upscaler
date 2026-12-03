"""CIELAB luminance locking for normalized nonlinear sRGB, not HDR."""

from __future__ import annotations

import math
from typing import overload

import numpy as np
import torch
from skimage.color import lab2rgb, rgb2lab
from torch import Tensor


@overload
def harmonize_lab_luminance(
    source_rgb: Tensor | np.ndarray,
    restored_rgb: Tensor,
    clipping_mask: Tensor | np.ndarray,
    luma_lock_strength: float,
    is_bw_source: bool,
) -> Tensor: ...


@overload
def harmonize_lab_luminance(
    source_rgb: Tensor | np.ndarray,
    restored_rgb: np.ndarray,
    clipping_mask: Tensor | np.ndarray,
    luma_lock_strength: float,
    is_bw_source: bool,
) -> np.ndarray: ...


def harmonize_lab_luminance(
    source_rgb: Tensor | np.ndarray,
    restored_rgb: Tensor | np.ndarray,
    clipping_mask: Tensor | np.ndarray,
    luma_lock_strength: float,
    is_bw_source: bool,
) -> Tensor | np.ndarray:
    """Blend source L* into unclipped regions, retaining restored a*/b*.

    At strength one, L* is sourced entirely from the original outside the mask;
    inside a mask of one, reconstructed L* is untouched. Both monochrome and
    color inputs retain the restored reference chroma. RGB uses sRGB's transfer
    curve and Rec. 709 primaries, with D65 white; it is not linear-light or HDR.
    Out-of-gamut LAB results are clipped by skimage's sRGB conversion.
    Tensor inputs are processed on CPU and returned on the restored device and
    dtype. This postprocess is intentionally not differentiable.
    """
    if not math.isfinite(luma_lock_strength) or not 0 <= luma_lock_strength <= 1:
        raise ValueError("luma_lock_strength must be finite and in [0, 1]")
    if not isinstance(is_bw_source, bool):
        raise TypeError("is_bw_source must be a bool")

    def array(value: Tensor | np.ndarray, name: str) -> np.ndarray:
        if isinstance(value, Tensor):
            if not value.is_floating_point():
                raise TypeError(f"{name} must contain floating-point values")
            result = value.detach().to(device="cpu", dtype=torch.float64).numpy()
        elif isinstance(value, np.ndarray):
            if not np.issubdtype(value.dtype, np.floating):
                raise TypeError(f"{name} must contain floating-point values")
            result = np.asarray(value, dtype=np.float64)
        else:
            raise TypeError(f"{name} must be a torch.Tensor or numpy.ndarray")
        if not np.isfinite(result).all() or ((result < 0) | (result > 1)).any():
            raise ValueError(f"{name} must contain finite values in [0, 1]")
        return result

    source = array(source_rgb, "source_rgb")
    restored = array(restored_rgb, "restored_rgb")
    if (
        source.ndim != 4
        or source.shape[-1] != 3
        or min(source.shape[:3]) < 1
        or source.shape != restored.shape
    ):
        raise ValueError("source_rgb and restored_rgb must have identical BHWC RGB shape")
    mask = array(clipping_mask, "clipping_mask")
    if mask.shape != source.shape[:3]:
        raise ValueError("clipping_mask must have BHW shape matching the RGB inputs")
    if luma_lock_strength == 0:
        return restored_rgb.clone() if isinstance(restored_rgb, Tensor) else restored_rgb.copy()
    source_lab = rgb2lab(source, channel_axis=-1)
    restored_lab = rgb2lab(restored, channel_axis=-1)
    amount = luma_lock_strength * (1.0 - mask)
    restored_lab[..., 0] += amount * (source_lab[..., 0] - restored_lab[..., 0])
    result = np.clip(lab2rgb(restored_lab, channel_axis=-1), 0.0, 1.0)
    # Avoid a conversion round trip in regions where no harmonization was asked.
    result = np.where((amount == 0)[..., None], restored, result)
    if isinstance(restored_rgb, Tensor):
        return torch.from_numpy(result).to(
            device=restored_rgb.device, dtype=restored_rgb.dtype
        )
    return result.astype(restored_rgb.dtype, copy=False)
