"""CIELAB luminance locking for normalized nonlinear sRGB, not HDR."""

from __future__ import annotations

import math
from typing import overload

import numpy as np
import torch
import torch.nn.functional as F
from skimage.color import lab2rgb, rgb2lab
from torch import Tensor

COLOR_MODES = ("preserve_source_color", "monochrome_bw", "use_restored_color")


def _box_mean(t: Tensor, radius: int) -> Tensor:
    k = 2 * radius + 1
    return F.avg_pool2d(
        F.pad(t, (radius, radius, radius, radius), mode="reflect"),
        kernel_size=k,
        stride=1,
    )


def _guided_lowpass_2d(field: np.ndarray, guide: np.ndarray, radius: int, eps: float = 25.0) -> np.ndarray:
    """Edge-aware guided filter on [B, H, W] luminance delta using restored L* as guide.

    Prevents bright/dark halos around high-contrast boundaries while smoothing
    the low-frequency exposure envelope so high-frequency upscaled detail survives.
    """
    if radius <= 0:
        return field
    p = torch.from_numpy(field.astype(np.float32, copy=False))[:, None]
    i = torch.from_numpy(guide.astype(np.float32, copy=False))[:, None]
    mean_i = _box_mean(i, radius)
    mean_p = _box_mean(p, radius)
    corr_i = _box_mean(i * i, radius)
    corr_ip = _box_mean(i * p, radius)
    var_i = (corr_i - mean_i * mean_i).clamp_min(0.0)
    cov_ip = corr_ip - mean_i * mean_p
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    mean_a = _box_mean(a, radius)
    mean_b = _box_mean(b, radius)
    q = mean_a * i + mean_b
    return q[:, 0].numpy().astype(field.dtype, copy=False)


@overload
def harmonize_lab_luminance(
    source_rgb: Tensor | np.ndarray,
    restored_rgb: Tensor,
    clipping_mask: Tensor | np.ndarray,
    luma_lock_strength: float,
    is_bw_source: bool,
    *,
    detail_preserve_radius: int = 0,
    color_mode: str = "use_restored_color",
) -> Tensor: ...


@overload
def harmonize_lab_luminance(
    source_rgb: Tensor | np.ndarray,
    restored_rgb: np.ndarray,
    clipping_mask: Tensor | np.ndarray,
    luma_lock_strength: float,
    is_bw_source: bool,
    *,
    detail_preserve_radius: int = 0,
    color_mode: str = "use_restored_color",
) -> np.ndarray: ...


def harmonize_lab_luminance(
    source_rgb: Tensor | np.ndarray,
    restored_rgb: Tensor | np.ndarray,
    clipping_mask: Tensor | np.ndarray,
    luma_lock_strength: float,
    is_bw_source: bool,
    *,
    detail_preserve_radius: int = 0,
    color_mode: str = "use_restored_color",
) -> Tensor | np.ndarray:
    """Blend source L* into unclipped regions with optional detail preservation and color mode.

    When ``detail_preserve_radius > 0``, only the low-frequency luminance
    envelope is locked to the source so high-frequency upscaled detail from the
    restored image is preserved. ``color_mode`` controls chroma:
    ``"use_restored_color"`` keeps restored a*/b* (for colorization/relighting),
    ``"preserve_source_color"`` keeps source a*/b* (no unwanted color shift),
    and ``"monochrome_bw"`` zeros a*/b* for pure neutral B&W restoration.
    """
    if not math.isfinite(luma_lock_strength) or not 0 <= luma_lock_strength <= 1:
        raise ValueError("luma_lock_strength must be finite and in [0, 1]")
    if not isinstance(is_bw_source, bool):
        raise TypeError("is_bw_source must be a bool")
    if isinstance(detail_preserve_radius, bool) or detail_preserve_radius < 0:
        raise ValueError("detail_preserve_radius must be a nonnegative integer")
    if color_mode not in COLOR_MODES:
        raise ValueError(f"color_mode must be one of {COLOR_MODES}")

    def array(value: Tensor | np.ndarray, name: str) -> np.ndarray:
        if isinstance(value, Tensor):
            if not value.is_floating_point():
                raise TypeError(f"{name} must contain floating-point values")
            target = value.dtype if value.dtype in (torch.float32, torch.float64) else torch.float32
            result = value.detach().to(device="cpu", dtype=target).numpy()
        elif isinstance(value, np.ndarray):
            if not np.issubdtype(value.dtype, np.floating):
                raise TypeError(f"{name} must contain floating-point values")
            result = value if value.dtype in (np.float32, np.float64) else np.asarray(value, dtype=np.float32)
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
    if luma_lock_strength == 0 and color_mode == "use_restored_color":
        return restored_rgb.clone() if isinstance(restored_rgb, Tensor) else restored_rgb.copy()

    # Process in small frame chunks to bound CPU float64 working memory on long videos.
    chunk_size = 16
    out_dtype = np.float32 if isinstance(restored_rgb, Tensor) else restored_rgb.dtype
    out = np.empty(source.shape, dtype=out_dtype)
    for start in range(0, source.shape[0], chunk_size):
        end = min(start + chunk_size, source.shape[0])
        src_chunk = source[start:end].astype(np.float64, copy=False)
        res_chunk = restored[start:end].astype(np.float64, copy=False)
        mask_chunk = mask[start:end].astype(np.float64, copy=False)
        source_lab = rgb2lab(src_chunk, channel_axis=-1)
        restored_lab = rgb2lab(res_chunk, channel_axis=-1)
        amount = luma_lock_strength * (1.0 - mask_chunk)
        luma_delta = source_lab[..., 0] - restored_lab[..., 0]
        if detail_preserve_radius > 0:
            luma_delta = _guided_lowpass_2d(
                luma_delta, source_lab[..., 0], detail_preserve_radius,
            )
        restored_lab[..., 0] = np.clip(restored_lab[..., 0] + amount * luma_delta, 0.0, 100.0)
        if color_mode == "preserve_source_color":
            restored_lab[..., 1:] = source_lab[..., 1:]
        elif color_mode == "monochrome_bw":
            restored_lab[..., 1:] = 0.0
        chunk_out = np.clip(lab2rgb(restored_lab, channel_axis=-1), 0.0, 1.0)
        if color_mode == "use_restored_color":
            # Avoid a conversion round trip in regions where no harmonization was asked.
            chunk_out = np.where((amount == 0)[..., None], res_chunk, chunk_out)
        out[start:end] = chunk_out.astype(out_dtype, copy=False)
    if isinstance(restored_rgb, Tensor):
        return torch.from_numpy(out).to(
            device=restored_rgb.device, dtype=restored_rgb.dtype
        )
    return out
