"""Exposure masks for normalized, nonlinear sRGB with Rec. 709 primaries."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor


def compute_exposure_recovery_masks(
    frames: Tensor | np.ndarray,
    highlight_thresh: float = 0.90,
    shadow_thresh: float = 0.10,
    feather_radius: int = 15,
) -> tuple[Tensor, Tensor]:
    """Return highlight and shadow BHW masks, including a soft outer feather.

    Thresholds apply to Rec. 709 weighted nonlinear RGB (luma, not physical
    luminance). Originally detected pixels remain exactly one after feathering.
    Input RGB must be finite and normalized to [0, 1]; this is not HDR math.
    """
    if not (
        math.isfinite(highlight_thresh)
        and math.isfinite(shadow_thresh)
        and 0 <= shadow_thresh < highlight_thresh <= 1
    ):
        raise ValueError("Require 0 <= shadow_thresh < highlight_thresh <= 1")
    if isinstance(feather_radius, bool) or not isinstance(feather_radius, int):
        raise TypeError("feather_radius must be a nonnegative integer")
    if feather_radius < 0:
        raise ValueError("feather_radius must be nonnegative")
    if not isinstance(frames, (Tensor, np.ndarray)):
        raise TypeError("frames must be a torch.Tensor or numpy.ndarray")
    rgb = frames if isinstance(frames, Tensor) else torch.from_numpy(
        np.array(frames, copy=True)
    )
    if rgb.ndim != 4 or rgb.shape[-1] != 3 or min(rgb.shape[:3]) < 1:
        raise ValueError("frames must have nonempty BHWC RGB shape")
    if rgb.is_complex():
        raise TypeError("frames must contain real RGB values")
    rgb = rgb.to(dtype=torch.float32)
    if not bool(torch.isfinite(rgb).all()) or bool(((rgb < 0) | (rgb > 1)).any()):
        raise ValueError("frames must contain finite RGB values in [0, 1]")
    luma = (rgb * rgb.new_tensor((0.2126, 0.7152, 0.0722))).sum(dim=-1)
    highlights = (luma >= highlight_thresh).to(torch.float32)
    shadows = (luma <= shadow_thresh).to(torch.float32)
    if feather_radius == 0:
        return highlights, shadows

    def feather(mask: Tensor) -> Tensor:
        # Replicated padding also preserves fully clipped images at the edges.
        radius = min(feather_radius, max(mask.shape[-2:]))
        coordinates = torch.arange(-radius, radius + 1, device=mask.device).float()
        sigma = max(radius / 3.0, 0.5)
        kernel = torch.exp(-0.5 * (coordinates / sigma).square())
        kernel /= kernel.sum()
        image = mask.unsqueeze(1)
        dilation_radius = max(1, radius // 3)
        dilated = F.max_pool2d(
            image, 2 * dilation_radius + 1, stride=1, padding=dilation_radius
        )
        blurred = F.conv2d(
            F.pad(dilated, (radius, radius, 0, 0), mode="replicate"),
            kernel.view(1, 1, 1, -1),
        )
        blurred = F.conv2d(
            F.pad(blurred, (0, 0, radius, radius), mode="replicate"),
            kernel.view(1, 1, -1, 1),
        )
        return torch.maximum(image, blurred).squeeze(1).clamp(0, 1)

    return feather(highlights), feather(shadows)


def downsample_mask_to_latent(mask: Tensor) -> Tensor:
    """Area-resample a BHW mask to B1HW at a spatial compression of sixteen."""
    if not isinstance(mask, Tensor):
        raise TypeError("mask must be a torch.Tensor")
    if mask.ndim != 3 or min(mask.shape) < 1:
        raise ValueError("mask must have nonempty BHW shape")
    if mask.is_complex():
        raise TypeError("mask must contain real values")
    mask = mask.to(dtype=torch.float32)
    if not bool(torch.isfinite(mask).all()) or bool(((mask < 0) | (mask > 1)).any()):
        raise ValueError("mask must contain finite values in [0, 1]")
    height, width = mask.shape[-2:]
    return F.interpolate(
        mask.unsqueeze(1),
        size=(max(1, height // 16), max(1, width // 16)),
        mode="area",
    ).clamp(0, 1)
