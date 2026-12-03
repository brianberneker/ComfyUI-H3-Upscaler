"""Aligned spatial windows and normalized overlap-add helpers."""

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral

import numpy as np
import torch
from torch import Tensor


def _int(name: str, value: int, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


@dataclass(frozen=True)
class SpatialTile:
    x0: int
    y0: int
    x1: int
    y1: int


def compute_spatial_tiles(
    width: int, height: int, tile_size: int, tile_overlap: int
) -> list[SpatialTile]:
    """Cover arbitrary pixel dimensions with 32-aligned origins.

    Edge windows are cropped, not shifted off the grid. Pad them to the model
    tile size before inference, and remove padding before overlap-add.
    """
    width, height = _int("width", width), _int("height", height)
    tile = _int("tile_size", tile_size)
    overlap = _int("tile_overlap", tile_overlap, 0)
    if not 512 <= tile <= 1536 or tile % 32:
        raise ValueError("tile_size must be a multiple of 32 between 512 and 1536")
    if overlap >= tile or overlap % 32:
        raise ValueError("tile_overlap must be a multiple of 32 smaller than tile_size")

    def origins(length: int) -> list[int]:
        result = [0]
        while result[-1] + tile < length:
            result.append(result[-1] + tile - overlap)
        return result

    return [
        SpatialTile(x, y, min(x + tile, width), min(y + tile, height))
        for y in origins(height)
        for x in origins(width)
    ]


def create_tile_blend_mask(
    height: int,
    width: int,
    overlap: int,
    *,
    edges: Mapping[str, bool] | None = None,
) -> Tensor:
    """Return positive float32 cosine weights, shape [height,width], on CPU.

    ``edges`` maps left/right/top/bottom to True at the full image boundary;
    those sides are not tapered. Omitted sides are tapered. Accumulate
    ``tile * mask`` AND ``mask`` at each tile's location, then call
    :func:`normalize_tile_accumulation` to obtain a partition of unity.
    Overlaps wider than a cropped tile are safe.
    """
    height, width = _int("height", height), _int("width", width)
    overlap = _int("overlap", overlap, 0)
    boundaries = dict(edges or {})
    if set(boundaries) - {"left", "right", "top", "bottom"}:
        raise ValueError("edges keys must be left, right, top, or bottom")
    if any(not isinstance(value, bool) for value in boundaries.values()):
        raise ValueError("edges values must be bool")

    def axis(size: int, before: str, after: str) -> Tensor:
        weights = torch.ones(size, dtype=torch.float32)
        count = min(overlap, size)
        if count:
            phase = (torch.arange(count, dtype=torch.float64) + 0.5) / count
            ramp = torch.sin(phase * (np.pi / 2)).square().to(torch.float32)
            if not boundaries.get(before, False):
                weights[:count] *= ramp
            if not boundaries.get(after, False):
                weights[-count:] *= ramp.flip(0)
        return weights

    return axis(height, "top", "bottom")[:, None] * axis(width, "left", "right")[None, :]


def normalize_tile_accumulation(accumulated: Tensor, weights: Tensor) -> Tensor:
    """Divide overlap-added predictions by their summed positive weights.

    ``weights`` can be [H,W], broadcast across any leading prediction axes.
    Uncovered pixels are rejected rather than silently replaced by zeros.
    """
    if not accumulated.is_floating_point() or not weights.is_floating_point():
        raise ValueError("accumulation and weights must be floating point")
    if accumulated.device != weights.device:
        raise ValueError("accumulation and weights must share a device")
    if not torch.isfinite(weights).all() or not (weights > 0).all():
        raise ValueError("all pixels must have finite positive accumulated weights")
    if torch.broadcast_shapes(accumulated.shape, weights.shape) != accumulated.shape:
        raise ValueError("weights must broadcast to the accumulation shape")
    return accumulated / weights
