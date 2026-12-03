"""Temporal windows, safe resumable latent storage, and continuation hooks."""

from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
import tempfile
from uuid import uuid4

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch import Tensor


def _integer(name: str, value: int, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


@dataclass(frozen=True)
class ContinuationChunkPlan:
    index: int
    start: int
    end: int
    overlap_frames: int


def compute_chunk_windows(
    total_frames: int, chunk_frames: int, overlap_frames: int
) -> list[ContinuationChunkPlan]:
    """Return gap-free half-open windows, including an unpadded final tail.

    Callers pad short windows to a supported model length, then crop outputs
    back to ``end - start``. Every noninitial window adds at least one frame.
    """
    total = _integer("total_frames", total_frames, 1)
    chunk = _integer("chunk_frames", chunk_frames, 1)
    overlap = _integer("overlap_frames", overlap_frames)
    if overlap >= chunk:
        raise ValueError("overlap_frames must be smaller than chunk_frames")
    result: list[ContinuationChunkPlan] = []
    start = 0
    while True:
        end = min(start + chunk, total)
        result.append(
            ContinuationChunkPlan(len(result), start, end, overlap if result else 0)
        )
        if end == total:
            return result
        start = end - overlap


def blend_latent_overlap(
    prev: Tensor, curr: Tensor, overlap_latent_steps: int
) -> Tensor:
    """Concatenate BCTHW latents, crossfading overlap with cosine midpoints."""
    overlap = _integer("overlap_latent_steps", overlap_latent_steps)
    if prev.ndim != 5 or curr.ndim != 5:
        raise ValueError("latents must have shape [B, C, T, H, W]")
    if prev.shape[:2] + prev.shape[3:] != curr.shape[:2] + curr.shape[3:]:
        raise ValueError("non-temporal latent dimensions must match")
    if prev.dtype != curr.dtype or prev.device != curr.device:
        raise ValueError("latent dtype and device must match")
    if not prev.is_floating_point() or not curr.is_floating_point():
        raise ValueError("latents must be floating point")
    if overlap > min(prev.shape[2], curr.shape[2]):
        raise ValueError("overlap exceeds latent temporal length")
    if overlap == 0:
        return torch.cat((prev, curr), dim=2)
    phase = (torch.arange(overlap, device=prev.device, dtype=torch.float32) + 0.5)
    weight = (0.5 - 0.5 * torch.cos(phase * (np.pi / overlap))).to(prev.dtype)
    weight = weight.view(1, 1, overlap, 1, 1)
    mixed = prev[:, :, -overlap:] * (1 - weight) + curr[:, :, :overlap] * weight
    return torch.cat((prev[:, :, :-overlap], mixed, curr[:, :, overlap:]), dim=2)


def create_frozen_frame0_noise_mask(
    latents: Tensor, *, freeze_frame0: bool = True
) -> Tensor:
    """Return a broadcastable [B,1,T,1,1] mask: zero freezes frame 0.

    Multiply freshly sampled noise/updates by this mask before applying them.
    Set ``freeze_frame0=False`` for windows not anchored to the reference.
    """
    if latents.ndim != 5 or latents.shape[2] == 0 or not latents.is_floating_point():
        raise ValueError("latents must be nonempty floating-point BCTHW")
    mask = latents.new_ones((latents.shape[0], 1, latents.shape[2], 1, 1))
    if freeze_frame0:
        mask[:, :, 0] = 0
    return mask


@dataclass(frozen=True)
class DecodeHaloPlan:
    start: int
    end: int
    crop_start: int
    crop_end: int


def compute_decode_halo(
    start: int, end: int, total_steps: int, halo_steps: int = 1
) -> DecodeHaloPlan:
    """Latent-step decode bounds and relative crop bounds (all half-open).

    Decode ``latents[:,:,plan.start:plan.end]``. Crop decoded temporal output
    using the decoder's latent-to-frame mapping of crop_start/crop_end; these
    offsets are latent steps, NOT decoded frame indices.
    """
    start = _integer("start", start)
    end = _integer("end", end, 1)
    total = _integer("total_steps", total_steps, 1)
    halo = _integer("halo_steps", halo_steps)
    if not start < end <= total:
        raise ValueError("decode interval must satisfy 0 <= start < end <= total_steps")
    left, right = max(0, start - halo), min(total, end + halo)
    return DecodeHaloPlan(left, right, start - left, end - left)


class DiskLatentCache:
    """Atomic safetensors CPU cache; owned directories are removed on close.

    Explicit directories are never removed, allowing a new instance to resume.
    ``read`` always returns CPU tensors. Cache objects cannot be used after close.
    """

    def __init__(self, directory: str | Path | None = None) -> None:
        self._temporary_directory = (
            tempfile.TemporaryDirectory(prefix="h3-latents-")
            if directory is None else None
        )
        if self._temporary_directory is not None:
            self.directory = Path(self._temporary_directory.name)
        else:
            self.directory = Path(directory)
            self.directory.mkdir(parents=True, exist_ok=True)
        self._closed = False

    def _path(self, index: int) -> Path:
        if self._closed:
            raise RuntimeError("latent cache is closed")
        return self.directory / f"chunk-{_integer('index', index):08d}.safetensors"

    def write(self, index: int, latents: Tensor) -> None:
        path = self._path(index)
        if not isinstance(latents, Tensor):
            raise TypeError("latents must be a torch.Tensor")
        staging = self.directory / f".{path.name}.{uuid4().hex}.partial"
        try:
            save_file({"latents": latents.detach().cpu().contiguous().clone()}, str(staging))
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)

    def read(self, index: int) -> Tensor:
        return load_file(str(self._path(index)), device="cpu")["latents"]

    def contains(self, index: int) -> bool:
        return self._path(index).is_file()

    def close(self) -> None:
        if not self._closed:
            if self._temporary_directory is not None:
                self._temporary_directory.cleanup()
            self._closed = True

    def __enter__(self) -> "DiskLatentCache":
        if self._closed:
            raise RuntimeError("latent cache is closed")
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
