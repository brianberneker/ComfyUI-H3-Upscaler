"""Conservative ahead-of-time VRAM estimates, not measured peak guarantees.

Automatic planning treats the requested chunk and tile sizes as upper bounds.
MiniMax H3 uses fp16, 24-channel video latents with spatial stride 16 and the
native ComfyUI ``17k + 5`` frame grid (``5`` latent steps per ``17`` frames plus
``2`` initial latent steps). Workspace multipliers are deliberately conservative;
model/offload implementations can have different actual peaks.
"""

from dataclasses import dataclass
import math
from numbers import Integral

import torch


H3_CHUNK_FRAMES = (5, 22, 39, 56, 73, 90, 107, 124, 141)
GIB = 1024**3
CPU_FALLBACK_VRAM_GB = 4.0


def video_latent_t(frame_count: int) -> int:
    """Return MiniMax H3 video latent length for a 17k + 5 frame count."""
    frames = _positive_int("frame_count", frame_count)
    if frames <= 5:
        return 2
    return ((frames - 5) // 17) * 5 + 2


@dataclass(frozen=True)
class AOTMemoryProfile:
    chunk_frames: int
    tile_size: int
    tile_overlap: int
    overlap_frames: int
    available_vram_gb: float
    vram_headroom_gb: float
    estimated_peak_gb: float
    latent_bytes: int
    activation_bytes: int
    workspace_bytes: int
    model_bytes: int
    memory_source: str
    auto_profile_vram: bool

    @property
    def usable_vram_gb(self) -> float:
        return max(0.0, self.available_vram_gb - self.vram_headroom_gb)

    @property
    def fits_vram(self) -> bool:
        return self.estimated_peak_gb <= self.usable_vram_gb


def _positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _free_vram() -> tuple[float, str]:
    try:
        import comfy.model_management as mm

        free = mm.get_free_memory()
        if isinstance(free, tuple):
            free = free[0]
        # Include ComfyUI's own evictable loaded models so back-to-back runs
        # do not falsely under-report available VRAM.
        reclaimable = 0.0
        for loaded in getattr(mm, "current_loaded_models", ()) or ():
            fn = getattr(loaded, "model_loaded_weight_memory", None)
            if callable(fn):
                reclaimable += float(fn())
        value = (float(free) + reclaimable) / GIB
        if math.isfinite(value) and value > 0:
            return value, "comfy"
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
        pass
    try:
        if torch.cuda.is_available():
            value = float(torch.cuda.mem_get_info()[0]) / GIB
            if math.isfinite(value) and value > 0:
                return value, "cuda"
    except (AttributeError, RuntimeError, TypeError, ValueError):
        pass
    return CPU_FALLBACK_VRAM_GB, "cpu-fallback"


def _estimate(
    width: int, height: int, frames: int, tile: int
) -> tuple[int, int, int, int]:
    h, w = min(height, tile), min(width, tile)
    latent_t = video_latent_t(frames)
    latent_bytes = 24 * latent_t * math.ceil(h / 16) * math.ceil(w / 16) * 2
    activation_bytes = latent_bytes * 512
    # Full-resolution tile input/output plus fixed decoding scratch space.
    workspace_bytes = 2 * frames * h * w * 3 * 2 + GIB // 4
    model_bytes = 3 * GIB // 2
    return latent_bytes, activation_bytes, workspace_bytes, model_bytes


def solve_execution_plan(
    width: int,
    height: int,
    total_frames: int,
    *,
    auto_profile_vram: bool = True,
    vram_headroom_gb: float = 2.0,
    temporal_chunk_frames: int = 73,
    overlap_frames: int = 1,
    tile_size: int = 1024,
    tile_overlap: int = 128,
    available_vram_gb: float | None = None,
) -> AOTMemoryProfile:
    """Snap requested limits down, then optionally fit them to free VRAM.

    Manual mode reports an over-budget estimate without silently reducing the
    request. Automatic mode maximizes tile area times temporal length within
    the requested limits. A short video still uses at least a 5-frame padded
    model chunk. All memory quantities ending in ``gb`` are binary GiB.
    """
    width = _positive_int("width", width)
    height = _positive_int("height", height)
    _positive_int("total_frames", total_frames)
    requested_chunk = _positive_int("temporal_chunk_frames", temporal_chunk_frames)
    requested_tile = _positive_int("tile_size", tile_size)
    if requested_chunk < H3_CHUNK_FRAMES[0]:
        raise ValueError(f"temporal_chunk_frames must be at least {H3_CHUNK_FRAMES[0]}")
    if not 512 <= requested_tile <= 1536:
        raise ValueError("tile_size must be between 512 and 1536")
    chunk = max(n for n in H3_CHUNK_FRAMES if n <= requested_chunk)
    tile = requested_tile // 32 * 32
    if (
        isinstance(overlap_frames, bool)
        or not isinstance(overlap_frames, Integral)
        or not 0 <= overlap_frames < chunk
    ):
        raise ValueError("overlap_frames must be an integer in [0, chunk_frames)")
    if (
        isinstance(tile_overlap, bool)
        or not isinstance(tile_overlap, Integral)
        or not 0 <= tile_overlap < tile
    ):
        raise ValueError("tile_overlap must be an integer in [0, tile_size)")
    tile_overlap = int(tile_overlap) // 32 * 32
    if not math.isfinite(vram_headroom_gb) or vram_headroom_gb < 0:
        raise ValueError("vram_headroom_gb must be finite and nonnegative")
    if available_vram_gb is None:
        available, source = _free_vram()
    else:
        available, source = float(available_vram_gb), "provided"
    if not math.isfinite(available) or available <= 0:
        raise ValueError("available_vram_gb must be finite and positive")

    candidates = [(chunk, tile)]
    if auto_profile_vram:
        candidates = [
            (c, t)
            for c in H3_CHUNK_FRAMES
            if overlap_frames < c <= chunk
            for t in range(512, tile + 1, 32)
            if tile_overlap < t
        ]
        candidates.sort(key=lambda pair: (pair[0] * pair[1] ** 2, pair[1]), reverse=True)
    for c, t in candidates:
        latent, activations, workspace, model = _estimate(width, height, c, t)
        peak = (latent + activations + workspace + model) / GIB
        if not auto_profile_vram or peak <= available - vram_headroom_gb:
            return AOTMemoryProfile(
                c, t, tile_overlap, int(overlap_frames), available,
                float(vram_headroom_gb), peak, latent, activations, workspace,
                model, source, auto_profile_vram,
            )
    raise MemoryError(
        "Insufficient VRAM for the minimum H3 execution plan: "
        f"{available:.2f} GiB free, {vram_headroom_gb:.2f} GiB headroom. "
        "Reduce headroom/overlap or free device memory."
    )
