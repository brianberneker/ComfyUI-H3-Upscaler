"""Ahead-of-time VRAM planner outputting ComfyUI-native window and tile settings."""

from __future__ import annotations

import importlib


def _vram_profiler():
    prefix = f"{__package__.rsplit('.', 1)[0]}." if "." in __package__ else ""
    return importlib.import_module(f"{prefix}core.vram_profiler")


def _snap_h3_context_overlap(context_length: int, requested_overlap: int) -> int:
    """Snap overlap to a valid MiniMaxH3ContextWindows 17k + 5 value (< context_length)."""
    profiler = _vram_profiler()
    valid = [n for n in profiler.H3_CHUNK_FRAMES if n < context_length]
    if not valid:
        return 5
    fitting = [n for n in valid if n <= requested_overlap]
    return max(fitting) if fitting else valid[0]


class H3VRAMPlanner:
    CATEGORY = "video/MinimaxH3/upscale"
    RETURN_TYPES = ("INT", "INT", "INT", "INT", "STRING")
    RETURN_NAMES = ("context_length", "context_overlap", "tile_size", "tile_overlap", "report")
    FUNCTION = "plan"

    @classmethod
    def INPUT_TYPES(cls) -> dict:
        return {
            "required": {
                "width": ("INT", {"default": 1920, "min": 64, "max": 8192, "step": 32}),
                "height": ("INT", {"default": 1088, "min": 64, "max": 8192, "step": 32}),
                "total_frames": ("INT", {"default": 73, "min": 1, "max": 100000}),
                "auto_profile_vram": ("BOOLEAN", {"default": True}),
                "vram_headroom_gb": ("FLOAT", {"default": 2.0, "min": 0.0, "max": 64.0}),
                "max_context_frames": ("INT", {"default": 73, "min": 22, "max": 141, "step": 17}),
                "overlap_frames": ("INT", {"default": 22, "min": 5, "max": 124, "step": 17}),
                "max_tile_size": ("INT", {"default": 1024, "min": 512, "max": 1536, "step": 32}),
                "tile_overlap": ("INT", {"default": 128, "min": 0, "max": 480, "step": 32}),
            },
        }

    def plan(
        self,
        width: int,
        height: int,
        total_frames: int,
        auto_profile_vram: bool = True,
        vram_headroom_gb: float = 2.0,
        max_context_frames: int = 73,
        overlap_frames: int = 22,
        max_tile_size: int = 1024,
        tile_overlap: int = 128,
    ) -> tuple[int, int, int, int, str]:
        profiler = _vram_profiler()
        requested_overlap = min(overlap_frames, max(5, max_context_frames - 17))
        profile = profiler.solve_execution_plan(
            width,
            height,
            total_frames,
            auto_profile_vram=auto_profile_vram,
            vram_headroom_gb=vram_headroom_gb,
            temporal_chunk_frames=max(22, max_context_frames),
            overlap_frames=requested_overlap,
            tile_size=max_tile_size,
            tile_overlap=tile_overlap,
        )
        context_length = max(22, profile.chunk_frames)
        context_overlap = _snap_h3_context_overlap(context_length, requested_overlap)
        report = (
            f"H3 VRAM Plan ({profile.memory_source}): "
            f"context={context_length}f (overlap={context_overlap}f), "
            f"tile={profile.tile_size}px (overlap={profile.tile_overlap}px), "
            f"est_peak={profile.estimated_peak_gb:.2f} GiB / "
            f"usable={profile.usable_vram_gb:.2f} GiB "
            f"({'fits' if profile.fits_vram else 'over-budget'})"
        )
        return context_length, context_overlap, profile.tile_size, profile.tile_overlap, report
