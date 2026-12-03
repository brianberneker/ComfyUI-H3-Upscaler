"""Reference-guided restoration orchestration with an explicit preview backend."""

from __future__ import annotations

import hashlib
import importlib
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import torch
import torch.nn.functional as F

from .h3_pose_router import validate_images

logger = logging.getLogger(__name__)
MODES = ["Color -> Color (Likeness & Relight)", "B&W -> Rec.709 Colorization"]


def resolve_target_size(
    src_h: int,
    src_w: int,
    scale_factor: float,
    target_width: int = 0,
    target_height: int = 0,
) -> tuple[int, int]:
    """Return ``(height, width)`` using explicit targets when set, else ``scale_factor``."""
    if target_width < 0 or target_height < 0:
        raise ValueError("target_width and target_height must be nonnegative")
    if target_width > 0 and target_height > 0:
        return int(target_height), int(target_width)
    if target_width > 0:
        h = max(2, round(src_h * (target_width / src_w) / 2) * 2)
        return h, int(target_width)
    if target_height > 0:
        w = max(2, round(src_w * (target_height / src_h) / 2) * 2)
        return int(target_height), w
    return max(1, round(src_h * scale_factor)), max(1, round(src_w * scale_factor))


def core_modules() -> tuple:
    # Both direct nodes imports in tests and ComfyUI's package loader are supported.
    prefix = f"{__package__.rsplit('.', 1)[0]}." if "." in __package__ else ""
    return tuple(importlib.import_module(f"{prefix}core.{name}") for name in (
        "vram_profiler", "continuation", "latent_tiling", "exposure_masks",
        "lab_harmonizer", "lora_compat", "colormnet_bridge", "comfy_h3_adapter",
    ))


def filenames(category: str, *, optional: bool = False) -> list[str]:
    try:
        folder_paths = importlib.import_module("folder_paths")
        choices = list(folder_paths.get_filename_list(category))
    except (ImportError, KeyError):
        choices = []
    return (["none"] if optional else []) + choices or ["none"]


def model_path(category: str, name: str) -> str:
    folder_paths = importlib.import_module("folder_paths")
    path = folder_paths.get_full_path(category, name)
    if path is None:
        raise FileNotFoundError(f"{category} model not found: {name}")
    return path


@dataclass(frozen=True)
class BoundaryContext:
    """Adapters must freeze the first temporal latent using this zero mask."""

    frame0: torch.Tensor
    noise_mask: torch.Tensor
    decode_halo_before: torch.Tensor | None
    decode_halo_after: torch.Tensor | None
    source_bounds: tuple[int, int, int, int]


class H3RuntimeAdapter(Protocol):
    """Attach as model.h3_refupscale_adapter; no implicit Comfy sampler API."""

    cache_key: str

    def encode(self, frames: torch.Tensor, vae: Any) -> torch.Tensor: ...

    def upscale(
        self, latents: torch.Tensor, checkpoint: str, height: int, width: int,
    ) -> torch.Tensor: ...

    def refine(
        self, latents: torch.Tensor, model: Any, controls: dict,
        boundary: BoundaryContext,
    ) -> torch.Tensor: ...

    def decode(
        self, latents: torch.Tensor, vae: Any, frames: int, height: int, width: int,
        boundary: BoundaryContext,
    ) -> torch.Tensor: ...

    def latent_overlap_steps(self, frames: int) -> int: ...


class PreviewAdapter:
    """Image-space stubs, NOT an H3 encoder, sampler, or colorization model."""

    cache_key = "bicubic-preview-v1"

    def encode(self, frames: torch.Tensor, vae: Any) -> torch.Tensor:
        return frames.permute(3, 0, 1, 2).unsqueeze(0)

    def upscale(
        self, latents: torch.Tensor, checkpoint: str, height: int, width: int,
    ) -> torch.Tensor:
        images = latents[0].permute(1, 0, 2, 3)
        return F.interpolate(
            images, size=(height, width), mode="bicubic", align_corners=False,
        ).permute(1, 0, 2, 3).unsqueeze(0)

    def refine(
        self, latents: torch.Tensor, model: Any, controls: dict,
        boundary: BoundaryContext,
    ) -> torch.Tensor:
        return latents

    def decode(
        self, latents: torch.Tensor, vae: Any, frames: int, height: int, width: int,
        boundary: BoundaryContext,
    ) -> torch.Tensor:
        return latents[0].permute(1, 2, 3, 0).clamp(0, 1)

    def latent_overlap_steps(self, frames: int) -> int:
        return frames


class H3RefUpscaler:
    CATEGORY = "video/MinimaxH3/upscale"
    RETURN_TYPES = ("IMAGE", "MASK", "AUDIO")
    RETURN_NAMES = ("images", "recovery_mask", "audio")
    FUNCTION = "upscale"

    @classmethod
    def INPUT_TYPES(cls) -> dict:
        return {
            "required": {
                "model": ("MODEL",),
                "vae": ("VAE",),
                "latent_upscaler": (filenames("latent_upscale_models"),),
                "target_width": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 32}),
                "target_height": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 32}),
                "scale_factor": ("FLOAT", {"default": 2., "min": 1., "max": 4.}),
                "refiner_lora": (filenames("loras", optional=True),),
                "refiner_strength": ("FLOAT", {"default": 0.6, "min": -2., "max": 2.}),
                "restoration_mode": (MODES,),
                "use_colormnet_prepass": ("BOOLEAN", {"default": False}),
                "likeness_strength": ("FLOAT", {"default": 0.8, "min": 0., "max": 1.}),
                "color_strength": ("FLOAT", {"default": 0.7, "min": 0., "max": 1.}),
                "lighting_strength": ("FLOAT", {"default": 0.5, "min": 0., "max": 1.}),
                "ref_retention": ("FLOAT", {"default": 0.8, "min": 0., "max": 1.}),
                "highlight_recovery": ("FLOAT", {"default": 0.5, "min": 0., "max": 1.}),
                "shadow_recovery": ("FLOAT", {"default": 0.5, "min": 0., "max": 1.}),
                "luma_lock_strength": ("FLOAT", {"default": 1., "min": 0., "max": 1.}),
                "sharpness_tier": (["soft", "balanced", "sharp"],),
                "denoise": ("FLOAT", {"default": 0.25, "min": 0., "max": 1.}),
                "steps": ("INT", {"default": 20, "min": 1, "max": 100}),
                "auto_profile_vram": ("BOOLEAN", {"default": True}),
                "vram_headroom_gb": ("FLOAT", {"default": 2., "min": 0., "max": 64.}),
                "temporal_chunk_frames": ("INT", {"default": 73, "min": 5, "max": 141}),
                "overlap_frames": ("INT", {"default": 1, "min": 0, "max": 140}),
                "tile_size": ("INT", {"default": 1024, "min": 512, "max": 1536, "step": 32}),
                "tile_overlap": ("INT", {"default": 128, "min": 0, "max": 480, "step": 32}),
            },
            "optional": {
                "source_images": ("IMAGE",),
                "positive": ("CONDITIONING",),
                "likeness_refs": ("IMAGE",),
                "ref_mods": ("H3_REF_MODS",),
                "color_refs": ("IMAGE",),
                "lighting_refs": ("IMAGE",),
                "audio": ("AUDIO",),
                "extra_lora": (filenames("loras", optional=True),),
                "extra_lora_strength": ("FLOAT", {"default": 0., "min": -2., "max": 2.}),
                "disk_cache_dir": ("STRING", {"default": ""}),
            },
        }

    def upscale(
        self, model: Any, vae: Any, latent_upscaler: str = "none",
        target_width: int = 0, target_height: int = 0, scale_factor: float = 2.,
        refiner_lora: str = "none", refiner_strength: float = 0.6,
        restoration_mode: str = MODES[0], use_colormnet_prepass: bool = False,
        likeness_strength: float = 0.8, color_strength: float = 0.7,
        lighting_strength: float = 0.5, ref_retention: float = 0.8,
        highlight_recovery: float = 0.5, shadow_recovery: float = 0.5,
        luma_lock_strength: float = 1.,
        sharpness_tier: str = "balanced", denoise: float = 0.25, steps: int = 20,
        auto_profile_vram: bool = True, vram_headroom_gb: float = 2.,
        temporal_chunk_frames: int = 73, overlap_frames: int = 1,
        tile_size: int = 1024, tile_overlap: int = 128,
        source_images: torch.Tensor | None = None,
        positive: Any = None,
        likeness_refs: torch.Tensor | None = None, ref_mods: dict | None = None,
        color_refs: torch.Tensor | None = None, lighting_refs: torch.Tensor | None = None,
        audio: Any = None, extra_lora: str = "none", extra_lora_strength: float = 0.,
        disk_cache_dir: str = "",
    ) -> tuple[torch.Tensor, torch.Tensor, Any]:
        if source_images is None:
            raise ValueError("Connect source_images (IMAGE) before running H3 Reference Upscaler")
        source = validate_images(source_images, "source_images")
        if restoration_mode not in MODES or sharpness_tier not in ("soft", "balanced", "sharp"):
            raise ValueError("Unknown restoration mode or sharpness tier")
        strengths = (
            likeness_strength, color_strength, lighting_strength, ref_retention,
            highlight_recovery, shadow_recovery, luma_lock_strength, denoise,
        )
        if any(not math.isfinite(s) or not 0 <= s <= 1 for s in strengths):
            raise ValueError("Restoration strengths must be finite values in [0, 1]")
        if any(not math.isfinite(s) or not -2 <= s <= 2 for s in (
            refiner_strength, extra_lora_strength,
        )):
            raise ValueError("LoRA strengths must be finite values in [-2, 2]")
        if not math.isfinite(scale_factor) or not 1 <= scale_factor <= 4 or steps < 1:
            raise ValueError("scale_factor must be in [1, 4], and steps must be positive")
        for name, refs in (
            ("likeness_refs", likeness_refs), ("color_refs", color_refs),
            ("lighting_refs", lighting_refs),
        ):
            if refs is not None:
                validate_images(refs, name)
        profiler, continuation, tiling, exposure, lab, lora, colormnet, comfy_h3 = core_modules()
        height, width = resolve_target_size(
            source.shape[1], source.shape[2],
            scale_factor, target_width, target_height,
        )
        plan = profiler.solve_execution_plan(
            width, height, len(source), auto_profile_vram=auto_profile_vram,
            vram_headroom_gb=vram_headroom_gb, temporal_chunk_frames=temporal_chunk_frames,
            overlap_frames=overlap_frames, tile_size=tile_size, tile_overlap=tile_overlap,
        )
        logger.info("H3 execution plan: %s", plan)
        adapter: H3RuntimeAdapter = getattr(model, "h3_refupscale_adapter", None)
        if adapter is None and comfy_h3.is_comfy_h3_runtime_available(model, vae):
            adapter = comfy_h3.ComfyH3RuntimeAdapter(latent_upscaler_name=latent_upscaler)
            logger.info("Using native ComfyH3RuntimeAdapter (upscaler=%s)", latent_upscaler)
        if adapter is None:
            adapter = PreviewAdapter()
            logger.warning(
                "H3 PREVIEW ONLY: bicubic upscale; no learned restoration, reference guidance, "
                "colorization, latent checkpoint loading, or LoRA inference. "
                "Install an H3RuntimeAdapter on model.h3_refupscale_adapter for inference."
            )
        preview = isinstance(adapter, PreviewAdapter)
        active_model = model
        if not preview:
            for name, strength in (
                (refiner_lora, refiner_strength), (extra_lora, extra_lora_strength),
            ):
                if name != "none" and strength:
                    active_model = lora.apply_h3_lora_filtered(
                        active_model, model_path("loras", name), strength,
                    )
        checkpoint = latent_upscaler
        if not preview and checkpoint != "none":
            checkpoint = model_path("latent_upscale_models", checkpoint)
        controls = dict(
            restoration_mode=restoration_mode, positive=positive,
            likeness_refs=likeness_refs,
            color_refs=color_refs, lighting_refs=lighting_refs, ref_mods=ref_mods,
            likeness_strength=likeness_strength, color_strength=color_strength,
            lighting_strength=lighting_strength, ref_retention=ref_retention,
            highlight_recovery=highlight_recovery, shadow_recovery=shadow_recovery,
            sharpness_tier=sharpness_tier, denoise=denoise, steps=steps,
        )
        windows = continuation.compute_chunk_windows(
            len(source), plan.chunk_frames, plan.overlap_frames,
        )
        tiles = tiling.compute_spatial_tiles(width, height, plan.tile_size, plan.tile_overlap)
        output = torch.zeros((len(source), height, width, 3))
        recovery = torch.zeros((len(source), height, width))
        temporal_weights = torch.zeros(len(source))
        previous: dict[int, torch.Tensor] = {}
        cache_key = getattr(adapter, "cache_key", "")
        directory = None
        if disk_cache_dir:
            digest = hashlib.sha256(json.dumps(("source", tuple(source.shape))).encode())
            for frame in source:
                digest.update(frame.contiguous().numpy().tobytes())
            digest.update(json.dumps({
                "adapter": cache_key, "plan": (
                    plan.chunk_frames, plan.tile_size, plan.tile_overlap, plan.overlap_frames,
                ), "controls": {
                    k: v for k, v in controls.items() if not isinstance(v, torch.Tensor)
                }, "checkpoint": checkpoint, "lora": [refiner_lora, refiner_strength,
                    extra_lora, extra_lora_strength], "size": [height, width],
                "prepass": use_colormnet_prepass, "luma_lock": luma_lock_strength,
            }, sort_keys=True, default=str).encode())
            for role, refs in (
                ("likeness", likeness_refs), ("color", color_refs), ("lighting", lighting_refs),
            ):
                digest.update(json.dumps(
                    (role, None if refs is None else tuple(refs.shape)),
                ).encode())
                if refs is not None:
                    digest.update(validate_images(refs, "references").contiguous().numpy().tobytes())
            directory = Path(disk_cache_dir).expanduser() / digest.hexdigest()
        with continuation.DiskLatentCache(directory) as cache:
            for window in windows:
                original = source[window.start:window.end]
                frames = original
                if use_colormnet_prepass:
                    frames = colormnet.run_colormnet_prepass(frames, color_refs)
                chunk = torch.zeros((len(frames), height, width, 3))
                spatial_weights = torch.zeros((height, width))
                for tile_index, tile in enumerate(tiles):
                    th, tw = tile.y1 - tile.y0, tile.x1 - tile.x0
                    yscale, xscale = height / source.shape[1], width / source.shape[2]
                    sy0, sx0 = int(tile.y0 / yscale), int(tile.x0 / xscale)
                    sy1 = min(source.shape[1], math.ceil(tile.y1 / yscale))
                    sx1 = min(source.shape[2], math.ceil(tile.x1 / xscale))
                    cropped = frames[:, sy0:sy1, sx0:sx1]
                    ch, cw = cropped.shape[1:3]
                    ph, pw = (ch, cw) if preview else (
                        math.ceil(ch / 16) * 16, math.ceil(cw / 16) * 16,
                    )
                    dh, dw = max(1, round(ph * yscale)), max(1, round(pw * xscale))
                    if not preview:
                        dh, dw = math.ceil(dh / 32) * 32, math.ceil(dw / 32) * 32
                    index = window.index * len(tiles) + tile_index
                    if cache_key and cache.contains(index):
                        latents = cache.read(index)
                    else:
                        model_frames = cropped
                        if not preview:
                            pad = plan.chunk_frames - len(model_frames)
                            model_frames = torch.cat((
                                model_frames, model_frames[-1:].expand(pad, -1, -1, -1),
                            ))
                            model_frames = F.pad(
                                model_frames.permute(0, 3, 1, 2),
                                (0, pw - cw, 0, ph - ch), mode="replicate",
                            ).permute(0, 2, 3, 1)
                        latents = adapter.encode(model_frames, vae)
                        if latents.ndim != 5 or (not preview and latents.shape[1] != 24):
                            raise ValueError("H3 adapters must encode [B, 24, T_v, H/16, W/16]")
                        latents = adapter.upscale(latents, checkpoint, dh, dw)
                        noise_mask = torch.ones_like(latents[:, :1])
                        noise_mask[:, :, :1] = 0
                        boundary = self._boundary(
                            source, window, noise_mask, (sy0, sx0, sy1, sx1),
                        )
                        latents = adapter.refine(
                            latents, active_model, {**controls, "chunk_index": window.index},
                            boundary,
                        )
                        overlap = adapter.latent_overlap_steps(window.overlap_frames)
                        if tile_index in previous and overlap:
                            prev = previous[tile_index]
                            overlap = min(overlap, prev.shape[2], latents.shape[2])
                            latents = continuation.blend_latent_overlap(
                                prev[:, :, -overlap:].to(latents.device), latents, overlap,
                            )
                        cache.write(index, latents)
                    keep = adapter.latent_overlap_steps(plan.overlap_frames)
                    if keep:
                        previous[tile_index] = latents[:, :, -keep:].detach().cpu().clone()
                    boundary = self._boundary(
                        source, window, torch.zeros_like(latents[:, :1, :1]),
                        (sy0, sx0, sy1, sx1),
                    )
                    decode_frames = len(frames) if preview else plan.chunk_frames
                    decoded = adapter.decode(latents, vae, decode_frames, dh, dw, boundary)
                    decoded = validate_images(decoded, "decoded tile")
                    if tuple(decoded.shape) != (decode_frames, dh, dw, 3):
                        raise ValueError("Adapter decoded tile has incorrect frame or spatial dimensions")
                    # Sample the original output grid, removing scaled source padding
                    # without stretching cropped edge tiles or fractional-scale origins.
                    yy = ((torch.arange(tile.y0, tile.y1) + 0.5) / yscale - sy0) / ph * 2 - 1
                    xx = ((torch.arange(tile.x0, tile.x1) + 0.5) / xscale - sx0) / pw * 2 - 1
                    gy, gx = torch.meshgrid(yy, xx, indexing="ij")
                    grid = torch.stack((gx, gy), dim=-1)[None].expand(len(frames), -1, -1, -1)
                    decoded = F.grid_sample(
                        decoded[:len(frames)].permute(0, 3, 1, 2), grid,
                        mode="bilinear", padding_mode="border", align_corners=False,
                    ).permute(0, 2, 3, 1)
                    mask = tiling.create_tile_blend_mask(
                        th, tw, plan.tile_overlap, edges={
                            "left": tile.x0 == 0, "right": tile.x1 == width,
                            "top": tile.y0 == 0, "bottom": tile.y1 == height,
                        },
                    )
                    chunk[:, tile.y0:tile.y1, tile.x0:tile.x1] += decoded * mask[None, :, :, None]
                    spatial_weights[tile.y0:tile.y1, tile.x0:tile.x1] += mask
                chunk /= spatial_weights[None, :, :, None]
                scaled_source = F.interpolate(
                    original.permute(0, 3, 1, 2), size=(height, width),
                    mode="bilinear", align_corners=False,
                ).permute(0, 2, 3, 1)
                working_source = scaled_source.clamp(0, 1)
                highlights, shadows = exposure.compute_exposure_recovery_masks(working_source)
                mask = (highlights * highlight_recovery + shadows * shadow_recovery).clamp(0, 1)
                if luma_lock_strength > 0:
                    chunk = lab.harmonize_lab_luminance(
                        working_source, chunk.clamp(0, 1), mask,
                        luma_lock_strength, restoration_mode == MODES[1],
                    )
                weights = torch.ones(len(frames))
                overlap = window.overlap_frames
                if overlap:
                    fade = 0.5 - 0.5 * torch.cos(
                        torch.linspace(0, math.pi, overlap + 2)[1:-1],
                    )
                    weights[:overlap] = fade
                    output[window.start:window.start + overlap] *= (1 - fade)[:, None, None, None]
                    recovery[window.start:window.start + overlap] *= (1 - fade)[:, None, None]
                    temporal_weights[window.start:window.start + overlap] *= 1 - fade
                output[window.start:window.end] += chunk * weights[:, None, None, None]
                recovery[window.start:window.end] += mask * weights[:, None, None]
                temporal_weights[window.start:window.end] += weights
        output /= temporal_weights[:, None, None, None].clamp_min(1e-8)
        recovery /= temporal_weights[:, None, None].clamp_min(1e-8)
        if luma_lock_strength > 0 or preview:
            output = output.clamp(0, 1)
        return output, recovery.clamp(0, 1), audio

    @staticmethod
    def _boundary(
        source: torch.Tensor, window: Any, noise_mask: torch.Tensor,
        bounds: tuple[int, int, int, int],
    ) -> BoundaryContext:
        y0, x0, y1, x1 = bounds
        return BoundaryContext(
            frame0=source[:1, y0:y1, x0:x1], noise_mask=noise_mask,
            decode_halo_before=source[max(0, window.start - 1):window.start, y0:y1, x0:x1],
            decode_halo_after=source[window.end:window.end + 1, y0:y1, x0:x1],
            source_bounds=bounds,
        )
