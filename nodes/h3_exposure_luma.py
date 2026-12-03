"""Standalone exposure recovery mask and LAB luminance harmonization node."""

from __future__ import annotations

import importlib
import math

import torch
import torch.nn.functional as F

from .h3_pose_router import validate_images


def _image_modules() -> tuple:
    prefix = f"{__package__.rsplit('.', 1)[0]}." if "." in __package__ else ""
    return (
        importlib.import_module(f"{prefix}core.exposure_masks"),
        importlib.import_module(f"{prefix}core.lab_harmonizer"),
    )


COLOR_MODES = ["preserve_source_color", "monochrome_bw", "use_restored_color"]


class H3ExposureAndLumaRestore:
    CATEGORY = "video/MinimaxH3/upscale"
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("images", "recovery_mask")
    FUNCTION = "restore"

    @classmethod
    def INPUT_TYPES(cls) -> dict:
        return {
            "required": {
                "source_images": ("IMAGE",),
                "restored_images": ("IMAGE",),
                "color_mode": (COLOR_MODES,),
                "highlight_recovery": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0}),
                "shadow_recovery": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0}),
                "luma_lock_strength": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 1.0}),
                "detail_preserve_radius": ("INT", {"default": 15, "min": 0, "max": 64}),
            },
        }

    def restore(
        self,
        source_images: torch.Tensor,
        restored_images: torch.Tensor,
        color_mode: str = "preserve_source_color",
        highlight_recovery: float = 0.5,
        shadow_recovery: float = 0.5,
        luma_lock_strength: float = 0.8,
        detail_preserve_radius: int = 15,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if color_mode not in COLOR_MODES:
            raise ValueError(f"Unknown color_mode: {color_mode!r}")
        for name, val in (
            ("highlight_recovery", highlight_recovery),
            ("shadow_recovery", shadow_recovery),
            ("luma_lock_strength", luma_lock_strength),
        ):
            if not math.isfinite(val) or not 0.0 <= val <= 1.0:
                raise ValueError(f"{name} must be finite and in [0, 1]")

        source = validate_images(source_images, "source_images")
        restored = validate_images(restored_images, "restored_images")

        # Align frame count when decoded video was padded to the 17k + 5 grid.
        frames = min(source.shape[0], restored.shape[0])
        source = source[:frames]
        restored = restored[:frames]

        height, width = restored.shape[1], restored.shape[2]
        exposure, lab = _image_modules()
        out_images = torch.empty((frames, height, width, 3), dtype=torch.float32)
        out_mask = torch.empty((frames, height, width), dtype=torch.float32)
        chunk_size = 16
        for start in range(0, frames, chunk_size):
            end = min(start + chunk_size, frames)
            src_chunk = source[start:end]
            res_chunk = restored[start:end]
            if src_chunk.shape[1] != height or src_chunk.shape[2] != width:
                src_chunk = F.interpolate(
                    src_chunk.permute(0, 3, 1, 2),
                    size=(height, width),
                    mode="bilinear",
                    align_corners=False,
                ).permute(0, 2, 3, 1)
            working_source = src_chunk.clamp(0.0, 1.0)
            highlights, shadows = exposure.compute_exposure_recovery_masks(working_source)
            mask_chunk = (
                highlights * highlight_recovery + shadows * shadow_recovery
            ).clamp(0.0, 1.0)
            out_mask[start:end] = mask_chunk
            if luma_lock_strength == 0.0 and color_mode == "use_restored_color":
                out_images[start:end] = res_chunk
            else:
                out_images[start:end] = lab.harmonize_lab_luminance(
                    working_source,
                    res_chunk.clamp(0.0, 1.0),
                    mask_chunk,
                    luma_lock_strength,
                    color_mode == "monochrome_bw",
                    detail_preserve_radius=detail_preserve_radius,
                    color_mode=color_mode,
                ).clamp(0.0, 1.0)
        return out_images, out_mask
