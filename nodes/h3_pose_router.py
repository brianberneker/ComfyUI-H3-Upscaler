"""Deterministic reference routing without mandatory landmark dependencies."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def validate_images(
    images: torch.Tensor, name: str, *, clamp: bool = False,
) -> torch.Tensor:
    if not isinstance(images, torch.Tensor) or images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError(f"{name} must be a nonempty [frames, height, width, 3] IMAGE")
    if min(images.shape) < 1 or not torch.isfinite(images).all():
        raise ValueError(f"{name} must have nonempty dimensions and finite values")
    tensor = images.detach().to(device="cpu", dtype=torch.float32)
    return tensor.clamp(0, 1) if clamp else tensor


class H3RefPoseRouter:
    CATEGORY = "video/MinimaxH3/upscale"
    RETURN_TYPES = ("IMAGE", "H3_REF_MODS")
    RETURN_NAMES = ("likeness_refs", "ref_mods")
    FUNCTION = "route"

    @classmethod
    def INPUT_TYPES(cls) -> dict:
        return {
            "required": {
                "source_images": ("IMAGE",),
                "likeness_refs": ("IMAGE",),
                "temporal_chunk_frames": ("INT", {"default": 73, "min": 5, "max": 141}),
            }
        }

    def route(
        self, source_images: torch.Tensor, likeness_refs: torch.Tensor,
        temporal_chunk_frames: int,
    ) -> tuple[torch.Tensor, dict]:
        from .h3_ref_upscaler import core_modules

        profiler, continuation, *_ = core_modules()
        source = validate_images(source_images, "source_images")
        refs = validate_images(likeness_refs, "likeness_refs")
        plan = profiler.solve_execution_plan(
            source.shape[2], source.shape[1], len(source),
            auto_profile_vram=False, temporal_chunk_frames=temporal_chunk_frames,
            overlap_frames=1,
        )
        windows = continuation.compute_chunk_windows(len(source), plan.chunk_frames, 1)

        def features(images: torch.Tensor) -> torch.Tensor:
            gray = images @ torch.tensor([0.2126, 0.7152, 0.0722])
            small = F.adaptive_avg_pool2d(gray[:, None], (8, 8)).flatten(1)
            return F.normalize(small - small.mean(dim=1, keepdim=True), dim=1)

        ref_features = features(refs)
        indices, weights = [], []
        for window in windows:
            descriptor = features(source[window.start:window.end]).mean(0)
            distances = (ref_features - descriptor).square().mean(1)
            indices.append(int(distances.argmin()))
            weights.append(torch.softmax(-distances * 8, dim=0).tolist())
        return refs[indices], {
            "method": "deterministic_luminance_layout",
            "windows": [(w.start, w.end) for w in windows],
            "reference_indices": indices,
            "weights": weights,
        }
