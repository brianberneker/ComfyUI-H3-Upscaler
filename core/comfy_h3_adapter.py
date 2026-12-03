"""Native ComfyUI MiniMax H3 runtime adapter.

Bridges ``H3RefUpscaler`` to ComfyUI's built-in MiniMax H3 stack
(``comfy/ldm/minimax/``, ``comfy_extras/nodes_minimax_h3.py``, and
``comfy_extras/nodes_hunyuan.py``). All ComfyUI imports stay lazy so headless
tests run without a ComfyUI installation.
"""

from __future__ import annotations

import hashlib
import importlib
import logging
from typing import Any

import torch
import torch.nn.functional as F

from .vram_profiler import video_latent_t

logger = logging.getLogger(__name__)

_UPSCALER_CACHE: dict[str, Any] = {}


def is_comfy_h3_runtime_available(model: Any, vae: Any) -> bool:
    """Return True when running inside ComfyUI with a real VAE and model."""
    if not (callable(getattr(vae, "encode", None)) and callable(getattr(vae, "decode", None))):
        return False
    if getattr(model, "model", None) is None and not callable(getattr(model, "clone", None)):
        return False
    try:
        importlib.import_module("comfy.model_management")
    except ImportError:
        return False
    return True


def _load_latent_upscaler(checkpoint_name: str) -> Any:
    cached = _UPSCALER_CACHE.get(checkpoint_name)
    if cached is not None:
        return cached
    nodes_hunyuan = importlib.import_module("comfy_extras.nodes_hunyuan")
    result = nodes_hunyuan.LatentUpscaleModelLoader.execute(checkpoint_name)
    model = result[0] if isinstance(result, tuple) else getattr(result, "result", (result,))[0]
    _UPSCALER_CACHE[checkpoint_name] = model
    return model


class ComfyH3RuntimeAdapter:
    """Real ``H3RuntimeAdapter`` backed by ComfyUI's native MiniMax H3 nodes."""

    def __init__(self, latent_upscaler_name: str = "none") -> None:
        self._latent_upscaler_name = latent_upscaler_name
        digest = hashlib.sha256(f"comfy-h3-v1:{latent_upscaler_name}".encode()).hexdigest()[:16]
        self.cache_key = f"comfy-h3-v1-{digest}"

    def encode(self, frames: torch.Tensor, vae: Any) -> torch.Tensor:
        latents = vae.encode(frames[..., :3])
        if isinstance(latents, dict):
            latents = latents["samples"]
        if getattr(latents, "is_nested", False):
            latents = latents.tensors[0]
        return latents

    def upscale(
        self, latents: torch.Tensor, checkpoint: str, height: int, width: int,
    ) -> torch.Tensor:
        target_t = latents.shape[2]
        target_h, target_w = max(1, height // 16), max(1, width // 16)
        if tuple(latents.shape[2:]) == (target_t, target_h, target_w):
            return latents

        if self._latent_upscaler_name and self._latent_upscaler_name != "none":
            upscaler = _load_latent_upscaler(self._latent_upscaler_name)
            nodes_h3 = importlib.import_module("comfy_extras.nodes_minimax_h3")
            out = nodes_h3.MiniMaxH3LatentUpscaleWithModel.execute(
                upscaler, {"samples": latents}, width=width, height=height,
            )
            payload = out[0] if isinstance(out, tuple) else getattr(out, "result", (out,))[0]
            samples = payload["samples"]
            return samples.tensors[0] if getattr(samples, "is_nested", False) else samples

        return F.interpolate(
            latents, size=(target_t, target_h, target_w),
            mode="trilinear", align_corners=False,
        )

    def refine(
        self, latents: torch.Tensor, model: Any, controls: dict, boundary: Any,
    ) -> torch.Tensor:
        denoise = float(controls.get("denoise", 0.0))
        steps = int(controls.get("steps", 0))
        if denoise <= 0.0 or steps <= 0:
            return latents

        positive = controls.get("positive")
        if positive is None:
            logger.warning(
                "ComfyH3RuntimeAdapter: denoise=%.3f requested without 'positive' "
                "CONDITIONING connected; skipping DiT refinement and returning "
                "latent-upscaled output. Connect MiniMaxH3ImageToVideo, "
                "MiniMaxH3ReferenceToVideo, or CLIPTextEncode to 'positive' (or "
                "set denoise=0 for latent-upscaler-only mode).",
                denoise,
            )
            return latents

        comfy_nested = importlib.import_module("comfy.nested_tensor")
        comfy_mm = importlib.import_module("comfy.model_management")
        nodes_mod = importlib.import_module("nodes")

        # H3 DiT operates on joint AV NestedTensor latents; hold silent audio
        # while refining video and preserve original audio via passthrough.
        batch_size = latents.shape[0]
        frame_count = max(5, ((latents.shape[2] - 2) // 5) * 17 + 5)
        audio_t = round((frame_count / 24.0) * 40.0)
        audio_latent = torch.zeros(
            (batch_size, 32, 2, audio_t),
            device=latents.device,
            dtype=latents.dtype,
        )
        av_samples = comfy_nested.NestedTensor((latents, audio_latent))
        latent_dict: dict[str, Any] = {"samples": av_samples}

        if getattr(boundary, "noise_mask", None) is not None:
            latent_dict["noise_mask"] = boundary.noise_mask

        seed = int(controls.get("seed", 0))
        comfy_mm.soft_empty_cache()
        sampled = nodes_mod.common_ksampler(
            model=model,
            seed=seed,
            steps=steps,
            cfg=1.0,
            sampler_name="euler",
            scheduler="simple",
            positive=positive,
            negative=positive,
            latent=latent_dict,
            denoise=denoise,
        )[0]["samples"]
        return sampled.tensors[0] if getattr(sampled, "is_nested", False) else sampled

    def decode(
        self, latents: torch.Tensor, vae: Any, frames: int, height: int, width: int,
        boundary: Any,
    ) -> torch.Tensor:
        decoded = vae.decode(latents)
        if decoded.ndim == 5:
            decoded = decoded.reshape(-1, *decoded.shape[-3:])
        if decoded.shape[0] > frames:
            decoded = decoded[:frames]
        if decoded.shape[1] != height or decoded.shape[2] != width:
            decoded = F.interpolate(
                decoded.permute(0, 3, 1, 2), size=(height, width),
                mode="bilinear", align_corners=False,
            ).permute(0, 2, 3, 1)
        return decoded

    def latent_overlap_steps(self, frames: int) -> int:
        if frames <= 0:
            return 0
        return video_latent_t(frames)
