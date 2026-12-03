"""Optional, explicitly supplied inference bridge for a real ColorMNet model."""

from __future__ import annotations

import gc
import warnings
from os import PathLike
from typing import Protocol

import torch
from torch import Tensor


class ColorMNetAdapter(Protocol):
    """Integration contract implemented by an installed ColorMNet runtime."""

    def __call__(
        self,
        frames: Tensor,
        color_refs: Tensor | None = None,
        *,
        weights_path: str | PathLike[str] | None = None,
    ) -> Tensor:
        """Perform real colorization inference and return BHWC RGB frames."""
        ...


def run_colormnet_prepass(
    frames: Tensor,
    color_refs: Tensor | None = None,
    *,
    weights_path: str | PathLike[str] | None = None,
    adapter: ColorMNetAdapter | None = None,
    strict: bool = False,
) -> Tensor:
    """Run an injected inference adapter, or explicitly bypass unavailable support.

    Merely supplying a weights file cannot instantiate an unknown external
    architecture. Adapter failures propagate rather than silently producing
    uncolorized output. No heuristic or simulated colorization is performed.
    """
    try:
        if not isinstance(frames, Tensor):
            raise TypeError("frames must be a torch.Tensor")
        if frames.ndim != 4 or frames.shape[-1] != 3 or min(frames.shape[:3]) < 1:
            raise ValueError("frames must have nonempty BHWC RGB shape")
        if adapter is None:
            message = (
                "ColorMNet prepass unavailable: supply a real inference adapter "
                "and its model weights; returning frames unchanged."
            )
            if strict:
                raise RuntimeError(message)
            warnings.warn(message, RuntimeWarning, stacklevel=2)
            return frames
        with torch.inference_mode():
            result = adapter(frames, color_refs, weights_path=weights_path)
        if not isinstance(result, Tensor) or result.shape != frames.shape:
            raise ValueError("ColorMNet adapter must return a tensor matching BHWC input shape")
        if not result.is_floating_point() or not bool(torch.isfinite(result).all()):
            raise ValueError("ColorMNet adapter must return finite floating-point RGB")
        if bool(((result < 0) | (result > 1)).any()):
            raise ValueError("ColorMNet adapter RGB must be normalized to [0, 1]")
        return result
    finally:
        try:
            gc.collect()
        finally:
            torch.cuda.empty_cache()
