"""Conservative structural LoRA loading without a mandatory ComfyUI import."""

from __future__ import annotations

import importlib
import math
import warnings
from collections.abc import Mapping, Sequence
from os import PathLike
from typing import Any, Protocol, TypeVar

from torch import Tensor


class PatchableModel(Protocol):
    """The ModelPatcher surface used by this integration."""

    model: Any

    def clone(self) -> Any: ...

    def model_state_dict(self) -> Mapping[str, Tensor]: ...

    def add_patches(
        self, patches: Mapping[Any, Any], strength_patch: float
    ) -> Any: ...


ModelT = TypeVar("ModelT", bound=PatchableModel)


def _target_shape(
    target: Any, state: Mapping[str, Tensor]
) -> tuple[int, ...] | None:
    offset = None
    if isinstance(target, str):
        key = target
    elif (
        isinstance(target, tuple)
        and len(target) == 2
        and isinstance(target[0], str)
    ):
        key, offset = target
    else:
        return None
    # Attention to_out/out_proj and U-Net output_blocks are not output heads.
    parts = key.lower().split(".")
    heads = {"out", "output", "output_head", "output_projection", "proj_out", "final_layer"}
    if "audio" in key.lower() or any(part in heads for part in parts):
        return None
    weight = state.get(key)
    if not isinstance(weight, Tensor):
        return None
    shape = list(weight.shape)
    if offset is not None:
        if (
            not isinstance(offset, tuple)
            or len(offset) != 3
            or not all(isinstance(value, int) and not isinstance(value, bool) for value in offset)
        ):
            return None
        dimension, start, length = offset
        if not -len(shape) <= dimension < len(shape):
            return None
        if start < 0 or length <= 0 or start + length > shape[dimension]:
            return None
        shape[dimension] = length
    return tuple(shape)


def _compatible_patch(patch: Any, shape: tuple[int, ...]) -> bool:
    """Inspect known structures; do not materialize a full weight or guess formats."""
    if isinstance(patch, (tuple, list)):
        if len(patch) == 1 and isinstance(patch[0], Tensor):
            kind, weights = "diff", patch
        elif len(patch) == 2 and isinstance(patch[0], str):
            kind, weights = patch
        else:
            return False
    else:
        # Current ComfyUI uses WeightAdapter objects rather than tagged tuples.
        kind = getattr(patch, "name", None)
        weights = getattr(patch, "weights", None)
    if not isinstance(kind, str) or not isinstance(weights, (tuple, list)):
        return False
    if kind in {"diff", "set"}:
        return (
            len(weights) == 1
            and isinstance(weights[0], Tensor)
            and tuple(weights[0].shape) == shape
        )
    if kind == "lora":
        if len(weights) < 2:
            return False
        up, down = weights[:2]
        if not isinstance(up, Tensor) or not isinstance(down, Tensor):
            return False
        if up.ndim < 2 or down.ndim < 2 or min(*up.shape, *down.shape) < 1:
            return False
        mid = weights[3] if len(weights) > 3 else None
        reshape = weights[5] if len(weights) > 5 else None
        if reshape is not None:
            if (
                not isinstance(reshape, Sequence)
                or not all(isinstance(value, int) for value in reshape)
                or tuple(reshape) != shape
            ):
                return False
        if mid is None:
            if math.prod(up.shape[1:]) != down.shape[0]:
                return False
            elements = up.shape[0] * math.prod(down.shape[1:])
        else:
            if not isinstance(mid, Tensor) or mid.ndim != 4 or down.ndim < 2:
                return False
            if (
                math.prod(down.shape[2:]) != 1
                or down.shape[0] != mid.shape[1]
                or math.prod(up.shape[1:]) != mid.shape[0]
            ):
                return False
            elements = up.shape[0] * down.shape[1] * math.prod(mid.shape[2:])
        if not shape or up.shape[0] != shape[0] or elements != math.prod(shape):
            return False
        dora = weights[4] if len(weights) > 4 else None
        if dora is not None:
            if not isinstance(dora, Tensor):
                return False
            if tuple(dora.shape) not in {(shape[0],), (shape[0],) + (1,) * (len(shape) - 1)}:
                return False
        return True
    # New/custom adapters cannot be safely shape-checked by treating their
    # nested tensors as direct weight deltas. Leave them unapplied explicitly.
    return False


def apply_h3_lora_filtered(
    model: ModelT, lora_path: str | PathLike[str], strength: float
) -> ModelT:
    """Clone and attach compatible LoRA patches, never modifying shared weights.

    ComfyUI maps checkpoint keys to actual model targets and constructs patches.
    Known diff/set and LoRA/LoCon structures (legacy tuples and current adapter
    objects) are validated without applying them. Unknown formats, missing
    targets, audio paths and output heads are skipped with a warning. Runtime
    failures unrelated to optional imports are intentionally not suppressed.
    """
    if not math.isfinite(strength):
        raise ValueError("strength must be finite")
    cloned: ModelT = model.clone()
    if cloned is model:
        raise ValueError("model.clone() must return a distinct model patcher")
    if strength == 0:
        return cloned
    try:
        comfy_lora = importlib.import_module("comfy.lora")
    except ModuleNotFoundError as error:
        if error.name not in {"comfy", "comfy.lora"}:
            raise
        raise RuntimeError("Applying H3 LoRA requires the ComfyUI LoRA runtime") from error
    try:
        comfy_utils = importlib.import_module("comfy.utils")
    except ModuleNotFoundError as error:
        if error.name not in {"comfy", "comfy.utils"}:
            raise
        comfy_utils = None
    if comfy_utils is not None and hasattr(comfy_utils, "load_torch_file"):
        checkpoint = comfy_utils.load_torch_file(str(lora_path), safe_load=True)
    else:
        try:
            safetensors = importlib.import_module("safetensors.torch")
        except ModuleNotFoundError as error:
            if error.name not in {"safetensors", "safetensors.torch"}:
                raise
            raise RuntimeError(
                "Safe LoRA loading requires comfy.utils or safetensors"
            ) from error
        checkpoint = safetensors.load_file(str(lora_path), device="cpu")
    if not isinstance(checkpoint, Mapping):
        raise ValueError("LoRA checkpoint must be a mapping")
    state = (
        model.model_state_dict()
        if callable(getattr(model, "model_state_dict", None))
        else model.model.state_dict()
    )
    key_map = comfy_lora.model_lora_keys_unet(model.model, {})
    key_map = {
        key: target
        for key, target in key_map.items()
        if _target_shape(target, state) is not None
    }
    patches = comfy_lora.load_lora(checkpoint, key_map)
    filtered = {}
    for target, patch in patches.items():
        shape = _target_shape(target, state)
        if shape is None or not _compatible_patch(patch, shape):
            warnings.warn(
                f"Skipping incompatible or unsupported H3 LoRA target {target!r}",
                RuntimeWarning,
                stacklevel=2,
            )
            continue
        filtered[target] = patch
    if filtered:
        cloned.add_patches(filtered, strength)
    else:
        warnings.warn("No compatible H3 LoRA patches found", RuntimeWarning, stacklevel=2)
    return cloned
