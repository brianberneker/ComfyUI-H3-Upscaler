"""Optional-runtime tests use stubs and never load model weights."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from core import colormnet_bridge, lora_compat
from core.colormnet_bridge import run_colormnet_prepass
from core.lora_compat import apply_h3_lora_filtered


@pytest.fixture
def cleanup(monkeypatch: pytest.MonkeyPatch) -> tuple[Mock, Mock]:
    collect, empty_cache = Mock(), Mock()
    monkeypatch.setattr(colormnet_bridge.gc, "collect", collect)
    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)
    return collect, empty_cache


def test_colormnet_absent_returns_same_frames_with_warning(cleanup: tuple[Mock, Mock]) -> None:
    frames = torch.zeros(1, 2, 2, 3)
    with pytest.warns(RuntimeWarning, match="real inference adapter"):
        assert run_colormnet_prepass(frames) is frames
    for operation in cleanup:
        operation.assert_called_once()


def test_colormnet_strict_absence_still_cleans_up(cleanup: tuple[Mock, Mock]) -> None:
    with pytest.raises(RuntimeError, match="unavailable"):
        run_colormnet_prepass(torch.zeros(1, 2, 2, 3), strict=True)
    for operation in cleanup:
        operation.assert_called_once()


def test_colormnet_passes_inference_arguments(cleanup: tuple[Mock, Mock]) -> None:
    frames, refs = torch.zeros(1, 2, 2, 3), torch.ones(1, 2, 2, 3)
    output = torch.full_like(frames, 0.25)

    def adapter(input_frames, color_refs=None, *, weights_path=None):
        assert input_frames is frames and color_refs is refs
        assert weights_path == "weights.pth"
        assert torch.is_inference_mode_enabled()
        return output

    assert run_colormnet_prepass(frames, refs, weights_path="weights.pth", adapter=adapter) is output
    for operation in cleanup:
        operation.assert_called_once()


def test_colormnet_propagates_adapter_failures_and_cleans_up(cleanup: tuple[Mock, Mock]) -> None:
    adapter = Mock(side_effect=RuntimeError("inference failed"))
    with pytest.raises(RuntimeError, match="inference failed"):
        run_colormnet_prepass(torch.zeros(1, 2, 2, 3), adapter=adapter)
    for operation in cleanup:
        operation.assert_called_once()


@pytest.mark.parametrize(
    "output",
    [torch.zeros(1, 2, 2), torch.full((1, 2, 2, 3), float("nan")), torch.ones(1, 2, 2, 3) * 2],
)
def test_colormnet_validates_adapter_output(output, cleanup: tuple[Mock, Mock]) -> None:
    with pytest.raises(ValueError):
        run_colormnet_prepass(torch.zeros(1, 2, 2, 3), adapter=Mock(return_value=output))
    for operation in cleanup:
        operation.assert_called_once()


class FakeModel:
    def __init__(self) -> None:
        self.weights = {
            "diffusion_model.block.weight": torch.zeros(4, 3),
            "diffusion_model.audio.weight": torch.zeros(4, 3),
            "diffusion_model.final_layer.weight": torch.zeros(4, 3),
        }
        self.model = SimpleNamespace(state_dict=lambda: self.weights)
        self.patches = {}

    def clone(self):
        clone = FakeModel()
        clone.weights = self.weights
        return clone

    def model_state_dict(self):
        return self.weights

    def add_patches(self, patches, strength_patch):
        self.patches.update(patches)
        self.strength = strength_patch
        return list(patches)


@pytest.fixture
def comfy(monkeypatch: pytest.MonkeyPatch):
    root = ModuleType("comfy")
    root.__path__ = []
    lora = ModuleType("comfy.lora")
    utils = ModuleType("comfy.utils")
    utils.load_torch_file = Mock(return_value={"raw": torch.ones(1)})
    lora.model_lora_keys_unet = Mock(
        return_value={
            "valid": "diffusion_model.block.weight",
            "audio": "diffusion_model.audio.weight",
            "head": "diffusion_model.final_layer.weight",
            "missing": "diffusion_model.missing.weight",
        }
    )
    lora.load_lora = Mock(return_value={})
    for name, module in [("comfy", root), ("comfy.lora", lora), ("comfy.utils", utils)]:
        monkeypatch.setitem(sys.modules, name, module)
    return lora, utils


@pytest.mark.parametrize("object_format", [False, True])
def test_lora_structural_patches_are_filtered_and_model_is_cloned(comfy, object_format: bool) -> None:
    lora, utils = comfy
    weights = (torch.ones(4, 2), torch.ones(2, 3), 2.0, None, None, None)
    patch = SimpleNamespace(name="lora", weights=weights) if object_format else ("lora", weights)
    lora.load_lora.return_value = {
        "diffusion_model.block.weight": patch,
        "diffusion_model.audio.weight": patch,
        "diffusion_model.final_layer.weight": patch,
        "missing.weight": patch,
    }
    original = FakeModel()
    with pytest.warns(RuntimeWarning, match="Skipping"):
        result = apply_h3_lora_filtered(original, "model.safetensors", 0.75)
    assert result is not original
    assert result.patches == {"diffusion_model.block.weight": patch}
    assert result.strength == 0.75 and not original.patches
    assert torch.count_nonzero(original.weights["diffusion_model.block.weight"]) == 0
    utils.load_torch_file.assert_called_once_with("model.safetensors", safe_load=True)
    assert lora.load_lora.call_args.args[1] == {"valid": "diffusion_model.block.weight"}


@pytest.mark.parametrize(
    "patch",
    [
        ("lora", (torch.ones(5, 2), torch.ones(2, 3))),
        ("lora", (torch.ones(4, 2), torch.ones(3, 3))),
        ("diff", (torch.ones(5, 3),)),
        ("set", (torch.ones(4, 4),)),
        ("future_format", {"nested": torch.ones(4, 3)}),
        SimpleNamespace(name=[], weights=[]),
        ("lora", (torch.ones(4, 2), torch.ones(2, 3), 1, None, None, [torch.ones(1)])),
        object(),
    ],
)
def test_lora_mismatched_and_unknown_structures_are_safely_skipped(comfy, patch) -> None:
    comfy[0].load_lora.return_value = {"diffusion_model.block.weight": patch}
    with pytest.warns(RuntimeWarning) as recorded:
        result = apply_h3_lora_filtered(FakeModel(), "model.safetensors", 1.0)
    assert not result.patches
    assert any("incompatible" in str(w.message) for w in recorded)


@pytest.mark.parametrize("kind", ["diff", "set"])
def test_lora_direct_delta_structures(comfy, kind: str) -> None:
    patch = (kind, (torch.ones(4, 3),))
    comfy[0].load_lora.return_value = {"diffusion_model.block.weight": patch}
    result = apply_h3_lora_filtered(FakeModel(), "model.safetensors", 1.0)
    assert result.patches["diffusion_model.block.weight"] is patch


def test_lora_sliced_target(comfy) -> None:
    target = ("diffusion_model.block.weight", (0, 1, 2))
    comfy[0].model_lora_keys_unet.return_value = {"slice": target}
    patch = ("lora", (torch.ones(2, 1), torch.ones(1, 3)))
    comfy[0].load_lora.return_value = {target: patch}
    result = apply_h3_lora_filtered(FakeModel(), "model.safetensors", 1.0)
    assert result.patches[target] is patch


def test_lora_unrelated_runtime_errors_propagate(comfy) -> None:
    comfy[1].load_torch_file.side_effect = RuntimeError("disk corruption")
    with pytest.raises(RuntimeError, match="disk corruption"):
        apply_h3_lora_filtered(FakeModel(), "model.safetensors", 1.0)


def test_lora_patcher_runtime_errors_propagate(comfy, monkeypatch: pytest.MonkeyPatch) -> None:
    comfy[0].load_lora.return_value = {
        "diffusion_model.block.weight": ("diff", (torch.ones(4, 3),))
    }
    monkeypatch.setattr(FakeModel, "add_patches", Mock(side_effect=RuntimeError("backend failed")))
    with pytest.raises(RuntimeError, match="backend failed"):
        apply_h3_lora_filtered(FakeModel(), "model.safetensors", 1.0)


def test_lora_safe_fallback_without_comfy_utils(comfy, monkeypatch: pytest.MonkeyPatch) -> None:
    original_import = lora_compat.importlib.import_module
    safetensors = SimpleNamespace(load_file=Mock(return_value={"raw": torch.ones(1)}))

    def import_module(name):
        if name == "comfy.utils":
            raise ModuleNotFoundError("No module named comfy.utils", name="comfy.utils")
        if name == "safetensors.torch":
            return safetensors
        return original_import(name)

    monkeypatch.setattr(lora_compat.importlib, "import_module", import_module)
    comfy[0].load_lora.return_value = {
        "diffusion_model.block.weight": ("diff", (torch.ones(4, 3),))
    }
    result = apply_h3_lora_filtered(FakeModel(), "model.safetensors", 1.0)
    assert result.patches
    safetensors.load_file.assert_called_once_with("model.safetensors", device="cpu")


def test_lora_missing_runtime_is_explicit(monkeypatch: pytest.MonkeyPatch) -> None:
    original_import = lora_compat.importlib.import_module

    def import_module(name):
        if name == "comfy.lora":
            raise ModuleNotFoundError("No module named comfy", name="comfy")
        return original_import(name)

    monkeypatch.setattr(lora_compat.importlib, "import_module", import_module)
    with pytest.raises(RuntimeError, match="requires the ComfyUI"):
        apply_h3_lora_filtered(FakeModel(), "model.safetensors", 1.0)


def test_lora_zero_strength_needs_no_runtime() -> None:
    original = FakeModel()
    assert apply_h3_lora_filtered(original, "unused", 0) is not original


def test_lora_nested_missing_dependency_is_not_hidden(comfy, monkeypatch: pytest.MonkeyPatch) -> None:
    def import_module(name):
        raise ModuleNotFoundError("No module named internal_backend", name="internal_backend")

    monkeypatch.setattr(lora_compat.importlib, "import_module", import_module)
    with pytest.raises(ModuleNotFoundError, match="internal_backend"):
        apply_h3_lora_filtered(FakeModel(), "model.safetensors", 1)
