import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from nodes.h3_pose_router import H3RefPoseRouter
from nodes.h3_ref_upscaler import H3RefUpscaler, PreviewAdapter

ROOT = Path(__file__).resolve().parents[1]


def test_schema_and_optional_comfy_imports(monkeypatch):
    monkeypatch.setitem(sys.modules, "folder_paths", SimpleNamespace(
        get_filename_list=lambda category: ["upscaler.safetensors"]
        if category == "latent_upscale_models" else ["refiner.safetensors"],
    ))
    schema = H3RefUpscaler.INPUT_TYPES()
    all_inputs = schema["required"] | schema["optional"]
    expected = {
        "model", "vae", "latent_upscaler", "refiner_lora", "refiner_strength",
        "extra_lora", "extra_lora_strength", "source_images", "likeness_refs", "ref_mods",
        "color_refs", "lighting_refs", "audio", "restoration_mode", "use_colormnet_prepass",
        "likeness_strength", "color_strength", "lighting_strength", "ref_retention",
        "highlight_recovery", "shadow_recovery", "luma_lock_strength", "scale_factor",
        "sharpness_tier", "denoise", "steps", "auto_profile_vram", "vram_headroom_gb",
        "temporal_chunk_frames", "overlap_frames", "tile_size", "tile_overlap", "disk_cache_dir",
    }
    assert set(all_inputs) == expected
    assert all_inputs["latent_upscaler"][0] == ["upscaler.safetensors"]
    assert H3RefUpscaler.RETURN_TYPES == ("IMAGE", "MASK", "AUDIO")
    assert H3RefUpscaler.RETURN_NAMES == ("images", "recovery_mask", "audio")
    assert H3RefPoseRouter.CATEGORY == H3RefUpscaler.CATEGORY


def test_registration_without_comfyui():
    spec = importlib.util.spec_from_file_location(
        "h3_registry_test", ROOT / "__init__.py",
        submodule_search_locations=[str(ROOT)],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        assert set(module.NODE_CLASS_MAPPINGS) == {"H3RefUpscaler", "H3RefPoseRouter"}
        assert set(module.NODE_DISPLAY_NAME_MAPPINGS) == set(module.NODE_CLASS_MAPPINGS)
    finally:
        for name in list(sys.modules):
            if name == spec.name or name.startswith(spec.name + "."):
                del sys.modules[name]


@pytest.mark.parametrize("frames", [1, 18, 37])
def test_preview_end_to_end_and_audio_passthrough(frames, caplog):
    source = torch.rand((frames, 16, 24, 3), generator=torch.Generator().manual_seed(7))
    audio = {"waveform": torch.zeros((1, 2, 100)), "sample_rate": 48000}
    images, mask, returned_audio = H3RefUpscaler().upscale(
        object(), object(), source_images=source, audio=audio,
        auto_profile_vram=False, temporal_chunk_frames=18, tile_size=512,
    )
    assert images.shape == (frames, 32, 48, 3)
    assert mask.shape == (frames, 32, 48)
    assert torch.isfinite(images).all() and torch.isfinite(mask).all()
    assert images.min() >= 0 and images.max() <= 1
    assert mask.min() >= 0 and mask.max() <= 1
    assert returned_audio is audio
    assert "PREVIEW ONLY" in caplog.text


def test_preview_cache_resume_and_input_invalidation(tmp_path, monkeypatch):
    source = torch.full((19, 16, 16, 3), 0.4)
    node = H3RefUpscaler()
    options = dict(
        source_images=source, disk_cache_dir=str(tmp_path), auto_profile_vram=False,
        temporal_chunk_frames=18, tile_size=512, luma_lock_strength=0.,
    )
    first = node.upscale(object(), object(), **options)[0]
    original_encode = PreviewAdapter.encode

    def fail(*args):
        raise AssertionError("resume should reuse cached tensors")

    monkeypatch.setattr(PreviewAdapter, "encode", fail)
    second = node.upscale(object(), object(), **options)[0]
    torch.testing.assert_close(first, second)
    monkeypatch.setattr(PreviewAdapter, "encode", original_encode)
    third = node.upscale(object(), object(), **{**options, "source_images": source + 0.1})[0]
    assert not torch.allclose(second, third)


def test_cache_separates_equal_bytes_with_different_shapes(tmp_path):
    node = H3RefUpscaler()
    options = dict(
        disk_cache_dir=str(tmp_path), auto_profile_vram=False,
        temporal_chunk_frames=18, tile_size=512,
    )
    a = node.upscale(
        object(), object(), source_images=torch.full((1, 16, 32, 3), 0.4), **options,
    )[0]
    b = node.upscale(
        object(), object(), source_images=torch.full((1, 32, 16, 3), 0.4), **options,
    )[0]
    assert a.shape == (1, 32, 64, 3)
    assert b.shape == (1, 64, 32, 3)
    assert len(list(tmp_path.iterdir())) == 2


def test_adapter_boundary_and_controls(tmp_path):
    class RecordingAdapter(PreviewAdapter):
        cache_key = "test-adapter"

        def refine(self, latents, model, controls, boundary):
            assert torch.count_nonzero(boundary.noise_mask[:, :, :1]) == 0
            assert controls["color_strength"] == 0.3
            assert boundary.frame0.shape[0] == 1
            self.calls += 1
            return latents

    adapter = RecordingAdapter()
    adapter.calls = 0
    model = SimpleNamespace(h3_refupscale_adapter=adapter)
    H3RefUpscaler().upscale(
        model, object(), source_images=torch.rand(20, 16, 16, 3),
        temporal_chunk_frames=18, auto_profile_vram=False, color_strength=0.3,
    )
    assert adapter.calls == 2


def test_h3_adapter_padding_and_decoded_crop():
    class PackedAdapter:
        cache_key = ""

        def encode(self, frames, vae):
            assert frames.shape == (18, 32, 32, 3)
            return torch.zeros(1, 24, 6, 2, 2)

        def upscale(self, latents, checkpoint, height, width):
            assert (height, width) == (64, 64)
            return torch.zeros(1, 24, 6, 4, 4)

        def refine(self, latents, model, controls, boundary):
            assert not boundary.noise_mask[:, :, 0].any()
            assert boundary.source_bounds == (0, 0, 17, 25)
            return latents

        def latent_overlap_steps(self, frames):
            return (frames + 3) // 4

        def decode(self, latents, vae, frames, height, width, boundary):
            return torch.full((frames, height, width, 3), 0.4)

    images, mask, _ = H3RefUpscaler().upscale(
        SimpleNamespace(h3_refupscale_adapter=PackedAdapter()), object(),
        source_images=torch.full((1, 17, 25, 3), 0.4), auto_profile_vram=False,
        temporal_chunk_frames=18,
    )
    assert images.shape == (1, 34, 50, 3)
    assert mask.shape == (1, 34, 50)
    torch.testing.assert_close(images, torch.full_like(images, 0.4))


def test_tiled_preview_has_no_dark_borders_or_seams():
    images, _, _ = H3RefUpscaler().upscale(
        object(), object(), source_images=torch.full((1, 20, 600, 3), 0.4),
        scale_factor=1., auto_profile_vram=False, tile_size=512,
    )
    torch.testing.assert_close(images, torch.full_like(images, 0.4))


@pytest.mark.parametrize("scale", [1., 1.5, 2., 4.])
def test_padded_h3_adapter_preserves_image_geometry(scale):
    class GeometryAdapter:
        cache_key = ""

        def encode(self, frames, vae):
            return frames.permute(3, 0, 1, 2)[None].repeat(1, 8, 1, 1, 1)

        def upscale(self, latents, checkpoint, height, width):
            images = latents[0].permute(1, 0, 2, 3)
            return F.interpolate(
                images, (height, width), mode="bilinear", align_corners=False,
            ).permute(1, 0, 2, 3)[None]

        def refine(self, latents, model, controls, boundary):
            return latents

        def latent_overlap_steps(self, frames):
            return frames

        def decode(self, latents, vae, frames, height, width, boundary):
            return latents[0, :3].permute(1, 2, 3, 0)

    source = torch.linspace(0.2, 0.8, 17)[:, None, None].expand(17, 25, 3)[None]
    images, _, _ = H3RefUpscaler().upscale(
        SimpleNamespace(h3_refupscale_adapter=GeometryAdapter()), object(),
        source_images=source, scale_factor=scale, auto_profile_vram=False,
        temporal_chunk_frames=18, luma_lock_strength=0.,
    )
    expected = F.interpolate(
        source.permute(0, 3, 1, 2), size=(round(17 * scale), round(25 * scale)),
        mode="bilinear", align_corners=False,
    ).permute(0, 2, 3, 1)
    # Fractional-scale output may require a second interpolation to a valid grid.
    torch.testing.assert_close(images, expected, atol=0.005, rtol=0.)


def test_router_deterministic_and_chunk_aligned():
    source = torch.rand((36, 16, 16, 3), generator=torch.Generator().manual_seed(3))
    refs = source[[0, 17]]
    router = H3RefPoseRouter()
    selected, mods = router.route(source, refs, 18)
    selected_again, mods_again = router.route(source, refs, 18)
    torch.testing.assert_close(selected, selected_again)
    assert mods == mods_again
    assert selected.shape[0] == 3
    assert mods["windows"] == [(0, 18), (17, 35), (34, 36)]
    for weights in mods["weights"]:
        assert sum(weights) == pytest.approx(1.0)


@pytest.mark.parametrize("options", [
    {}, {"source_images": torch.empty(0, 2, 2, 3)},
    {"source_images": torch.full((1, 2, 2, 3), float("nan"))},
    {"source_images": torch.rand(1, 2, 2, 3), "scale_factor": -1},
    {"source_images": torch.rand(1, 2, 2, 3), "color_strength": 1.1},
])
def test_bad_inputs(options):
    with pytest.raises(ValueError):
        H3RefUpscaler().upscale(object(), object(), **options)


def test_single_master_workflow_matches_schema():
    schema = H3RefUpscaler.INPUT_TYPES()
    paths = sorted((ROOT / "workflows").glob("*.json"))
    assert [path.name for path in paths] == ["H3_RefUpscale_Master.json"]
    for path in paths:
        graph = json.loads(path.read_text())
        upscalers = [n for n in graph.values() if n["class_type"] == "H3RefUpscaler"]
        assert len(upscalers) == 1
        inputs = upscalers[0]["inputs"]
        assert set(schema["required"]) <= inputs.keys()
        assert set(inputs) <= (schema["required"] | schema["optional"]).keys()
        for node in graph.values():
            for value in node["inputs"].values():
                if isinstance(value, list):
                    assert str(value[0]) in graph and isinstance(value[1], int)
