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
        "model", "vae", "latent_upscaler", "target_width", "target_height",
        "scale_factor", "refiner_lora", "refiner_strength",
        "extra_lora", "extra_lora_strength", "source_images", "positive", "likeness_refs",
        "ref_mods", "color_refs", "lighting_refs", "audio", "restoration_mode",
        "use_colormnet_prepass", "likeness_strength", "color_strength", "lighting_strength",
        "ref_retention", "highlight_recovery", "shadow_recovery", "luma_lock_strength",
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
        assert set(module.NODE_CLASS_MAPPINGS) == {
            "H3VRAMPlanner",
            "H3ExposureAndLumaRestore",
            "H3RefPoseRouter",
            "H3RefUpscaler",
        }
        assert set(module.NODE_DISPLAY_NAME_MAPPINGS) == set(module.NODE_CLASS_MAPPINGS)
    finally:
        for name in list(sys.modules):
            if name == spec.name or name.startswith(spec.name + "."):
                del sys.modules[name]


@pytest.mark.parametrize("frames", [1, 22, 45])
def test_preview_end_to_end_and_audio_passthrough(frames, caplog):
    source = torch.rand((frames, 16, 24, 3), generator=torch.Generator().manual_seed(7))
    audio = {"waveform": torch.zeros((1, 2, 100)), "sample_rate": 48000}
    images, mask, returned_audio = H3RefUpscaler().upscale(
        object(), object(), source_images=source, audio=audio,
        auto_profile_vram=False, temporal_chunk_frames=22, tile_size=512,
    )
    assert images.shape == (frames, 32, 48, 3)
    assert mask.shape == (frames, 32, 48)
    assert torch.isfinite(images).all() and torch.isfinite(mask).all()
    assert images.min() >= 0 and images.max() <= 1
    assert mask.min() >= 0 and mask.max() <= 1
    assert returned_audio is audio
    assert "PREVIEW ONLY" in caplog.text


def test_preview_cache_resume_and_input_invalidation(tmp_path, monkeypatch):
    source = torch.full((23, 16, 16, 3), 0.4)
    node = H3RefUpscaler()
    options = dict(
        source_images=source, disk_cache_dir=str(tmp_path), auto_profile_vram=False,
        temporal_chunk_frames=22, tile_size=512, luma_lock_strength=0.,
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
        temporal_chunk_frames=22, tile_size=512,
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
        model, object(), source_images=torch.rand(24, 16, 16, 3),
        temporal_chunk_frames=22, auto_profile_vram=False, color_strength=0.3,
    )
    assert adapter.calls == 2


def test_h3_adapter_padding_and_decoded_crop():
    class PackedAdapter:
        cache_key = ""

        def encode(self, frames, vae):
            assert frames.shape == (22, 32, 32, 3)
            return torch.zeros(1, 24, 7, 2, 2)

        def upscale(self, latents, checkpoint, height, width):
            assert (height, width) == (64, 64)
            return torch.zeros(1, 24, 7, 4, 4)

        def refine(self, latents, model, controls, boundary):
            assert not boundary.noise_mask[:, :, 0].any()
            assert boundary.source_bounds == (0, 0, 17, 25)
            return latents

        def latent_overlap_steps(self, frames):
            return 2 if frames <= 5 else ((frames - 5) // 17) * 5 + 2

        def decode(self, latents, vae, frames, height, width, boundary):
            return torch.full((frames, height, width, 3), 0.4)

    images, mask, _ = H3RefUpscaler().upscale(
        SimpleNamespace(h3_refupscale_adapter=PackedAdapter()), object(),
        source_images=torch.full((1, 17, 25, 3), 0.4), auto_profile_vram=False,
        temporal_chunk_frames=22,
    )
    assert images.shape == (1, 34, 50, 3)
    assert mask.shape == (1, 34, 50)
    torch.testing.assert_close(images, torch.full_like(images, 0.4))


def test_unclamped_float32_preserved_when_luma_lock_disabled():
    class HDRAdapter:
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

    hdr = torch.full((1, 16, 16, 3), 2.5, dtype=torch.float32)
    images, mask, _ = H3RefUpscaler().upscale(
        SimpleNamespace(h3_refupscale_adapter=HDRAdapter()), object(),
        source_images=hdr, scale_factor=1., auto_profile_vram=False,
        temporal_chunk_frames=5, luma_lock_strength=0.,
    )
    assert images.dtype == torch.float32
    torch.testing.assert_close(images, hdr)
    assert mask.min() >= 0 and mask.max() <= 1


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
        temporal_chunk_frames=22, luma_lock_strength=0.,
    )
    expected = F.interpolate(
        source.permute(0, 3, 1, 2), size=(round(17 * scale), round(25 * scale)),
        mode="bilinear", align_corners=False,
    ).permute(0, 2, 3, 1)
    # Fractional-scale output may require a second interpolation to a valid grid.
    torch.testing.assert_close(images, expected, atol=0.005, rtol=0.)


def test_router_deterministic_and_chunk_aligned():
    source = torch.rand((44, 16, 16, 3), generator=torch.Generator().manual_seed(3))
    refs = source[[0, 21]]
    router = H3RefPoseRouter()
    selected, mods = router.route(source, refs, 22)
    selected_again, mods_again = router.route(source, refs, 22)
    torch.testing.assert_close(selected, selected_again)
    assert mods == mods_again
    assert selected.shape[0] == 3
    assert mods["windows"] == [(0, 22), (21, 43), (42, 44)]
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
    from nodes.h3_exposure_luma import H3ExposureAndLumaRestore
    from nodes.h3_vram_planner import H3VRAMPlanner

    paths = sorted((ROOT / "workflows").glob("*.json"))
    assert [path.name for path in paths] == ["H3_RefUpscale_Master.json"]
    graph = json.loads(paths[0].read_text())
    assert isinstance(graph.get("nodes"), list) and isinstance(graph.get("links"), list)
    nodes_by_id = {n["id"]: n for n in graph["nodes"]}
    node_types = {n["type"] for n in graph["nodes"]}
    assert {
        "UNETLoader",
        "LoraLoaderModelOnly",
        "MiniMaxH3ContextWindows",
        "ResolutionSelector",
        "MiniMaxH3ReferenceToVideo",
        "MiniMaxH3LatentUpscaleWithModel",
        "KSampler",
        "VAEDecodeTiled",
        "H3VRAMPlanner",
        "H3RefPoseRouter",
        "H3ExposureAndLumaRestore",
    } <= node_types
    planner = next(n for n in graph["nodes"] if n["type"] == "H3VRAMPlanner")
    assert [o["name"] for o in planner["outputs"]] == list(H3VRAMPlanner.RETURN_NAMES)
    restore = next(n for n in graph["nodes"] if n["type"] == "H3ExposureAndLumaRestore")
    assert [o["name"] for o in restore["outputs"]] == list(H3ExposureAndLumaRestore.RETURN_NAMES)
    for link_id, src_id, src_slot, dst_id, dst_slot, _link_type in graph["links"]:
        assert src_id in nodes_by_id and dst_id in nodes_by_id
        assert 0 <= src_slot < len(nodes_by_id[src_id]["outputs"])
        assert 0 <= dst_slot < len(nodes_by_id[dst_id]["inputs"])
        assert nodes_by_id[dst_id]["inputs"][dst_slot]["link"] == link_id


def test_vram_planner_and_exposure_luma_restore_nodes():
    from nodes.h3_exposure_luma import H3ExposureAndLumaRestore
    from nodes.h3_vram_planner import H3VRAMPlanner

    ctx_len, ctx_ov, tile, tile_ov, report = H3VRAMPlanner().plan(
        1920, 1088, 73, auto_profile_vram=False, max_context_frames=73, overlap_frames=22,
    )
    assert ctx_len == 73 and ctx_ov == 22
    assert tile == 1024 and tile_ov == 128
    assert "H3 VRAM Plan" in report

    source = torch.full((5, 16, 16, 3), 0.4)
    restored = torch.full((7, 32, 32, 3), 0.6)
    out, mask = H3ExposureAndLumaRestore().restore(
        source, restored, "preserve_source_color", 0.5, 0.5, 0.8, 15,
    )
    assert out.shape == (5, 32, 32, 3)
    assert mask.shape == (5, 32, 32)
    # High-frequency detail in restored image survives when detail_preserve_radius > 0
    detailed = torch.full((1, 32, 32, 3), 0.5)
    detailed[:, :, ::2, :] = 0.7
    out_det, _ = H3ExposureAndLumaRestore().restore(
        source[:1], detailed, "monochrome_bw", 0.5, 0.5, 1.0, 7,
    )
    assert (out_det[:, :, 0, 0] - out_det[:, :, 1, 0]).abs().mean() > 0.1
    # Pure neutral B&W in monochrome_bw mode even if restored had color tint
    tinted = torch.tensor([[[[0.7, 0.5, 0.3]]]]).expand(1, 32, 32, 3).clone()
    out_bw, _ = H3ExposureAndLumaRestore().restore(
        source[:1], tinted, "monochrome_bw", 0.5, 0.5, 0.5, 7,
    )
    torch.testing.assert_close(out_bw[..., 0], out_bw[..., 1], atol=1e-3, rtol=0)
    torch.testing.assert_close(out_bw[..., 1], out_bw[..., 2], atol=1e-3, rtol=0)
    # Unclamped float32 passthrough when luma_lock_strength == 0 and use_restored_color
    hdr = torch.full((5, 32, 32, 3), 2.5)
    out_hdr, _ = H3ExposureAndLumaRestore().restore(
        source, hdr, "use_restored_color", 0.5, 0.5, 0.0, 0,
    )
    torch.testing.assert_close(out_hdr, hdr)


def test_comfy_h3_adapter_encode_upscale_decode_and_no_cond_warning(caplog):
    from core.comfy_h3_adapter import ComfyH3RuntimeAdapter

    class FakeVAE:
        def encode(self, frames):
            return torch.zeros((1, 24, 2, frames.shape[1] // 16, frames.shape[2] // 16))

        def decode(self, latents):
            t, h, w = 5, latents.shape[3] * 16, latents.shape[4] * 16
            return torch.full((1, t, h, w, 3), 0.5)

    adapter = ComfyH3RuntimeAdapter(latent_upscaler_name="none")
    latents = adapter.encode(torch.zeros((5, 32, 32, 3)), FakeVAE())
    assert latents.shape == (1, 24, 2, 2, 2)
    upscaled = adapter.upscale(latents, "none", 64, 64)
    assert upscaled.shape == (1, 24, 2, 4, 4)
    refined_zero = adapter.refine(upscaled, object(), {"denoise": 0.0, "steps": 4}, None)
    assert refined_zero is upscaled
    refined_no_cond = adapter.refine(upscaled, object(), {"denoise": 0.3, "steps": 4}, None)
    assert refined_no_cond is upscaled
    assert "without 'positive' CONDITIONING" in caplog.text
    decoded = adapter.decode(upscaled, FakeVAE(), 5, 64, 64, None)
    assert decoded.shape == (5, 64, 64, 3)
    assert adapter.latent_overlap_steps(5) == 2
    assert adapter.latent_overlap_steps(22) == 7


def test_target_resolution_and_scale_factor_fallback():
    from nodes.h3_ref_upscaler import resolve_target_size

    assert resolve_target_size(480, 854, 2.0) == (960, 1708)
    assert resolve_target_size(720, 1280, 2.0, target_width=1920, target_height=1088) == (1088, 1920)
    assert resolve_target_size(720, 1280, 2.0, target_width=1920, target_height=0) == (1080, 1920)
    assert resolve_target_size(720, 1280, 2.0, target_width=0, target_height=1080) == (1080, 1920)
    with pytest.raises(ValueError, match="nonnegative"):
        resolve_target_size(720, 1280, 2.0, target_width=-32, target_height=0)
