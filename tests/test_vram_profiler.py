import sys
from types import ModuleType

import pytest

from core import vram_profiler as vp


def test_manual_snaps_but_does_not_fit():
    plan = vp.solve_execution_plan(
        1920, 1080, 200, auto_profile_vram=False,
        temporal_chunk_frames=75, tile_size=1055, tile_overlap=143,
        available_vram_gb=1,
    )
    assert (plan.chunk_frames, plan.tile_size, plan.tile_overlap) == (73, 1024, 128)
    assert not plan.fits_vram
    assert plan.memory_source == "provided"
    assert plan.estimated_peak_gb == (
        plan.latent_bytes + plan.activation_bytes + plan.workspace_bytes + plan.model_bytes
    ) / vp.GIB


def test_latent_estimate_uses_h3_17k_plus_5_temporal_and_spatial_ceil():
    assert [vp.video_latent_t(n) for n in (5, 22, 73, 141)] == [2, 7, 22, 42]
    plan = vp.solve_execution_plan(
        513, 333, 1, auto_profile_vram=False, temporal_chunk_frames=22,
        available_vram_gb=24,
    )
    assert plan.latent_bytes == 24 * 7 * 33 * 21 * 2
    assert plan.chunk_frames == 22


def test_low_and_high_vram_plans_scale():
    low = vp.solve_execution_plan(1920, 1080, 300, available_vram_gb=4)
    high = vp.solve_execution_plan(1920, 1080, 300, available_vram_gb=24)
    assert low.fits_vram and high.fits_vram
    assert low.chunk_frames * low.tile_size**2 < high.chunk_frames * high.tile_size**2
    assert high.chunk_frames == 73 and high.tile_size == 1024
    assert low.chunk_frames in vp.H3_CHUNK_FRAMES
    assert low.tile_size % 32 == 0


def test_insufficient_memory():
    with pytest.raises(MemoryError, match="Insufficient VRAM"):
        vp.solve_execution_plan(1920, 1080, 100, available_vram_gb=2.1)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"width": 0}, {"height": -1}, {"total_frames": 0}, {"width": 1.5},
        {"temporal_chunk_frames": 4}, {"tile_size": 511}, {"tile_size": 1537},
        {"tile_overlap": -1}, {"tile_overlap": 1024}, {"overlap_frames": 73},
        {"overlap_frames": -1}, {"overlap_frames": True},
        {"available_vram_gb": 0}, {"available_vram_gb": float("nan")},
        {"vram_headroom_gb": -1}, {"vram_headroom_gb": float("inf")},
    ],
)
def test_invalid_inputs(kwargs):
    arguments = dict(width=1024, height=1024, total_frames=100, available_vram_gb=24)
    arguments.update(kwargs)
    with pytest.raises(ValueError):
        vp.solve_execution_plan(**arguments)


def test_automatic_overlap_limits_are_preserved():
    plan = vp.solve_execution_plan(
        1024, 1024, 100, available_vram_gb=24,
        tile_overlap=600, overlap_frames=20,
    )
    assert plan.tile_size > plan.tile_overlap
    assert plan.chunk_frames > plan.overlap_frames


def test_comfy_free_memory_has_priority(monkeypatch):
    comfy = ModuleType("comfy")
    mm = ModuleType("comfy.model_management")
    mm.get_free_memory = lambda: (12 * vp.GIB, 0)
    comfy.model_management = mm
    monkeypatch.setitem(sys.modules, "comfy", comfy)
    monkeypatch.setitem(sys.modules, "comfy.model_management", mm)
    monkeypatch.setattr(vp.torch.cuda, "mem_get_info", lambda: pytest.fail("CUDA queried"))
    plan = vp.solve_execution_plan(1024, 1024, 18)
    assert plan.memory_source == "comfy"
    assert plan.available_vram_gb == 12


@pytest.mark.parametrize("cuda_available,source", [(True, "cuda"), (False, "cpu-fallback")])
def test_cuda_and_cpu_fallback(monkeypatch, cuda_available, source):
    monkeypatch.setitem(sys.modules, "comfy", None)
    monkeypatch.setitem(sys.modules, "comfy.model_management", None)
    monkeypatch.setattr(vp.torch.cuda, "is_available", lambda: cuda_available)
    monkeypatch.setattr(vp.torch.cuda, "mem_get_info", lambda: (10 * vp.GIB, 12 * vp.GIB))
    plan = vp.solve_execution_plan(1024, 1024, 18)
    assert plan.memory_source == source
    assert plan.fits_vram


def test_broken_cuda_uses_safe_cpu_fallback(monkeypatch):
    monkeypatch.setitem(sys.modules, "comfy", None)
    monkeypatch.setattr(vp.torch.cuda, "is_available", lambda: True)

    def broken():
        raise RuntimeError("no driver")

    monkeypatch.setattr(vp.torch.cuda, "mem_get_info", broken)
    assert vp._free_vram() == (vp.CPU_FALLBACK_VRAM_GB, "cpu-fallback")
