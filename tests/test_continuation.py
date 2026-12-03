from pathlib import Path

import pytest
import torch

from core.continuation import (
    DiskLatentCache,
    blend_latent_overlap,
    compute_chunk_windows,
    compute_decode_halo,
    create_frozen_frame0_noise_mask,
)


@pytest.mark.parametrize("total", [1, 2, 18, 68, 69, 70, 137, 138, 139, 1000])
@pytest.mark.parametrize("overlap", [0, 1, 17, 68])
def test_windows_cover_without_gaps_or_duplicate_only_tail(total, overlap):
    windows = compute_chunk_windows(total, 69, overlap)
    assert windows[0].start == windows[0].overlap_frames == 0
    assert windows[-1].end == total
    covered = set()
    previous_end = 0
    for index, window in enumerate(windows):
        assert window.index == index
        assert 0 < window.end - window.start <= 69
        assert window.end > previous_end
        assert window.start <= previous_end
        assert window.overlap_frames == previous_end - window.start
        covered.update(range(window.start, window.end))
        previous_end = window.end
    assert covered == set(range(total))


def test_tiny_tail_keeps_real_overlap():
    windows = compute_chunk_windows(70, 69, 1)
    assert (windows[1].start, windows[1].end, windows[1].overlap_frames) == (68, 70, 1)


@pytest.mark.parametrize("args", [(0, 69, 1), (10, 0, 0), (10, 5, 5), (10, 5, -1)])
def test_invalid_windows(args):
    with pytest.raises(ValueError):
        compute_chunk_windows(*args)


def test_cosine_blend_math_and_gradients():
    prev = torch.zeros(1, 24, 5, 2, 2, requires_grad=True)
    curr = torch.ones(1, 24, 4, 2, 2, requires_grad=True)
    result = blend_latent_overlap(prev, curr, 3)
    assert result.shape == (1, 24, 6, 2, 2)
    expected = 0.5 - 0.5 * torch.cos((torch.arange(3) + 0.5) * torch.pi / 3)
    torch.testing.assert_close(result[0, 0, 2:5, 0, 0], expected)
    assert torch.all(result[:, :, :2] == 0)
    assert torch.all(result[:, :, 5:] == 1)
    result.sum().backward()
    assert prev.grad is not None and curr.grad is not None


@pytest.mark.parametrize("overlap", [0, 1, 3])
def test_blending_constants_and_full_overlap(overlap):
    tensor = torch.full((2, 24, 3, 2, 2), 7.0)
    result = blend_latent_overlap(tensor, tensor, overlap)
    assert result.shape[2] == 6 - overlap
    torch.testing.assert_close(result, torch.full_like(result, 7))


@pytest.mark.parametrize("error", ["shape", "dtype", "rank", "overlap", "integer"])
def test_invalid_blends(error):
    prev = torch.zeros(1, 24, 3, 2, 2)
    curr, overlap = prev.clone(), 1
    if error == "shape":
        curr = torch.zeros(1, 24, 3, 3, 2)
    elif error == "dtype":
        curr = curr.double()
    elif error == "rank":
        curr = curr[0]
    elif error == "integer":
        prev, curr = prev.long(), curr.long()
    else:
        overlap = 4
    with pytest.raises(ValueError):
        blend_latent_overlap(prev, curr, overlap)


def test_frozen_frame0_noise_hook():
    latents = torch.zeros(2, 24, 7, 3, 4, dtype=torch.float16)
    mask = create_frozen_frame0_noise_mask(latents)
    assert mask.shape == (2, 1, 7, 1, 1)
    assert mask.dtype == latents.dtype
    assert (mask[:, :, 0] == 0).all() and (mask[:, :, 1:] == 1).all()
    assert (create_frozen_frame0_noise_mask(latents, freeze_frame0=False) == 1).all()


def test_decode_halo_clips_and_crops():
    plan = compute_decode_halo(3, 7, 10, 2)
    assert (plan.start, plan.end, plan.crop_start, plan.crop_end) == (1, 9, 2, 6)
    source = torch.arange(10)
    torch.testing.assert_close(
        source[plan.start:plan.end][plan.crop_start:plan.crop_end], source[3:7]
    )
    edge = compute_decode_halo(0, 10, 10, 8)
    assert (edge.start, edge.end, edge.crop_start, edge.crop_end) == (0, 10, 0, 10)
    with pytest.raises(ValueError):
        compute_decode_halo(5, 4, 10)


def test_explicit_cache_resumes_and_preserves_directory(tmp_path):
    data = torch.arange(120, dtype=torch.float32).reshape(1, 2, 3, 4, 5)
    with DiskLatentCache(tmp_path / "resume") as cache:
        assert not cache.contains(0)
        cache.write(0, data.transpose(3, 4))
        cache.write(1, data.requires_grad_())
        assert cache.contains(0)
        assert cache.read(1).device.type == "cpu"
    assert (tmp_path / "resume").exists()
    with DiskLatentCache(tmp_path / "resume") as resumed:
        torch.testing.assert_close(resumed.read(0), data.transpose(3, 4))
        resumed.write(0, data)
        torch.testing.assert_close(resumed.read(0), data)
    assert not list(tmp_path.rglob("*.partial"))


def test_owned_cache_cleanup_and_closed_operations(monkeypatch, tmp_path):
    import core.continuation as continuation

    installation = tmp_path / "read-only-installation"
    installation.mkdir()
    monkeypatch.chdir(installation)
    monkeypatch.setattr(continuation.tempfile, "tempdir", str(tmp_path))
    cache = DiskLatentCache()
    directory = cache.directory
    assert directory.parent == Path(continuation.tempfile.gettempdir())
    assert directory.parent != Path.cwd()
    with pytest.raises(RuntimeError, match="inference failed"), cache:
        cache.write(0, torch.ones(1))
        raise RuntimeError("inference failed")
    assert not directory.exists()
    cache.close()
    with pytest.raises(RuntimeError, match="closed"):
        cache.contains(0)


@pytest.mark.parametrize("index", [-1, "../escape", 1.5, True])
def test_cache_rejects_unsafe_indices(tmp_path, index):
    with DiskLatentCache(tmp_path) as cache:
        for operation in (cache.contains, cache.read):
            with pytest.raises(ValueError):
                operation(index)
        with pytest.raises(ValueError):
            cache.write(index, torch.zeros(1))


def test_failed_atomic_write_preserves_previous_data(monkeypatch, tmp_path):
    import core.continuation as continuation

    with DiskLatentCache(tmp_path) as cache:
        cache.write(0, torch.ones(1))

        def fail(tensors, filename):
            Path(filename).write_bytes(b"partial")
            raise OSError("disk full")

        monkeypatch.setattr(continuation, "save_file", fail)
        with pytest.raises(OSError, match="disk full"):
            cache.write(0, torch.zeros(1))
        torch.testing.assert_close(cache.read(0), torch.ones(1))
        assert len(list(tmp_path.iterdir())) == 1
