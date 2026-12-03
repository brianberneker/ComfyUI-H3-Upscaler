import pytest
import torch

from core.latent_tiling import (
    compute_spatial_tiles,
    create_tile_blend_mask,
    normalize_tile_accumulation,
)


@pytest.mark.parametrize("size", [(1, 1), (513, 329), (1024, 1024), (2051, 1101)])
@pytest.mark.parametrize("overlap", [0, 128, 480])
def test_grid_alignment_coverage_and_bounds(size, overlap):
    width, height = size
    coverage = torch.zeros(height, width, dtype=torch.int32)
    tiles = compute_spatial_tiles(width, height, 512, overlap)
    assert len(set(tiles)) == len(tiles)
    for tile in tiles:
        assert tile.x0 % 32 == tile.y0 % 32 == 0
        assert 0 <= tile.x0 < tile.x1 <= width
        assert 0 <= tile.y0 < tile.y1 <= height
        assert tile.x1 - tile.x0 <= 512 and tile.y1 - tile.y0 <= 512
        coverage[tile.y0:tile.y1, tile.x0:tile.x1] += 1
    assert (coverage > 0).all()


@pytest.mark.parametrize(
    "args",
    [(0, 100, 512, 0), (100, -1, 512, 0), (100, 100, 513, 0),
     (100, 100, 256, 0), (100, 100, 1568, 0), (100, 100, 512, 512),
     (100, 100, 512, -1), (100, 100, 512, 1)],
)
def test_invalid_tiles(args):
    with pytest.raises(ValueError):
        compute_spatial_tiles(*args)


def test_mask_cosine_midpoints_and_boundary_edges():
    mask = create_tile_blend_mask(20, 20, 4)
    ramp = torch.sin((torch.arange(4) + 0.5) * torch.pi / 8).square()
    torch.testing.assert_close(mask[10, :4], ramp)
    torch.testing.assert_close(mask[10, -4:], ramp.flip(0))
    assert mask.dtype == torch.float32 and (mask > 0).all()
    edges = dict(left=True, right=True, top=True, bottom=True)
    torch.testing.assert_close(create_tile_blend_mask(2, 3, 128, edges=edges), torch.ones(2, 3))


@pytest.mark.parametrize("overlap", [0, 1, 128])
def test_small_masks_remain_positive_and_symmetric(overlap):
    mask = create_tile_blend_mask(3, 2, overlap)
    assert (mask > 0).all()
    torch.testing.assert_close(mask, mask.flip((0, 1)))


def test_normalized_tiling_is_partition_of_unity_and_reconstructs_image():
    height, width = 701, 1111
    original = torch.rand(3, height, width)
    accumulated = torch.zeros_like(original)
    weights = torch.zeros(height, width)
    unity = torch.zeros_like(weights)
    for tile in compute_spatial_tiles(width, height, 512, 128):
        region = (..., slice(tile.y0, tile.y1), slice(tile.x0, tile.x1))
        mask = create_tile_blend_mask(
            tile.y1 - tile.y0, tile.x1 - tile.x0, 128,
            edges=dict(left=tile.x0 == 0, right=tile.x1 == width,
                       top=tile.y0 == 0, bottom=tile.y1 == height),
        )
        accumulated[region] += original[region] * mask
        weights[region] += mask
        unity[region] += mask
    torch.testing.assert_close(normalize_tile_accumulation(unity, weights), torch.ones_like(weights))
    torch.testing.assert_close(normalize_tile_accumulation(accumulated, weights), original)


@pytest.mark.parametrize(
    "args,kwargs",
    [
        ((0, 2, 1), {}), ((2, 2, -1), {}),
        ((2, 2, 1), {"edges": {"wrong": True}}),
        ((2, 2, 1), {"edges": {"left": 1}}),
    ],
)
def test_invalid_masks(args, kwargs):
    with pytest.raises(ValueError):
        create_tile_blend_mask(*args, **kwargs)


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
def test_normalization_rejects_uncovered_or_invalid_weights(value):
    with pytest.raises(ValueError, match="finite positive"):
        normalize_tile_accumulation(
            torch.ones(2, 3), torch.full((2, 3), value, dtype=torch.float32)
        )
