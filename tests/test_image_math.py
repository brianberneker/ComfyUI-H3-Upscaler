"""Numerical coverage for exposure recovery and CIELAB luminance locking."""

import numpy as np
import pytest
import torch
from skimage.color import rgb2lab

from core.exposure_masks import (
    compute_exposure_recovery_masks,
    downsample_mask_to_latent,
)
from core.lab_harmonizer import harmonize_lab_luminance


def test_exposure_detection_uses_rec709_luma() -> None:
    frames = torch.tensor(
        [[[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0],
           [1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]]]
    )
    highlights, shadows = compute_exposure_recovery_masks(frames, feather_radius=0)
    torch.testing.assert_close(highlights, torch.tensor([[[0., 0., 0., 1., 0., 0.]]]))
    torch.testing.assert_close(shadows, torch.tensor([[[0., 0., 1., 0., 1., 0.]]]))
    assert highlights.dtype == shadows.dtype == torch.float32


def test_feathering_preserves_clipped_pixels_and_adds_soft_outer_mask() -> None:
    frames = torch.full((2, 31, 31, 3), 0.5)
    frames[0, 15, 15] = 1
    frames[1, 15, 15] = 0
    highlights, shadows = compute_exposure_recovery_masks(frames, feather_radius=6)
    assert highlights[0, 15, 15] == shadows[1, 15, 15] == 1
    assert 0 < highlights[0, 15, 19] < 1
    assert 0 < shadows[1, 15, 19] < 1
    assert highlights[1].count_nonzero() == shadows[0].count_nonzero() == 0
    assert highlights.min() >= 0 and highlights.max() <= 1


@pytest.mark.parametrize("value", [0.0, 1.0])
def test_fully_clipped_small_images_keep_edges(value: float) -> None:
    highlights, shadows = compute_exposure_recovery_masks(np.full((1, 2, 3, 3), value))
    expected = highlights if value else shadows
    torch.testing.assert_close(expected, torch.ones_like(expected))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"highlight_thresh": 0.1, "shadow_thresh": 0.9},
        {"highlight_thresh": float("nan")},
        {"shadow_thresh": -0.1},
        {"feather_radius": -1},
        {"feather_radius": 1.5},
    ],
)
def test_invalid_exposure_parameters(kwargs: dict) -> None:
    with pytest.raises((TypeError, ValueError)):
        compute_exposure_recovery_masks(torch.zeros(1, 2, 2, 3), **kwargs)


@pytest.mark.parametrize(
    "frames",
    [
        torch.zeros(2, 2, 3),
        torch.zeros(1, 0, 2, 3),
        torch.full((1, 2, 2, 3), float("nan")),
        torch.full((1, 2, 2, 3), 1.1),
    ],
)
def test_invalid_rgb_frames(frames: torch.Tensor) -> None:
    with pytest.raises(ValueError):
        compute_exposure_recovery_masks(frames)


@pytest.mark.parametrize("height,width", [(32, 48), (3, 5), (17, 33)])
def test_latent_mask_shape_and_area_average(height: int, width: int) -> None:
    result = downsample_mask_to_latent(torch.full((2, height, width), 0.4))
    assert result.shape == (2, 1, max(1, height // 16), max(1, width // 16))
    torch.testing.assert_close(result, torch.full_like(result, 0.4))


def test_latent_mask_averages_clipping_coverage() -> None:
    mask = torch.zeros(1, 16, 16)
    mask[:, :8] = 1
    torch.testing.assert_close(downsample_mask_to_latent(mask), torch.tensor([[[[0.5]]]]))


@pytest.mark.parametrize("is_bw", [False, True])
def test_lab_preserves_unclipped_l_and_restored_chroma(is_bw: bool) -> None:
    source = np.full((1, 2, 3, 3), 0.5, dtype=np.float64)
    restored = np.broadcast_to(np.array([0.60, 0.50, 0.45]), source.shape).copy()
    mask = np.zeros(source.shape[:3], dtype=np.float64)
    mask[:, 0, 0] = 1
    result = harmonize_lab_luminance(source, restored, mask, 1.0, is_bw)
    result_lab = rgb2lab(result)
    np.testing.assert_allclose(result_lab[0, 1, :, 0], rgb2lab(source)[0, 1, :, 0], atol=1e-10)
    np.testing.assert_allclose(result_lab[..., 1:], rgb2lab(restored)[..., 1:], atol=1e-10)
    np.testing.assert_array_equal(result[0, 0, 0], restored[0, 0, 0])
    assert result.dtype == restored.dtype


def test_lab_soft_mask_and_strength_interpolate_l() -> None:
    source = np.full((1, 1, 1, 3), 0.3)
    restored = np.full_like(source, 0.7)
    result = harmonize_lab_luminance(source, restored, np.full((1, 1, 1), 0.25), 0.5, True)
    expected_l = rgb2lab(restored)[..., 0] * 0.625 + rgb2lab(source)[..., 0] * 0.375
    np.testing.assert_allclose(rgb2lab(result)[..., 0], expected_l, atol=1e-10)


def test_lab_tensor_restored_type_device_and_zero_lock() -> None:
    source = torch.full((1, 2, 2, 3), 0.4)
    restored = torch.full_like(source, 0.7, dtype=torch.float64)
    mask = torch.zeros(1, 2, 2)
    result = harmonize_lab_luminance(source, restored, mask, 1.0, True)
    assert result.dtype == restored.dtype and result.device == restored.device
    np.testing.assert_allclose(
        rgb2lab(result.numpy())[..., 0],
        rgb2lab(source.to(dtype=torch.float64).numpy())[..., 0],
        atol=1e-10,
    )
    unchanged = harmonize_lab_luminance(source, restored, mask, 0.0, False)
    torch.testing.assert_close(unchanged, restored, rtol=0, atol=0)
    assert unchanged is not restored


def test_lab_rejects_mismatched_mask_and_hdr() -> None:
    rgb = np.full((1, 2, 2, 3), 0.5)
    with pytest.raises(ValueError, match="BHW"):
        harmonize_lab_luminance(rgb, rgb, np.zeros((1, 1, 1)), 1.0, False)
    with pytest.raises(ValueError, match="finite"):
        harmonize_lab_luminance(rgb, rgb * 3, np.zeros((1, 2, 2)), 1.0, False)


@pytest.mark.parametrize("strength", [-1.0, 1.1, float("nan")])
def test_lab_rejects_invalid_strength(strength: float) -> None:
    rgb = np.zeros((1, 1, 1, 3))
    with pytest.raises(ValueError):
        harmonize_lab_luminance(rgb, rgb, np.zeros((1, 1, 1)), strength, False)
