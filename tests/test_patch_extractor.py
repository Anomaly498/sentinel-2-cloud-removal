"""Unit tests for configurable patch extraction from satellite images."""

import numpy as np
import pytest

from src.data.patch_extractor import extract_patches


def test_non_overlapping_patches_preserve_order_and_values():
    """Default stride creates non-overlapping patches in row-major order."""
    image = np.arange(2 * 4 * 6, dtype=np.uint16).reshape(2, 4, 6)

    patches = extract_patches(image, patch_height=2, patch_width=3)

    assert patches.shape == (4, 2, 2, 3)
    np.testing.assert_array_equal(patches[0], image[:, 0:2, 0:3])
    np.testing.assert_array_equal(patches[1], image[:, 0:2, 3:6])
    np.testing.assert_array_equal(patches[2], image[:, 2:4, 0:3])
    np.testing.assert_array_equal(patches[3], image[:, 2:4, 3:6])


def test_overlapping_patches_use_configured_stride():
    """A smaller stride creates the expected overlap between neighboring patches."""
    image = np.arange(1 * 4 * 4).reshape(1, 4, 4)

    patches = extract_patches(image, patch_height=3, patch_width=3, stride=2)

    assert patches.shape == (4, 1, 3, 3)
    np.testing.assert_array_equal(patches[0], image[:, 0:3, 0:3])
    expected_right = np.pad(image[:, 0:3, 2:4], ((0, 0), (0, 0), (0, 1)), mode="edge")
    expected_bottom = np.pad(image[:, 2:4, 0:3], ((0, 0), (0, 1), (0, 0)), mode="edge")
    np.testing.assert_array_equal(patches[1], expected_right)
    np.testing.assert_array_equal(patches[2], expected_bottom)
    assert np.array_equal(patches[0, :, :, 2], patches[1, :, :, 0])


def test_edge_regions_are_included_with_edge_replication():
    """Non-multiple image dimensions are padded instead of being discarded."""
    image = np.array([[[1, 2, 3], [4, 5, 6], [7, 8, 9]]])

    patches = extract_patches(image, patch_height=2, patch_width=2)

    assert patches.shape == (4, 1, 2, 2)
    # The final patch includes the bottom-right source pixel; new positions
    # outside the image repeat the nearest edge value.
    np.testing.assert_array_equal(patches[-1, 0], [[9, 9], [9, 9]])
    assert patches[-1, 0, 0, 0] == image[0, -1, -1]


def test_rectangular_patch_and_axis_specific_stride():
    """Height, width, and each stride axis can be configured independently."""
    image = np.arange(2 * 5 * 7).reshape(2, 5, 7)

    patches = extract_patches(image, patch_height=2, patch_width=3, stride=(2, 2))

    assert patches.shape == (9, 2, 2, 3)
    np.testing.assert_array_equal(patches[0], image[:, 0:2, 0:3])
    np.testing.assert_array_equal(patches[1], image[:, 0:2, 2:5])
    # The final patch covers the far right edge after the necessary padding.
    assert patches[-1, :, -1, -1].tolist() == image[:, -1, -1].tolist()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"patch_height": 0},
        {"patch_height": -2},
        {"patch_height": 2, "patch_width": 0},
        {"patch_height": 2, "stride": 0},
        {"patch_height": 2, "stride": 3},
        {"patch_height": 2, "patch_width": 3, "stride": (1, 4)},
        {"patch_height": 2.5},
    ],
)
def test_invalid_patch_sizes_and_strides_are_rejected(kwargs):
    """Patch sizes and strides must be positive and cannot leave gaps."""
    image = np.ones((1, 4, 4), dtype=np.float32)

    with pytest.raises((TypeError, ValueError)):
        extract_patches(image, **kwargs)


def test_invalid_image_shape_and_type_are_rejected():
    """Inputs must be real numeric arrays with three non-empty dimensions."""
    with pytest.raises(TypeError):
        extract_patches([[1, 2], [3, 4]], patch_height=1)
    with pytest.raises(ValueError):
        extract_patches(np.ones((3, 3)), patch_height=1)
    with pytest.raises(ValueError):
        extract_patches(np.ones((1, 0, 3)), patch_height=1)
    with pytest.raises(TypeError):
        extract_patches(np.ones((1, 3, 3), dtype=object), patch_height=1)
