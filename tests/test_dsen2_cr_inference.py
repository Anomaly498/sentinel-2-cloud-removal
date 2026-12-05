"""Integration tests for pipeline-patch DSen2-CR inference."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import rasterio
import torch
from rasterio.transform import from_origin

from src.inference.dsen2_cr_adapter import PatchPosition, run_dsen2_cr_inference
from src.models.model_interface import ReconstructionModel
from src.preprocessing.dsen2_cr_input import DSEN2_CR_BAND_ORDER
from src.preprocessing.pipeline import PreprocessingConfig, PreprocessedSample, preprocess_sample


class AddOneModel(ReconstructionModel):
    """Small controlled model that records the inference batch sizes."""

    def __init__(self):
        super().__init__(in_channels=13, out_channels=13)
        self.seen_batches = []

    def _reconstruct(self, image, cloud_mask):
        self.seen_batches.append(image.shape[0])
        return image + 1.0


class WrongOutputChannelsModel(AddOneModel):
    """Test double configured with an incompatible output channel count."""

    def __init__(self):
        ReconstructionModel.__init__(self, in_channels=13, out_channels=12)

    def _reconstruct(self, image, cloud_mask):
        return image[:, :12]


def _write_raster(path: Path, values: np.ndarray, transform):
    """Write a one-band synthetic GeoTIFF."""
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=values.shape[1],
        height=values.shape[0],
        count=1,
        dtype=values.dtype,
        crs="EPSG:32643",
        transform=transform,
    ) as dataset:
        dataset.write(values, 1)
    return path


@pytest.fixture
def preprocessed_sample(tmp_path):
    """Build a DSen2-CR-profile sample with padded, row-major patches."""
    transform = from_origin(500_000, 4_100_000, 10, 10)
    height, width = 5, 7
    reference = _write_raster(
        tmp_path / "reference.tif", np.zeros((height, width), dtype=np.float32), transform
    )
    band_paths = []
    for channel, band_name in enumerate(DSEN2_CR_BAND_ORDER):
        image = np.full((height, width), 200 * channel, dtype=np.float32)
        band_paths.append(_write_raster(tmp_path / f"{band_name}.tif", image, transform))
    mask_values = np.zeros((height, width), dtype=np.uint8)
    mask_values[1:3, 2:5] = 1
    mask_path = _write_raster(tmp_path / "mask.tif", mask_values, transform)
    config = PreprocessingConfig(
        band_paths=tuple(band_paths),
        reference_raster=reference,
        cloud_mask_path=mask_path,
        data_min=None,
        data_max=None,
        patch_height=4,
        patch_width=4,
        stride=3,
        cloudy_value=1,
        clear_value=0,
        cloud_mask_nodata_as=None,
        image_resampling="nearest",
        normalization_profile="dsen2_cr",
        band_names=DSEN2_CR_BAND_ORDER,
    )
    return preprocess_sample(config)


def test_batched_inference_keeps_mask_metadata_and_patch_positions(preprocessed_sample):
    """Batches include the short tail and retain all geospatial context."""
    model = AddOneModel()
    model.train()

    result = run_dsen2_cr_inference(preprocessed_sample, model=model, batch_size=3)

    assert result.reconstructed_patches.shape == (4, 13, 4, 4)
    assert result.reconstructed_patches.dtype == np.float32
    assert result.patch_positions == (
        # The source grid is 5x7 and the extractor pads only bottom/right.
        PatchPosition(0, 0, 0, 4, 4),
        PatchPosition(1, 0, 3, 4, 4),
        PatchPosition(2, 3, 0, 2, 4),
        PatchPosition(3, 3, 3, 2, 4),
    )
    assert model.seen_batches == [3, 1]
    assert model.training  # original mode restored after inference
    np.testing.assert_array_equal(result.mask_patches, preprocessed_sample.mask_patches)
    assert result.metadata is preprocessed_sample.metadata
    assert result.metadata.target_grid.crs == preprocessed_sample.metadata.target_grid.crs
    assert result.band_names == DSEN2_CR_BAND_ORDER
    np.testing.assert_allclose(
        result.reconstructed_patches,
        preprocessed_sample.image_patches + 1.0,
    )


@pytest.mark.parametrize(
    "bad_images, error, message",
    [
        (np.zeros((4, 12, 4, 4), dtype=np.float32), ValueError, "13 input channels"),
        (np.zeros((4, 13, 4, 4), dtype=np.float64), TypeError, "dtype float32"),
        (np.zeros((4, 13, 3, 4), dtype=np.float32), ValueError, "patch dimensions"),
    ],
)
def test_invalid_image_contract_is_rejected(preprocessed_sample, bad_images, error, message):
    """Channel count, dtype, and patch geometry are checked before model calls."""
    bad_sample = replace(preprocessed_sample, image_patches=bad_images)
    with pytest.raises(error, match=message):
        run_dsen2_cr_inference(bad_sample, model=AddOneModel())


def test_wrong_band_order_and_generic_profile_are_rejected(preprocessed_sample):
    """The adapter does not reorder or silently accept generic normalization."""
    reversed_metadata = replace(
        preprocessed_sample.metadata,
        band_names=tuple(reversed(DSEN2_CR_BAND_ORDER)),
    )
    with pytest.raises(ValueError, match="band_names"):
        run_dsen2_cr_inference(
            replace(preprocessed_sample, metadata=reversed_metadata),
            model=AddOneModel(),
        )
    generic_metadata = replace(preprocessed_sample.metadata, normalization_profile="generic_minmax")
    with pytest.raises(ValueError, match="normalization_profile"):
        run_dsen2_cr_inference(
            replace(preprocessed_sample, metadata=generic_metadata),
            model=AddOneModel(),
        )


def test_mismatched_mask_is_rejected(preprocessed_sample):
    """Mask patches must have the same index and spatial dimensions as images."""
    bad_sample = replace(
        preprocessed_sample,
        mask_patches=preprocessed_sample.mask_patches[:, :, :3, :],
    )
    with pytest.raises(ValueError, match="mask_patches"):
        run_dsen2_cr_inference(bad_sample, model=AddOneModel())


def test_wrong_model_channels_and_invalid_batch_sizes_are_rejected(preprocessed_sample):
    """The adapter checks the model contract and handles batch-size errors."""
    incompatible = WrongOutputChannelsModel()
    with pytest.raises(ValueError, match="13 input and 13 output"):
        run_dsen2_cr_inference(preprocessed_sample, model=incompatible)
    with pytest.raises(ValueError, match="batch_size"):
        run_dsen2_cr_inference(preprocessed_sample, model=AddOneModel(), batch_size=0)


def test_real_local_checkpoint_loads_and_runs_on_synthetic_pipeline_sample(
    preprocessed_sample,
):
    """Smoke-test real HDF5 conversion plus a tiny synthetic geospatial sample."""
    pytest.importorskip("h5py")
    checkpoint = Path(__file__).resolve().parents[1] / "checkpoints" / "model_noSARcarl.hdf5"
    if not checkpoint.is_file():
        pytest.skip("the published CARL checkpoint is not available locally")

    result = run_dsen2_cr_inference(
        preprocessed_sample,
        checkpoint_path=checkpoint,
        batch_size=2,
        device="cpu",
    )

    assert result.reconstructed_patches.shape == (4, 13, 4, 4)
    assert np.isfinite(result.reconstructed_patches).all()
    assert len(result.patch_positions) == result.metadata.patch_count == 4

