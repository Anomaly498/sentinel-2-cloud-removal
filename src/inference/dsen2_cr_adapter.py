"""Batched inference adapter for geospatially preprocessed DSen2-CR samples."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from pathlib import Path

import numpy as np
import torch

from src.models.dsen2_cr import DSen2CR, load_dsen2_cr_hdf5_weights
from src.models.model_interface import ReconstructionModel
from src.preprocessing.dsen2_cr_input import DSEN2_CR_BAND_ORDER
from src.preprocessing.pipeline import PreprocessedSample, PreprocessingMetadata


DEFAULT_DSEN2_CR_CHECKPOINT = (
    Path(__file__).resolve().parents[2] / "checkpoints" / "model_noSARcarl.hdf5"
)


@dataclass(frozen=True)
class PatchPosition:
    """Locate one padded patch in the original target raster grid.

    ``row_off`` and ``col_off`` are the top-left pixel coordinates in the
    target grid. ``valid_height`` and ``valid_width`` identify the part of
    this patch that overlaps the original raster; bottom/right padded pixels
    are excluded from those valid dimensions.
    """

    index: int
    row_off: int
    col_off: int
    valid_height: int
    valid_width: int


@dataclass(frozen=True)
class ReconstructedSample:
    """Keep model patches together with their masks and spatial context.

    ``reconstructed_patches`` is a float32 NumPy array with shape
    ``[N, 13, patch_height, patch_width]`` in the model's normalized output
    scale. ``mask_patches`` is an optional uint8 ``[N, 1, H, W]`` mask array.
    ``metadata`` is the original pipeline metadata object, and
    ``patch_positions`` maps output index to row/column in its target grid.
    This object does not write or stitch patches into a georeferenced raster.
    """

    reconstructed_patches: np.ndarray
    mask_patches: np.ndarray | None
    metadata: PreprocessingMetadata
    patch_positions: tuple[PatchPosition, ...]
    band_names: tuple[str, ...]


def _positive_batch_size(value: object) -> int:
    """Require a positive integer batch size, excluding booleans."""
    if not isinstance(value, Integral) or isinstance(value, (bool, np.bool_)):
        raise TypeError("batch_size must be a positive integer")
    if value <= 0:
        raise ValueError("batch_size must be greater than zero")
    return int(value)


def _padded_length(length: int, patch_length: int, stride: int) -> int:
    """Mirror the patch extractor's bottom/right padding calculation."""
    if length < patch_length:
        return patch_length
    remainder = (length - patch_length) % stride
    return length + ((stride - remainder) % stride)


def _derive_patch_positions(metadata: PreprocessingMetadata) -> tuple[PatchPosition, ...]:
    """Rebuild row-major patch coordinates from pipeline grid metadata."""
    grid = metadata.target_grid
    patch_height = metadata.patch_height
    patch_width = metadata.patch_width
    stride_height, stride_width = metadata.stride
    padded_height = _padded_length(grid.height, patch_height, stride_height)
    padded_width = _padded_length(grid.width, patch_width, stride_width)
    positions = tuple(
        PatchPosition(
            index=index,
            row_off=row,
            col_off=column,
            valid_height=max(0, min(patch_height, grid.height - row)),
            valid_width=max(0, min(patch_width, grid.width - column)),
        )
        for index, (row, column) in enumerate(
            (row, column)
            for row in range(0, padded_height - patch_height + 1, stride_height)
            for column in range(0, padded_width - patch_width + 1, stride_width)
        )
    )
    if len(positions) != metadata.patch_count:
        raise ValueError(
            "patch positions derived from target grid do not match metadata.patch_count: "
            f"derived {len(positions)}, recorded {metadata.patch_count}"
        )
    return positions


def _validate_preprocessed_sample(sample: PreprocessedSample) -> tuple[int, int, int, int]:
    """Validate the pipeline output against the DSen2-CR tensor contract."""
    if not isinstance(sample, PreprocessedSample):
        raise TypeError("sample must be a PreprocessedSample returned by preprocess_sample")
    metadata = sample.metadata
    if metadata.normalization_profile != "dsen2_cr":
        raise ValueError("sample must use normalization_profile='dsen2_cr'")
    if metadata.band_names != DSEN2_CR_BAND_ORDER:
        raise ValueError(
            "sample band_names must match the DSen2-CR order "
            f"{DSEN2_CR_BAND_ORDER}; got {metadata.band_names}"
        )

    images = sample.image_patches
    if not isinstance(images, np.ndarray):
        raise TypeError("sample.image_patches must be a NumPy array")
    if images.ndim != 4:
        raise ValueError("image_patches must have [N, C, H, W] dimensions")
    count, channels, height, width = images.shape
    if any(dimension <= 0 for dimension in images.shape):
        raise ValueError("image_patches must have non-empty patch, channel, and spatial dimensions")
    if channels != 13:
        raise ValueError(f"DSen2-CR requires exactly 13 input channels; got {channels}")
    if images.dtype != np.float32:
        raise TypeError(f"image_patches must have dtype float32; got {images.dtype}")
    if not np.isfinite(images).all():
        raise ValueError("image_patches contain NaN or infinite values")
    if np.any(images < 0.0) or np.any(images > 5.0):
        raise ValueError("DSen2-CR input patches must be within the configured [0, 5] range")
    if (height, width) != (metadata.patch_height, metadata.patch_width):
        raise ValueError(
            "image patch dimensions do not match preprocessing metadata: "
            f"array has {(height, width)}, metadata records "
            f"{(metadata.patch_height, metadata.patch_width)}"
        )
    if count != metadata.patch_count:
        raise ValueError(
            f"image patch count {count} does not match metadata.patch_count {metadata.patch_count}"
        )

    masks = sample.mask_patches
    if masks is not None:
        if not isinstance(masks, np.ndarray):
            raise TypeError("sample.mask_patches must be a NumPy array or None")
        expected_mask_shape = (count, 1, height, width)
        if masks.shape != expected_mask_shape:
            raise ValueError(f"mask_patches must have shape {expected_mask_shape}; got {masks.shape}")
        if masks.dtype != np.uint8:
            raise TypeError(f"mask_patches must have dtype uint8; got {masks.dtype}")
        if not np.isin(masks, (0, 1)).all():
            raise ValueError("mask_patches must contain only canonical 0/1 values")

    if len(metadata.band_paths) != 13:
        raise ValueError("metadata.band_paths must contain exactly 13 ordered paths")
    if metadata.target_grid.width <= 0 or metadata.target_grid.height <= 0:
        raise ValueError("target grid metadata must have positive width and height")
    return count, channels, height, width


def load_dsen2_cr_model(
    checkpoint_path: str | Path = DEFAULT_DSEN2_CR_CHECKPOINT,
    *,
    device: str | torch.device = "cpu",
) -> DSen2CR:
    """Load the pretrained DSen2-CR architecture and its HDF5 checkpoint.

    Args:
        checkpoint_path: Local Keras HDF5 checkpoint. Defaults to the
            project's ``model_noSARcarl.hdf5`` file.
        device: PyTorch device for model parameters and inference.

    Returns:
        An evaluation-mode :class:`DSen2CR` model with the checkpoint loaded.

    Raises:
        FileNotFoundError, ImportError, OSError, ValueError: Propagated from
            checkpoint loading when the path/dependency/file/weights are bad.
    """
    target_device = torch.device(device)
    model = DSen2CR().to(target_device)
    load_dsen2_cr_hdf5_weights(model, checkpoint_path)
    model.eval()
    return model


def run_dsen2_cr_inference(
    sample: PreprocessedSample,
    *,
    model: ReconstructionModel | None = None,
    checkpoint_path: str | Path = DEFAULT_DSEN2_CR_CHECKPOINT,
    batch_size: int = 4,
    device: str | torch.device | None = None,
) -> ReconstructedSample:
    """Run batched no-SAR inference on a geospatially preprocessed sample.

    The function checks the DSen2-CR preprocessing profile, band labels,
    `[N,13,H,W]` float32 image patches, mask shape/labels, normalization
    range, and patch metadata before running the model. When ``model`` is
    omitted, the local checkpoint is loaded. An injected model is useful for
    tests and must implement the project's 13-in/13-out
    :class:`ReconstructionModel` contract. Cloud masks are preserved in the
    result but are not passed to the no-SAR architecture.

    Inference uses ``batch_size`` chunks, including the final shorter chunk.
    Outputs are returned in normalized model units as float32; no clipping,
    inverse scaling, patch blending, raster writing, or geospatial stitching
    is performed here.

    Args:
        sample: Output of :func:`src.preprocessing.pipeline.preprocess_sample`
            using its ``dsen2_cr`` normalization profile.
        model: Optional loaded model or test double. If omitted, load
            ``checkpoint_path``.
        checkpoint_path: Local checkpoint used only when ``model`` is omitted.
        batch_size: Maximum number of patches passed through the model at once.
        device: Optional inference device. Defaults to the model parameter
            device, or CPU for a parameterless injected model.

    Returns:
        :class:`ReconstructedSample` with predictions `[N,13,H,W]`, unchanged
        uint8 masks `[N,1,H,W]`, original preprocessing metadata, canonical
        band names, and row-major patch positions in target-grid pixels.

    Raises:
        TypeError, ValueError: If patch arrays, metadata, model, or batch size
            do not satisfy the documented contract.
    """
    count, _, height, width = _validate_preprocessed_sample(sample)
    batch_size = _positive_batch_size(batch_size)

    if model is None:
        target_device = torch.device("cpu" if device is None else device)
        model = load_dsen2_cr_model(checkpoint_path, device=target_device)
    if not isinstance(model, ReconstructionModel):
        raise TypeError("model must be a ReconstructionModel-compatible torch module")
    if model.in_channels != 13 or model.out_channels != 13:
        raise ValueError("inference model must be configured for 13 input and 13 output channels")

    try:
        parameter = next(model.parameters())
        model_device = parameter.device
    except StopIteration:
        model_device = torch.device("cpu")
    target_device = model_device if device is None else torch.device(device)
    if model_device != target_device:
        model = model.to(target_device)

    predictions = np.empty((count, 13, height, width), dtype=np.float32)
    input_patches = sample.image_patches
    original_training_state = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for start in range(0, count, batch_size):
                stop = min(start + batch_size, count)
                patch_batch = np.ascontiguousarray(input_patches[start:stop], dtype=np.float32)
                tensor_batch = torch.from_numpy(patch_batch).to(target_device)
                output_batch = model(tensor_batch)
                if not isinstance(output_batch, torch.Tensor):
                    raise TypeError("model inference must return a PyTorch tensor")
                expected = (stop - start, 13, height, width)
                if tuple(output_batch.shape) != expected:
                    raise ValueError(f"model output must have shape {expected}; got {tuple(output_batch.shape)}")
                if not output_batch.is_floating_point():
                    raise TypeError("model output must have a floating-point dtype")
                if output_batch.device != target_device:
                    raise ValueError("model output must remain on the inference device")
                if not torch.isfinite(output_batch).all():
                    raise ValueError("model output contains NaN or infinite values")
                predictions[start:stop] = output_batch.detach().to(dtype=torch.float32).cpu().numpy()
    finally:
        model.train(original_training_state)

    return ReconstructedSample(
        reconstructed_patches=predictions,
        mask_patches=sample.mask_patches,
        metadata=sample.metadata,
        patch_positions=_derive_patch_positions(sample.metadata),
        band_names=DSEN2_CR_BAND_ORDER,
    )


__all__ = [
    "DEFAULT_DSEN2_CR_CHECKPOINT",
    "PatchPosition",
    "ReconstructedSample",
    "load_dsen2_cr_model",
    "run_dsen2_cr_inference",
]
