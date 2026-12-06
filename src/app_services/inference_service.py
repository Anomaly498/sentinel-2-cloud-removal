"""Thin application wrappers around existing preprocessing and inference."""

from __future__ import annotations

from pathlib import Path

from src.inference.dsen2_cr_adapter import ReconstructedSample, run_dsen2_cr_inference
from src.models.model_interface import ReconstructionModel
from src.preprocessing.pipeline import PreprocessedSample, PreprocessingConfig, preprocess_sample

from .validation import validate_preprocessing_inputs


def preprocess_for_inference(config: PreprocessingConfig) -> PreprocessedSample:
    """Validate inputs then invoke the existing DSen2-CR preprocessing pipeline.

    A cloud mask and cloud-free reference are optional because neither is
    consumed by the no-SAR model. If no reference grid is given, validation
    requires all ordered source bands to already share one exact geospatial
    grid. No mask or metadata is synthesized here.
    """
    validate_preprocessing_inputs(config)
    return preprocess_sample(config)


def run_preprocessed_inference(
    sample: PreprocessedSample,
    *,
    model: ReconstructionModel | None = None,
    checkpoint_path: str | Path | None = None,
    batch_size: int = 4,
    device: str | None = None,
) -> ReconstructedSample:
    """Run the existing batched adapter on a validated preprocessed sample."""
    options: dict[str, object] = {"model": model, "batch_size": batch_size, "device": device}
    if checkpoint_path is not None:
        options["checkpoint_path"] = checkpoint_path
    return run_dsen2_cr_inference(sample, **options)


def run_configured_inference(
    config: PreprocessingConfig,
    *,
    model: ReconstructionModel | None = None,
    checkpoint_path: str | Path | None = None,
    batch_size: int = 4,
    device: str | None = None,
) -> tuple[PreprocessedSample, ReconstructedSample]:
    """Execute existing geospatial preprocessing followed by model inference."""
    sample = preprocess_for_inference(config)
    result = run_preprocessed_inference(
        sample,
        model=model,
        checkpoint_path=checkpoint_path,
        batch_size=batch_size,
        device=device,
    )
    return sample, result
