"""Tests for pure helper functions used by the Streamlit dashboard."""

from pathlib import Path

import numpy as np
import pytest

from src.app_services.streamlit_helpers import (
    compute_per_band_evaluation,
    compute_wgs84_bounds,
    map_files_to_band_slots,
    normalize_binary_mask,
    render_mask_preview,
    render_rgb_preview,
)
from src.preprocessing.dsen2_cr_input import DSEN2_CR_BAND_ORDER


def test_map_files_to_band_slots_accepts_canonical_13_bands():
    names = [f"tile_{b}.tif" for b in reversed(DSEN2_CR_BAND_ORDER)]
    slot_map, missing, unmatched = map_files_to_band_slots(names)
    assert len(slot_map) == 13
    assert missing == []
    assert unmatched == []
    assert slot_map["B8A"] == "tile_B8A.tif"


def test_map_files_to_band_slots_rejects_incomplete_and_unlabeled():
    names = ["B01.tif", "B02.tif", "unknown.tif", "B01.tif"]
    slot_map, missing, unmatched = map_files_to_band_slots(names)
    assert len(slot_map) == 2
    assert len(missing) == 11
    assert unmatched == ["unknown.tif", "B01.tif"]


def test_render_rgb_preview_does_not_mutate_source_and_supports_modes():
    chw = np.arange(13 * 8 * 8, dtype=np.float32).reshape(13, 8, 8)
    snapshot = chw.copy()

    enh = render_rgb_preview(chw, ("B04", "B03", "B02"), mode="enhanced")
    sci = render_rgb_preview(
        chw,
        ("B08", "B04", "B03"),
        mode="scientific",
        scientific_min=0.0,
        scientific_max=1000.0,
        scale=1.0,
        offset=0.0,
    )
    assert enh.shape == (8, 8, 3) and enh.dtype == np.uint8
    assert sci.shape == (8, 8, 3) and sci.dtype == np.uint8
    assert np.array_equal(chw, snapshot)


def test_normalize_binary_mask_and_preview():
    raw = np.array([[0, 1], [1, 0]], dtype=np.uint8)
    norm = normalize_binary_mask(raw, 1)
    assert np.array_equal(norm, raw)
    prev = render_mask_preview(norm)
    assert prev.shape == (2, 2, 3) and prev.dtype == np.uint8

    with pytest.raises(ValueError):
        normalize_binary_mask(np.array([[0, 2]], dtype=np.uint8), 1)


def test_compute_per_band_evaluation_returns_13_ordered_rows():
    ref = np.ones((13, 8, 8), dtype=np.float32) * 1000.0
    rec = np.ones((13, 8, 8), dtype=np.float32) * 1100.0
    rows = compute_per_band_evaluation(ref, rec, data_range=10000.0)
    assert len(rows) == 13
    assert [r["Band"] for r in rows] == list(DSEN2_CR_BAND_ORDER)
    assert rows[0]["MAE"] == pytest.approx(100.0)
    assert rows[0]["Bias"] == pytest.approx(100.0)


def test_compute_wgs84_bounds_on_sample_geotiff_if_present():
    sample_b02 = Path("data/whus2_cr/api_test_inputs/cloudy_bands/B02.tif")
    if not sample_b02.is_file():
        pytest.skip("Prepared sample_001 GeoTIFF not present")
    west, south, east, north = compute_wgs84_bounds(sample_b02)
    assert 35.0 < west < east < 38.0
    assert 48.0 < south < north < 50.0
