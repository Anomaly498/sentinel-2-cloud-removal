"""Tests for manifest-driven multi-sample DSen2-CR evaluation."""

import csv
import json

import numpy as np
import pytest
import torch

from src.evaluation.multisample import evaluate_manifest
from src.preprocessing.dsen2_cr_input import DSEN2_CR_BAND_ORDER


class IdentityModel(torch.nn.Module):
    """Controlled model returning its normalized input unchanged."""

    def forward(self, image):
        return image


def _write_manifest(root, samples):
    """Write manifest rows with exact identity and canonical band order."""
    path = root / "manifest.csv"
    fields = [
        "sample_id", "cloudy_id", "target_id", "cloudy_path", "target_path",
        "band_order", "source", "mask_path", "mask_sample_id", "mask_provenance",
    ]
    rows = []
    for sample_id, cloudy, target, mask in samples:
        cloudy_path = root / f"{sample_id}_cloudy.npy"
        target_path = root / f"{sample_id}_target.npy"
        np.save(cloudy_path, cloudy)
        np.save(target_path, target)
        mask_path = root / f"{sample_id}_mask.npy" if mask is not None else None
        if mask is not None:
            np.save(mask_path, mask)
        rows.append({
                "sample_id": sample_id,
                "cloudy_id": sample_id,
                "target_id": sample_id,
                "cloudy_path": cloudy_path.name,
                "target_path": target_path.name,
                "band_order": ",".join(DSEN2_CR_BAND_ORDER),
                "source": "synthetic test pair",
                "mask_path": "" if mask_path is None else mask_path.name,
                "mask_sample_id": "" if mask is None else sample_id,
                "mask_provenance": "" if mask is None else "synthetic binary mask",
            })
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_multi_sample_metrics_record_successes_failures_and_visuals(tmp_path):
    """Pairs are independent, failures stay in CSV, and summaries aggregate successes."""
    cloudy_a = np.full((8, 9, 13), 1000, dtype=np.int16)
    target_a = np.full((8, 9, 13), 1200, dtype=np.int16)
    cloudy_b = np.full((8, 9, 13), 2000, dtype=np.int16)
    target_b = np.full((8, 9, 13), 2100, dtype=np.int16)
    missing = np.full((8, 9, 13), 3000, dtype=np.int16)
    manifest = _write_manifest(
        tmp_path,
        [
            ("spring_scene1_p100", cloudy_a, target_a, None),
            ("summer_scene4_p050", cloudy_b, target_b, None),
            ("fall_scene7_p001", missing, missing, None),
        ],
    )
    # Make the third row fail explicitly, without dropping it.
    text = manifest.read_text(encoding="utf-8")
    text = text.replace("fall_scene7_p001_cloudy.npy", "missing_cloudy.npy")
    manifest.write_text(text, encoding="utf-8")

    summary = evaluate_manifest(
        manifest,
        tmp_path / "report",
        model=IdentityModel(),
        visual_sample_count=1,
    )
    assert summary["sample_count"] == 3
    assert summary["successful_samples"] == 2
    assert summary["failed_samples"] == 1
    assert summary["cloud_mask_samples"] == 0
    assert summary["aggregate_metrics"]["mae"]["mean"] == pytest.approx(150.0)
    assert (tmp_path / "report" / "spring_scene1_p100_comparison.png").is_file()
    rows = list(csv.DictReader((tmp_path / "report" / "metrics.csv").open(encoding="utf-8")))
    assert [row["status"] for row in rows] == ["success", "success", "failed"]
    assert "FileNotFoundError" in rows[-1]["error"]
    json.loads((tmp_path / "report" / "summary.json").read_text(encoding="utf-8"))


def test_matching_binary_mask_enables_cloud_and_clear_metrics(tmp_path):
    """A declared, exact-ID mask yields separate masked metric rows."""
    cloudy = np.full((8, 8, 13), 1000, dtype=np.int16)
    target = np.full((8, 8, 13), 1500, dtype=np.int16)
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[:4] = 1
    manifest = _write_manifest(tmp_path, [("spring_scene1_p100", cloudy, target, mask)])
    summary = evaluate_manifest(
        manifest,
        tmp_path / "report",
        model=IdentityModel(),
        visual_sample_count=0,
    )
    assert summary["cloud_mask_samples"] == 1
    row = next(csv.DictReader((tmp_path / "report" / "metrics.csv").open(encoding="utf-8")))
    assert row["cloud_metrics_available"] == "True"
    assert float(row["cloud_mae"]) == pytest.approx(500)
    assert float(row["clear_mae"]) == pytest.approx(500)


def test_manifest_rejects_mismatched_pair_identifiers(tmp_path):
    """Pair identity mismatch is rejected before any evaluation begins."""
    cloudy = np.zeros((8, 8, 13), dtype=np.int16)
    manifest = _write_manifest(tmp_path, [("scene1_p100", cloudy, cloudy, None)])
    text = manifest.read_text(encoding="utf-8").replace("scene1_p100,scene1_p100,scene1_p100,", "scene1_p100,scene1_p100,scene2_p100,")
    manifest.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="same exact sample identifier"):
        evaluate_manifest(manifest, tmp_path / "report", model=IdentityModel())
