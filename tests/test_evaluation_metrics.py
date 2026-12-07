"""Unit and synthetic integration tests for reconstruction evaluation metrics."""

from __future__ import annotations

import math
import unittest

import numpy as np

from src.evaluation.metrics import compute_reconstruction_metrics, infer_reflectance_scale


BANDS_13 = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12")


class TestReconstructionMetrics(unittest.TestCase):
    """Verify MAE, RMSE, PSNR, masking, scaling, and per-band outputs."""

    def test_identical_images_return_zero_error_and_inf_psnr(self) -> None:
        rng = np.random.default_rng(42)
        ref = rng.uniform(0.05, 0.8, size=(13, 32, 32)).astype(np.float32)
        valid = np.ones((32, 32), dtype=bool)
        result = compute_reconstruction_metrics(
            ref.copy(),
            ref,
            valid,
            BANDS_13,
            scope="whole_image",
            unit_mode="auto_0_1",
        )
        self.assertAlmostEqual(result.mae, 0.0, places=7)
        self.assertAlmostEqual(result.rmse, 0.0, places=7)
        self.assertTrue(math.isinf(result.psnr))
        self.assertEqual(result.pixel_count, 32 * 32)
        self.assertEqual(len(result.per_band), 13)
        self.assertEqual(result.per_band[0].band, "B01")

    def test_whole_image_vs_cloud_region_masking(self) -> None:
        ref = np.full((13, 16, 16), 0.2, dtype=np.float32)
        pred = ref.copy()
        cloud_mask = np.zeros((16, 16), dtype=bool)
        cloud_mask[4:8, 4:8] = True  # 16 cloud pixels
        pred[:, cloud_mask] = 0.4  # +0.2 error only inside cloud region

        valid = np.ones((16, 16), dtype=bool)
        valid[0, 0] = False  # 1 invalid pixel outside cloud

        cloud_res = compute_reconstruction_metrics(
            pred, ref, valid, BANDS_13, scope="cloud_region", cloud_mask=cloud_mask
        )
        self.assertEqual(cloud_res.pixel_count, 16)
        self.assertAlmostEqual(cloud_res.mae, 0.2, places=6)
        self.assertAlmostEqual(cloud_res.rmse, 0.2, places=6)
        self.assertAlmostEqual(cloud_res.psnr, 10.0 * math.log10(1.0 / (0.2 ** 2)), places=5)

        whole_res = compute_reconstruction_metrics(
            pred, ref, valid, BANDS_13, scope="whole_image"
        )
        expected_valid = 255
        expected_mae = (16 * 0.2) / expected_valid
        expected_rmse = math.sqrt((16 * (0.2 ** 2)) / expected_valid)
        self.assertEqual(whole_res.pixel_count, expected_valid)
        self.assertAlmostEqual(whole_res.mae, expected_mae, places=6)
        self.assertAlmostEqual(whole_res.rmse, expected_rmse, places=6)

    def test_cross_scale_alignment_0_1_and_0_10000(self) -> None:
        ref_0_1 = np.full((13, 8, 8), 0.25, dtype=np.float32)
        pred_10000 = np.full((13, 8, 8), 3500.0, dtype=np.float32)  # 0.35 in [0, 1]
        valid = np.ones((8, 8), dtype=bool)

        self.assertEqual(infer_reflectance_scale(ref_0_1, valid), 10_000.0)
        self.assertEqual(infer_reflectance_scale(pred_10000, valid), 1.0)

        res = compute_reconstruction_metrics(
            pred_10000, ref_0_1, valid, BANDS_13, scope="whole_image", unit_mode="auto_0_1"
        )
        self.assertAlmostEqual(res.mae, 0.1, places=6)
        self.assertAlmostEqual(res.rmse, 0.1, places=6)

    def test_per_band_differences_are_isolated(self) -> None:
        ref = np.full((13, 8, 8), 0.3, dtype=np.float32)
        pred = ref.copy()
        pred[3] = 0.5  # B04 has +0.2 error; all others 0
        valid = np.ones((8, 8), dtype=bool)

        res = compute_reconstruction_metrics(pred, ref, valid, BANDS_13, scope="whole_image")
        self.assertAlmostEqual(res.per_band[3].mae, 0.2, places=6)
        self.assertAlmostEqual(res.per_band[0].mae, 0.0, places=6)

    def test_error_on_empty_overlap_or_missing_cloud_mask(self) -> None:
        arr = np.ones((13, 8, 8), dtype=np.float32) * 0.2
        empty_valid = np.zeros((8, 8), dtype=bool)
        with self.assertRaises(ValueError):
            compute_reconstruction_metrics(arr, arr, empty_valid, BANDS_13, scope="whole_image")

        valid = np.ones((8, 8), dtype=bool)
        with self.assertRaises(ValueError):
            compute_reconstruction_metrics(arr, arr, valid, BANDS_13, scope="cloud_region", cloud_mask=None)


if __name__ == "__main__":
    unittest.main()
