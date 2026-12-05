"""Unit tests for the reconstruction model interface and dummy model."""

import unittest

import torch

from src.models.model_interface import DummyReconstructionModel, ReconstructionModel


class ReconstructionModelTests(unittest.TestCase):
    """Check the public contract expected by later inference code."""

    def setUp(self) -> None:
        """Create a small channel-configurable dummy model and image batch."""
        self.model = DummyReconstructionModel(in_channels=4)
        self.image = torch.ones((2, 4, 8, 8), dtype=torch.float32)

    def test_valid_input_returns_tensor(self) -> None:
        """A valid floating-point image batch should be accepted."""
        output = self.model(self.image)
        self.assertIsInstance(output, torch.Tensor)
        self.assertTrue(torch.equal(output, self.image))

    def test_invalid_input_is_rejected(self) -> None:
        """Wrong input ranks, channels, and integer images should fail early."""
        with self.assertRaises(ValueError):
            self.model(torch.ones((4, 8, 8)))
        with self.assertRaises(ValueError):
            self.model(torch.ones((2, 3, 8, 8)))
        with self.assertRaises(TypeError):
            self.model(torch.ones((2, 4, 8, 8), dtype=torch.int16))

    def test_output_shape_uses_configured_channel_count(self) -> None:
        """The dummy model should produce the requested output channel count."""
        model = DummyReconstructionModel(in_channels=4, out_channels=6)
        output = model(self.image)
        self.assertEqual(tuple(output.shape), (2, 6, 8, 8))
        self.assertTrue(torch.equal(output[:, :4], self.image))
        self.assertTrue(torch.count_nonzero(output[:, 4:]).item() == 0)

    def test_optional_mask_is_supported(self) -> None:
        """A 3-D mask is accepted and cloudy pixels use the dummy fill value."""
        mask = torch.zeros((2, 8, 8), dtype=torch.bool)
        mask[:, 2, 3] = True
        output = self.model(self.image, cloud_mask=mask)
        self.assertTrue(torch.equal(output[:, :, 0, 0], self.image[:, :, 0, 0]))
        self.assertTrue(torch.count_nonzero(output[:, :, 2, 3]).item() == 0)

    def test_invalid_mask_is_rejected(self) -> None:
        """Mismatched mask dimensions or channel counts should be rejected."""
        with self.assertRaises(ValueError):
            self.model(self.image, cloud_mask=torch.zeros((2, 7, 8)))
        with self.assertRaises(ValueError):
            self.model(self.image, cloud_mask=torch.zeros((2, 2, 8, 8)))


if __name__ == "__main__":
    unittest.main()
