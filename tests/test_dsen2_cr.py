"""Tests for the DSen2-CR no-SAR model and its HDF5 weight converter."""

import hashlib
import importlib.util
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.models.dsen2_cr import DSen2CR, load_dsen2_cr_hdf5_weights

if importlib.util.find_spec("h5py"):
    import h5py
else:  # Let non-converter architecture tests run without the optional package.
    h5py = None


def _keras_shape(convolution: torch.nn.Conv2d) -> tuple[int, int, int, int]:
    """Return the expected Keras HWIO shape for one PyTorch convolution."""
    return (
        convolution.kernel_size[0],
        convolution.kernel_size[1],
        convolution.in_channels,
        convolution.out_channels,
    )


def _write_synthetic_checkpoint(path: Path, model: DSen2CR) -> None:
    """Write zero kernels and layer-number biases in Keras HDF5 layout."""
    convolutions = [model.initial_conv]
    for block in model.residual_blocks:
        convolutions.extend((block.conv1, block.conv2))
    convolutions.append(model.final_conv)
    with h5py.File(path, "w") as checkpoint:
        root = checkpoint.create_group("model_weights")
        for number, convolution in enumerate(convolutions, start=1):
            layer = root.create_group(f"conv2d_{number}").create_group(f"conv2d_{number}")
            kernel_shape = _keras_shape(convolution)
            kernel = np.zeros(kernel_shape, dtype=np.float32)
            if number == 1:
                kernel.reshape(-1)[:] = np.arange(kernel.size, dtype=np.float32)
            layer.create_dataset("kernel:0", data=kernel, compression="gzip")
            layer.create_dataset("bias:0", data=np.full((convolution.out_channels,), number,
                                                         dtype=np.float32))


def _sha256(path: Path) -> str:
    """Return a file's digest for a read-only checkpoint assertion."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class DSen2CRArchitectureTests(unittest.TestCase):
    """Check fixed architecture details and the shared model contract."""

    @classmethod
    def setUpClass(cls) -> None:
        """Build one model instance for the CPU-only architecture checks."""
        torch.set_num_threads(1)
        cls.model = DSen2CR()

    def test_output_shape_and_spatial_dimensions(self) -> None:
        """A single small optical patch keeps all dimensions unchanged."""
        output = self.model(torch.randn(1, 13, 32, 32))
        self.assertEqual(tuple(output.shape), (1, 13, 32, 32))

    def test_batch_size_greater_than_one(self) -> None:
        """The model supports multiple images in one batch."""
        output = self.model(torch.randn(2, 13, 32, 32))
        self.assertEqual(tuple(output.shape), (2, 13, 32, 32))

    def test_wrong_channel_count_and_invalid_dimensions(self) -> None:
        """The inherited interface rejects wrong channel counts and ranks."""
        with self.assertRaisesRegex(ValueError, "channels"):
            self.model(torch.randn(1, 12, 32, 32))
        with self.assertRaisesRegex(ValueError, "shape"):
            self.model(torch.randn(13, 32, 32))

    def test_output_preserves_device_and_dtype(self) -> None:
        """Output remains floating point and on the input's device."""
        image = torch.randn(1, 13, 32, 32, dtype=torch.float32)
        output = self.model(image)
        self.assertEqual(output.device, image.device)
        self.assertEqual(output.dtype, image.dtype)

    def test_optional_mask_is_validated_but_not_used(self) -> None:
        """The interface accepts a valid mask without feeding it to the network."""
        image = torch.randn(1, 13, 32, 32)
        mask = torch.ones(1, 1, 32, 32)
        self.assertTrue(torch.equal(self.model(image), self.model(image, mask)))

    def test_residual_block_count(self) -> None:
        """The architecture contains the configured 16 residual blocks."""
        self.assertEqual(len(self.model.residual_blocks), 16)

    def test_parameter_count(self) -> None:
        """The parameter total matches the published 18,942,733 count."""
        self.assertEqual(sum(parameter.numel() for parameter in self.model.parameters()), 18_942_733)


@unittest.skipUnless(importlib.util.find_spec("h5py"), "h5py is required for HDF5 converter tests")
class DSen2CRCheckpointConverterTests(unittest.TestCase):
    """Exercise strict HDF5-to-PyTorch mapping using small synthetic files."""

    def setUp(self) -> None:
        """Create a temporary valid checkpoint and its corresponding model."""
        self.temp_dir = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp_dir.name)
        self.checkpoint = self.folder / "synthetic.hdf5"
        self.model = DSen2CR()
        _write_synthetic_checkpoint(self.checkpoint, self.model)

    def tearDown(self) -> None:
        """Remove all temporary HDF5 test files."""
        self.temp_dir.cleanup()

    def test_synthetic_hdf5_mapping_and_source_is_unchanged(self) -> None:
        """All 34 layers load in sequence, with the source file untouched."""
        before = _sha256(self.checkpoint)
        load_dsen2_cr_hdf5_weights(self.model, self.checkpoint)
        after = _sha256(self.checkpoint)
        self.assertEqual(before, after)
        self.assertTrue(torch.equal(self.model.initial_conv.weight,
                                    torch.from_numpy(np.arange(3 * 3 * 13 * 256,
                                                               dtype=np.float32).reshape(3, 3, 13, 256)
                                                     .transpose(3, 2, 0, 1).copy())))
        self.assertTrue(torch.all(self.model.initial_conv.bias == 1))
        self.assertTrue(torch.all(self.model.residual_blocks[0].conv1.bias == 2))
        self.assertTrue(torch.all(self.model.residual_blocks[-1].conv2.bias == 33))
        self.assertTrue(torch.all(self.model.final_conv.bias == 34))

    def test_optional_published_checkpoints_when_paths_are_supplied(self) -> None:
        """Load either real variant when a test runner supplies its path.

        Set ``DSEN2CR_NOSAR_PLAIN_CHECKPOINT`` and/or
        ``DSEN2CR_NOSAR_CARL_CHECKPOINT`` to local files. The test never
        downloads checkpoints.
        """
        checkpoint_paths = {
            "plain": os.environ.get("DSEN2CR_NOSAR_PLAIN_CHECKPOINT"),
            "carl": os.environ.get("DSEN2CR_NOSAR_CARL_CHECKPOINT"),
        }
        supplied = {name: path for name, path in checkpoint_paths.items() if path}
        if not supplied:
            self.skipTest("no local published checkpoint paths were supplied")
        for name, checkpoint_path in supplied.items():
            with self.subTest(variant=name):
                load_dsen2_cr_hdf5_weights(DSen2CR(), checkpoint_path)

    def test_missing_layer_is_rejected_before_mutation(self) -> None:
        """Removing one layer produces a clear error and leaves weights intact."""
        with h5py.File(self.checkpoint, "a") as checkpoint:
            del checkpoint["model_weights/conv2d_10"]
        initial_bias = self.model.initial_conv.bias.detach().clone()
        with self.assertRaisesRegex(ValueError, "missing layers"):
            load_dsen2_cr_hdf5_weights(self.model, self.checkpoint)
        self.assertTrue(torch.equal(initial_bias, self.model.initial_conv.bias))

    def test_incorrect_kernel_shape_is_rejected(self) -> None:
        """A malformed HWIO kernel cannot be mapped to the PyTorch layer."""
        with h5py.File(self.checkpoint, "a") as checkpoint:
            del checkpoint["model_weights/conv2d_1/conv2d_1/kernel:0"]
            checkpoint["model_weights/conv2d_1/conv2d_1"].create_dataset(
                "kernel:0", data=np.zeros((3, 3, 12, 256), dtype=np.float32)
            )
        with self.assertRaisesRegex(ValueError, "kernel shape"):
            load_dsen2_cr_hdf5_weights(self.model, self.checkpoint)

    def test_incorrect_bias_shape_is_rejected(self) -> None:
        """A bias vector with the wrong output width is rejected."""
        with h5py.File(self.checkpoint, "a") as checkpoint:
            del checkpoint["model_weights/conv2d_1/conv2d_1/bias:0"]
            checkpoint["model_weights/conv2d_1/conv2d_1"].create_dataset(
                "bias:0", data=np.zeros((255,), dtype=np.float32)
            )
        with self.assertRaisesRegex(ValueError, "bias shape"):
            load_dsen2_cr_hdf5_weights(self.model, self.checkpoint)

    def test_unexpected_tensor_is_rejected(self) -> None:
        """Unmapped checkpoint tensors are not silently ignored."""
        with h5py.File(self.checkpoint, "a") as checkpoint:
            checkpoint.create_dataset("optimizer/iteration", data=np.array(0))
        with self.assertRaisesRegex(ValueError, "unexpected datasets"):
            load_dsen2_cr_hdf5_weights(self.model, self.checkpoint)


if __name__ == "__main__":
    unittest.main()
