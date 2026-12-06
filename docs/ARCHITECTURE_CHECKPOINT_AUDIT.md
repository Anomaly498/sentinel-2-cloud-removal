# DSen2-CR Architecture and Checkpoint Equivalence Audit

Audit date: 2026-12-06
Scope: the local no-SAR CARL and Plain HDF5 checkpoints and the project's
PyTorch model/converter. This is a read-only audit; it does not change source
code, checkpoint files, preprocessing, or predictions.

## Executive result

The PyTorch implementation reproduces the **13-channel convolutional core**
specified by the original DSen2-CR network: initial 3×3 convolution and ReLU,
16 scaled residual blocks, final 3×3 convolution, and an optical long skip.
Both local checkpoints have all 34 expected convolution kernels and biases;
each of the 68 float32 tensors was read, transposed where required, loaded,
and compared exactly with the resulting PyTorch parameter. No mapping mismatch
was found.

This is strong structural and checkpoint-conversion evidence. Existing
artifacts under `outputs/p100_keras_torch_equivalence_2026-12-05/` record a
TensorFlow 2.21.0 / Keras 3.15.1 CPU run, 34 convolutions, 84 activation
comparison points, and a final 13-channel p100 comparison. That run assembled
the upstream core in Keras; it did not deserialize a saved full Keras graph,
because these HDF5 files contain no `model_config`. The evidence supports
numerical equivalence of the assembled Keras core and PyTorch core for that
p100 input, but does not verify the historical Keras 2.2.2 runtime or every
optional output-packaging configuration.

**Judgment:** the implementation and conversion are trustworthy enough to
continue reconstruction diagnostics as the intended no-SAR 13-channel core.
The recorded cross-framework core comparison is very close, making a
PyTorch implementation discrepancy an unlikely explanation for large image
errors. Equivalence to the historical full graph's optional output packaging
and legacy runtime remains unverified.

## Architecture correspondence

The original source is `Code/tools/dsen2cr_network.py` in the upstream
repository; the same architecture is present in local
`original_keras_architecture.txt`. The upstream main configuration sets
`num_layers=16` and `feature_size=256`. The first checkpoint kernel has 13
input channels and the last has 13 output channels, consistent with the
no-SAR optical path. The Keras network sets channels-first format. The
correspondence below describes the 13-channel reconstruction core.

| Original Keras operation / layer | PyTorch operation | Checkpoint mapping | Equivalence notes |
|---|---|---|---|
| Optical input `input_opt`, shape `[B,13,H,W]` | `DSen2CR.forward(image)` through `ReconstructionModel` validation | No weights | Same channel-first layout and 13-channel contract. The optional mask is validated by the shared interface but ignored by this no-SAR model. |
| No-SAR branch (`include_sar_input=False`): pass `input_opt` through; no SAR concatenation | `_reconstruct`: `image` is used directly | — | The first kernel shape `(3,3,13,256)` confirms a 13-channel convolution input; there is no SAR channel concatenation in this weight set. |
| Initial `Conv2D(256, (3,3), padding='same')` | `initial_conv`, `Conv2d(13,256,3,padding=1)` | `conv2d_1` | Same kernel size, stride 1, bias, channel count, and same-size spatial behavior. |
| Initial `Activation('relu')` | `initial_relu` | No weights | Same placement: immediately after initial convolution. |
| Residual block 1, first `Conv2D(256,3,padding='same')` | `residual_blocks[0].conv1` | `conv2d_2` | Same convolution dimensions. |
| Residual block 1, ReLU | `residual_blocks[0].relu` | No weights | Applied only between the block's two convolutions. |
| Residual block 1, second `Conv2D(256,3,padding='same')`; multiply residual by 0.1; add block input | `residual_blocks[0].conv2`; `inputs + 0.1 * residual` | `conv2d_3` | Same operation order and residual scale. |
| Residual block 2, first conv / ReLU / second conv / scale / add | `residual_blocks[1]` | `conv2d_4`, `conv2d_5` | Same pattern. |
| Residual block 3, first conv / ReLU / second conv / scale / add | `residual_blocks[2]` | `conv2d_6`, `conv2d_7` | Same pattern. |
| Residual block 4, first conv / ReLU / second conv / scale / add | `residual_blocks[3]` | `conv2d_8`, `conv2d_9` | Same pattern. |
| Residual block 5, first conv / ReLU / second conv / scale / add | `residual_blocks[4]` | `conv2d_10`, `conv2d_11` | Same pattern. |
| Residual block 6, first conv / ReLU / second conv / scale / add | `residual_blocks[5]` | `conv2d_12`, `conv2d_13` | Same pattern. |
| Residual block 7, first conv / ReLU / second conv / scale / add | `residual_blocks[6]` | `conv2d_14`, `conv2d_15` | Same pattern. |
| Residual block 8, first conv / ReLU / second conv / scale / add | `residual_blocks[7]` | `conv2d_16`, `conv2d_17` | Same pattern. |
| Residual block 9, first conv / ReLU / second conv / scale / add | `residual_blocks[8]` | `conv2d_18`, `conv2d_19` | Same pattern. |
| Residual block 10, first conv / ReLU / second conv / scale / add | `residual_blocks[9]` | `conv2d_20`, `conv2d_21` | Same pattern. |
| Residual block 11, first conv / ReLU / second conv / scale / add | `residual_blocks[10]` | `conv2d_22`, `conv2d_23` | Same pattern. |
| Residual block 12, first conv / ReLU / second conv / scale / add | `residual_blocks[11]` | `conv2d_24`, `conv2d_25` | Same pattern. |
| Residual block 13, first conv / ReLU / second conv / scale / add | `residual_blocks[12]` | `conv2d_26`, `conv2d_27` | Same pattern. |
| Residual block 14, first conv / ReLU / second conv / scale / add | `residual_blocks[13]` | `conv2d_28`, `conv2d_29` | Same pattern. |
| Residual block 15, first conv / ReLU / second conv / scale / add | `residual_blocks[14]` | `conv2d_30`, `conv2d_31` | Same pattern. |
| Residual block 16, first conv / ReLU / second conv / scale / add | `residual_blocks[15]` | `conv2d_32`, `conv2d_33` | Same pattern. |
| Final `Conv2D(13, (3,3), padding='same')` | `final_conv`, `Conv2d(256,13,3,padding=1)` | `conv2d_34` | Produces a 13-channel residual. |
| Long skip: add final residual to `input_opt` | `image + self.final_conv(features)` | No weights | Output remains `[B,13,H,W]`. |

No batch normalization, dropout, pooling, or upsampling appears in the local
architecture definition or in the 34-convolution checkpoint mapping. With
stride 1 and a 3×3 kernel, Keras `padding='same'` and PyTorch `padding=1`
preserve height and width. The odd kernel gives symmetric one-pixel padding
on all sides. This establishes matching intended geometry, not bitwise
framework arithmetic.

### Optional Keras output branch

The original function has an optional `use_cloud_mask` output-formatting
branch after the 13-channel reconstruction. In the source it concatenates
the reconstruction with the optical input and appends a zero channel. That
branch has no trainable convolution weights. The local HDF5 files do not
contain `model_config`, and their names/layer weights alone cannot establish
which `use_cloud_mask` flag was used when a full Keras model was assembled.
The project's PyTorch class implements the 13-channel reconstructed image
core, not that auxiliary Keras output packaging. This does not alter the
convolutional mapping, but exact full-graph output compatibility requires
confirming the checkpoint's original inference graph/configuration.

## Checkpoint inspection and conversion

The local files inspected were:

- `checkpoints/model_noSARcarl.hdf5` — 75,923,640 bytes; SHA-256
  `7bffac4d65681d2416c3b9fa5ac5b74b82a562f202060183c7ea7ec92fc875c6`.
- `checkpoints/model_noSARplain.hdf5` — 75,923,640 bytes; SHA-256
  `1f53eedf001c0fa1de6269fcfd52de9f36fcf2fc4155523e5679ee66b5a40c4c`.

For **each** checkpoint, read-only inspection found 87 Keras layer names,
including `conv2d_1` through `conv2d_34` in numeric order, and exactly 68
weight datasets: one kernel and one bias per convolution. All datasets are
float32. The first kernel shape is Keras HWIO `(3,3,13,256)` and the final is
`(3,3,256,13)`. The remaining 32 kernels are `(3,3,256,256)`. Bias lengths
match their layer output channels: 256 for layers 1–33 and 13 for layer 34.
No missing, duplicated, or unexpected weight datasets were observed. The
files have `backend`, `keras_version`, and `layer_names` root attributes, but
no `model_config` attribute.

`load_dsen2_cr_hdf5_weights()` maps by the numeric layer name, not by HDF5
iteration order:

| Keras layer(s) | PyTorch destination(s) |
|---|---|
| `conv2d_1` | `initial_conv` |
| `conv2d_2`, `conv2d_3` | `residual_blocks[0].conv1`, `.conv2` |
| `conv2d_4` … `conv2d_33` | Sequential pairs in `residual_blocks[1]` … `residual_blocks[15]` (`conv1`, then `conv2`) |
| `conv2d_34` | `final_conv` |

For every kernel, conversion transposes Keras `[H,W,in,out]` axes with
`(3,2,0,1)` to PyTorch `[out,in,H,W]`. Biases are copied in their existing
order. The converter traverses datasets, rejects unexpected names and
missing/duplicate layers or tensors, validates all kernel/bias shapes and
finite numeric values, then mutates parameters only after all 68 tensors pass
validation.

### Direct conversion verification performed in this audit

Each checkpoint was loaded into a fresh `DSen2CR` instance. Every converted
weight and bias was then compared against the source HDF5 dataset after the
documented transpose/copy:

| Checkpoint | Tensors checked | Source dtype | Exact tensor matches | Parameter count |
|---|---:|---|---|---:|
| CARL | 68 | float32 | 68/68 | 18,942,733 |
| Plain | 68 | float32 | 68/68 | 18,942,733 |

The source checkpoint bytes were only read. The model parameter values are
exactly equal to the corresponding converted float32 arrays; no lossy cast
was required. This proves the converter's tensor assignment for these files,
not the original Keras execution semantics.

All 34 convolution layers differ between CARL and Plain after loading. Their
different SHA-256 hashes establish only that the files' bytes differ; the
tensor comparison establishes that learned parameter values differ in every
convolution layer. On the supplied p102 evaluation, CARL's reported metrics
(MAE 408.1638, RMSE 554.5644, PSNR 25.1210 dB, bias −335.2308) are better than
Plain's (MAE 448.2624, RMSE 603.6351, PSNR 24.3845 dB, bias −387.8366) for that
one input/target pair. This does not establish broader superiority or explain
the difference by itself.

## Numerical equivalence and runtime limits

The current project `.venv` has `torch`, `numpy`, and `h5py` but not TensorFlow
or Keras, so no new framework runtime was installed. Existing comparison
artifacts document a separate run with TensorFlow 2.21.0 / Keras 3.15.1; the
checkpoint metadata reports Keras 2.2.2. The run summary and activation CSV
record 84 activation comparison points. Their maximum absolute activation
error is `4.57763671875e-05`, largest mean absolute activation error is
`1.341381286099986e-06`, and largest relative MAE is `2.555247730167913e-06`.
At the final 13-channel reconstruction, max absolute error is
`1.1444091796875e-05`, mean absolute error `4.450402866058749e-07`, and
relative MAE `6.708197832870937e-07` in normalized units. The summary states
that Keras Conv2D layers ran in NHWC on CPU and the saved baseline/checkpoint
were read-only. Since the HDF5 file has no `model_config`, this verifies a
separately assembled Keras implementation of the upstream core, not loading
the exact historical full model object. The artifacts do not report per-point
RMSE, so none is inferred here.

## Deviations, remaining issues, and diagnostic readiness

- **No convolutional architecture deviation was identified** between the
  local PyTorch core, local original architecture text, upstream Keras source,
  and the kernel dimensions in either checkpoint.
- **No checkpoint mapping error was identified.** All 68 tensors per file
  map exactly to the intended PyTorch parameters.
- **Full Keras graph configuration remains unverified.** In particular, the
  weights-only checkpoint does not record `include_sar_input` or
  `use_cloud_mask`; 13 input channels support the no-SAR conclusion, but the
  auxiliary cloud-mask output flag cannot be recovered from this HDF5 file.
- **Historical full-graph equivalence remains partly unverified.** The
  recorded Keras/PyTorch comparison is strong evidence for the 13-channel
  core, but it used Keras 3.15.1 rather than the checkpoint's Keras 2.2.2
  metadata and did not deserialize a graph from the weights-only file.
  Optional output packaging is not established by that core comparison.
- **Input correctness is outside this audit.** Previously documented
  uncertainty around the local cloudy arrays' record provenance and physical
  band labels remains. Correct network weights cannot correct a mislabeled,
  mispaired, or incorrectly normalized input.
- **The p102 Carl/Plain metric comparison is single-sample evidence** and
  should not be generalized.

The core implementation is sufficiently supported to proceed with
reconstruction diagnostics while keeping input-provenance caveats visible.
To close the remaining historical-graph gap, run the upstream graph with its
original compatible runtime/configuration and confirm the optional output
branch using the actual checkpoint's inference setup.

## Files inspected

- `src/models/dsen2_cr.py`
- `src/models/model_interface.py`
- `src/inference/dsen2_cr_adapter.py`
- `src/preprocessing/dsen2_cr_input.py`
- `run_inference.py`
- `original_keras_architecture.txt`
- `inspect_checkpoint.py`
- `verify_checkpoint_order.py`
- `compare_checkpoints.py`
- `tests/test_dsen2_cr.py`
- `tests/test_dsen2_cr_inference.py`
- both HDF5 files listed above

No production source files, checkpoint files, or prediction artifacts were
modified. No tests were run because this audit added documentation only.

## Upstream references

- [Original DSen2-CR network definition](https://github.com/ameraner/dsen2-cr/blob/main/Code/dsen2cr_network.py) — residual block, network core, optional SAR and mask branches.
- [Original DSen2-CR main configuration](https://github.com/ameraner/dsen2-cr/blob/main/Code/dsen2cr_main.py) — layer count, feature width, training/runtime settings.
- [Original DSen2-CR repository](https://github.com/ameraner/dsen2-cr) — states the code is Keras/TensorFlow and documents its legacy environment.
