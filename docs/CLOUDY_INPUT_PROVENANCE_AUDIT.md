# Cloudy Input Provenance and Band-Order Audit

Audit date: 2026-12-06  
Scope: spring / scene 1 / p100, p101, p102. This audit reads existing files
and documents evidence. It does not alter the arrays, predictions, model, or
checkpoint.

## Conclusions

- **Target identities are verified:** each local target array matches its
  corresponding named cloud-free GeoTIFF member in the local partial spring
  archive exactly, after arranging TIFF channels as HWC and representing the
  `uint16` pixel values as `int16`.
- **Local binary decoding is verified:** the available `.bin` payloads decode
  to the associated `.npy` arrays exactly using little-endian int16 optical
  values and HWC dimensions `(256, 256, 13)`. The p100 `.npy` files live in
  `data/raw/sen12ms-cr/sample/`; its `hf_recovered/spring_scene1_p100/`
  directory contains the `.bin` files only.
- **The corresponding mirror records exist:** the Hugging Face viewer lists
  records for spring / scene 1 / p100, p101 and p102. Its binary cells are
  truncated in the public preview.
- **The local cloudy payloads are not tied to those records by saved
  provenance:** there is no stored row response, request log, source checksum,
  or source file name for these `.bin` files. Matching array shapes and
  directory names do not prove their origin or that each cloud/target pair
  came from the same record.
- **The expected DSen2-CR sequence is supported by upstream conventions, but
  its identity in these particular cloudy arrays is unverified.** Neither
  their NumPy headers nor the Hugging Face record schema contains band names.
  The local matching clear TIFFs also have no band descriptions.
- Values above 10,000 occur in cloudy p100 and p102. The original DSen2-CR
  configuration explicitly clips optical inputs at 10,000 before dividing
  by 2,000, so those raw values are clipped by the established preprocessing.
  Their physical cause is unknown.

## Evidence levels

- **Verified by authoritative evidence:** directly matched to a named
  source TIFF, published record schema, or upstream source code.
- **Strongly supported:** follows the upstream loader or dataset convention,
  but this specific cloudy payload lacks a direct provenance link.
- **Plausible but unverified:** consistent with labels or expected formats,
  without decisive source-level evidence.
- **Unknown:** unavailable from inspected artifacts and sources.

## Source records and retrieval trail

### Hugging Face mirror

The dataset is `Hermanni/sen12mscr`; its card identifies it as a reorganized
SEN12MS-CR mirror with a Parquet viewer. The default configuration's train
split includes the scene shard `spring/scene_1.parquet`. The card/schema gives
`season`, `scene`, and `patch` as string fields; `cloudy` and `target` as
binary fields; and `opt_shape` as a list of dimensions. It documents cloudy
and target values as int16 HWC arrays, typically `(256,256,13)`. The preview
shows the identifiers p100, p101 and p102 for spring / scene 1. The binary
cells in that preview are explicitly truncated. The schema contains no
ordered band-name field, CRS, affine transform, or acquisition dates.

The intended record key is therefore:

| Patch | Dataset | Config / split | season | scene | patch | Expected optical shape |
|---|---|---|---|---|---|---|
| p100 | `Hermanni/sen12mscr` | `default` / `train` | `spring` | `1` | `p100` | `[256,256,13]` |
| p101 | `Hermanni/sen12mscr` | `default` / `train` | `spring` | `1` | `p101` | `[256,256,13]` |
| p102 | `Hermanni/sen12mscr` | `default` / `train` | `spring` | `1` | `p102` | `[256,256,13]` |

The Viewer `/filter` API accepts a dataset, config, split and `where`
predicate; the documented exact-string syntax is quoted column names and
single-quoted values. A suitable filter is:

```text
"season"='spring' AND "scene"='1' AND "patch"='p100'
```

The dataset card shows that the dataset has Parquet export, which is the
documented prerequisite for the API. However, the project has no saved
successful filtered response for these three rows. On 2026-12-05 the project
environment's DNS lookup for `datasets-server.huggingface.co` failed with
`[Errno 11001] getaddrinfo failed`; no filtered payload was received in that
attempt. The public browser preview is evidence that records with those keys
exist, not evidence that the local cloudy binary is byte-for-byte that row's
payload.

No upstream per-row SHA-256/checksum was found in the inspected card, preview,
or local recovery artifacts. The SHA-256 values below were calculated from
local `.bin` files only; they are not remote-record checksums.

### Local artifact layout and decoder

The existing decoder [decode_sample.py](../decode_sample.py) reads the p100
sample payloads as follows:

```python
cloudy = np.fromfile(path, dtype="<i2").reshape(256, 256, 13)
target = np.fromfile(path, dtype="<i2").reshape(256, 256, 13)
sar = np.fromfile(path, dtype="<f4").reshape(256, 256, 2)
```

This is a layout/dtype decode only. It does not load sample identity, source
URL, band labels, CRS, or transform. Re-decoding does not change the source
provenance of a headerless binary file.

| Patch | Raw cloudy payload | Raw target payload | Decoded cloudy array | Decoded target array |
|---|---|---|---|---|
| p100 | `data/raw/sen12ms-cr/hf_recovered/spring_scene1_p100/cloudy.bin` | `data/raw/sen12ms-cr/hf_recovered/spring_scene1_p100/target.bin` | `data/raw/sen12ms-cr/sample/cloudy.npy` | `data/raw/sen12ms-cr/sample/target.npy` |
| p101 | `data/raw/sen12ms-cr/hf_recovered/spring_scene1_p101/cloudy.bin` | `data/raw/sen12ms-cr/hf_recovered/spring_scene1_p101/target.bin` | `data/raw/sen12ms-cr/hf_recovered/spring_scene1_p101/cloudy.npy` | `data/raw/sen12ms-cr/hf_recovered/spring_scene1_p101/target.npy` |
| p102 | `data/raw/sen12ms-cr/hf_recovered/spring_scene1_p102/cloudy.bin` | `data/raw/sen12ms-cr/hf_recovered/spring_scene1_p102/target.bin` | `data/raw/sen12ms-cr/hf_recovered/spring_scene1_p102/cloudy.npy` | `data/raw/sen12ms-cr/hf_recovered/spring_scene1_p102/target.npy` |

The prior multi-sample run manifest contains only p100 and describes it as a
local decoded SEN12MS-CR sample. It also explicitly records that the cloudy
identity and band order are not independently established. It is not a
record-level retrieval manifest for p100–p102.

## Local payload hashes and decoding checks

All three cloudy and target binary payloads are 1,703,936 bytes, exactly
`256 × 256 × 13 × 2`. Each SAR payload is 524,288 bytes, exactly
`256 × 256 × 2 × 4`. For each patch, the local cloudy, target, and SAR `.bin`
payloads decode to their corresponding `.npy` arrays with exact element
equality. This verifies byte decoding and array layout, not source identity.

| Patch | `cloudy.bin` SHA-256 | `target.bin` SHA-256 | `sar.bin` SHA-256 |
|---|---|---|---|
| p100 | `d79fe29fd9cf3d5dc4db1a5420e85df7140bec27b04f462c453f7dac6b3f58cf` | `470b66beaae52b12946380e890641425bcd15284f095e7df26608c20ef9c277b` | `a25ed04dc517fb32e0811da07b83c6e7d357a6c496860c77628a207fd7303fc1` |
| p101 | `f40f8a87b5a11ea083589be6a59112f00e4d17b2b6587a78d85ec43711e8c58a` | `feca5d0c901f7c17e7f56e58bf814769a007f1a81e2a418813227c8c66d34691` | `59ce1a316eb947621e01a9b5b66475c4696e5aa9dc526aea004ef31912eb6df3` |
| p102 | `c24d0fdafabbfa696c88777dc54b7e6ef4d1d2d42254be32a0ae2c200e170b70` | `bdeb1ff26d6437b28eefc9245d1de4415bce1d68b5b9c0edd19911c455b73dea` | `c1e1cc992684d9f84658bf32ecbc2f47b2b6a6e06d903a92f04847a26d651a52` |

The three target binary hashes also equal SHA-256 of the corresponding clear
GeoTIFF's pixels after reading all bands, moving the data from CHW to HWC, and
casting the values to little-endian int16. This confirms the target pixel
payload and order within the TIFF, but does not supply band names or verify
the cloudy payload.

## Cloudy-to-target pairing

### Verified

The target files match these members of the local partial official clear
archive, pixel-for-pixel:

| Patch | Target archive member | Grid |
|---|---|---|
| p100 | `ROIs1158_spring_s2/s2_1/ROIs1158_spring_s2_1_p100.tif` | EPSG:32737, 256×256, 10 m; x origin 390772.33899 m |
| p101 | `ROIs1158_spring_s2/s2_1/ROIs1158_spring_s2_1_p101.tif` | EPSG:32737, 256×256, 10 m; x origin 392052.33899 m |
| p102 | `ROIs1158_spring_s2/s2_1/ROIs1158_spring_s2_1_p102.tif` | EPSG:32737, 256×256, 10 m; x origin 393332.33899 m |

For all three comparisons, differing elements = 0 and maximum absolute
difference = 0. The archive is incomplete and streaming reaches an
unexpected-end-of-data error after readable members; no cloudy archive member
was available for comparison.

### Unknown

There is no matching cloudy GeoTIFF locally, no saved filtered API row, and
no remote payload hash. Thus the evidence does not establish that each local
cloudy array is from the intended source record, nor that its cloudy and
target values came from the same authoritative record. The directory name,
CSV manifest label, and spatially adjacent target patches are consistent
with p100/p101/p102 but are not substitutes for row-level provenance.

## Channel order

The expected model sequence is:

`B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B10, B11, B12`

### Upstream evidence

1. The original DSen2-CR `feature_detectors.py` gives the spectral names in
   channel order and maps its NumPy zero-based indices 0–12 to the 13 optical
   channels. Its cloud/shadow calculations use those indices.
2. The original DSen2-CR loader reads TIFF channel arrays with `rasterio`
   (`src.read()` / `src.read(window=...)`) and then clips/scales each channel;
   that code does not permute the optical channels.
3. The DSen2-CR main configuration sets 13 optical channels and clip bounds
   0 and 10,000. Its data normalization divides the optical values by 2,000.
4. The original unpack notebook extracts/renames the source archives and does
   not itself reorder pixels or bands.

Together these strongly support that a DSen2-CR input made by reading an
official cloudy TIFF in stored order should use the sequence above. They do
not connect a particular channel in a headerless cloudy `.bin` to a band
name. The Hugging Face card specifies HWC shape/dtype and byte decoding but
does not publish a band-name list or a converter provenance chain for these
local binary bytes. The exact clear TIFFs have no band descriptions either.

`run_inference.py`, `preprocess_dsen2_cr_optical()`, the multi-sample
manifest, and the geospatial pipeline accept or assert this sequence when
the caller supplies those labels. For an unlabeled NumPy array those labels
are a declaration, not a measurement. Assigning the constant
`DSEN2_CR_BAND_ORDER` does not independently verify the array's channel
identity.

**Assessment:** expected source/model convention — **strongly supported**;
band labels physically attached to recovered cloudy arrays — **unknown**;
cloudy array's actual channel-to-band mapping — **plausible but unverified**.

## Values above 10,000

Counts use all `256 × 256 × 13 = 851,968` optical values per cloudy array.

| Patch | Min | Max | Values >10,000 | Percent of all values |
|---|---:|---:|---:|---:|
| p100 | 5 | 10,588 | 292 | 0.03427359% |
| p101 | 5 | 9,454 | 0 | 0.00000000% |
| p102 | 6 | 10,399 | 44 | 0.00516451% |

The original DSen2-CR setup explicitly sets optical `clip_min=0`,
`clip_max=10000`, and `scale=2000`; its loader clips each channel then
divides by the scale. Therefore, seeing some raw values above the clip maximum
does not conflict with the model's input preprocessing: those values are
clamped to 10,000 before inference. The source of those individual high raw
values (valid bright/saturated measurements, encoding detail, or another
cause) cannot be identified from these arrays alone. This audit leaves the
existing clipping behavior unchanged.

## Claim assessment

| Claim | Assessment | Evidence / limitation |
|---|---|---|
| The p100, p101 and p102 target arrays correspond to the named clear TIFFs. | **Verified by authoritative evidence** | Exact pixel equality and matching decoded-pixel / target payload hashes for named archive members. |
| Local binary payloads decode to the local NumPy arrays. | **Verified** | Exact equality after documented little-endian dtype and HWC reshape. |
| Hugging Face has records with the intended season/scene/patch keys. | **Verified** | Public viewer preview lists them; binary cells are truncated. |
| The local cloudy binaries came from those exact Hugging Face records. | **Unknown** | No stored response, provenance manifest, remote hash, or direct payload equality test. |
| Each local cloudy payload is paired with its same-ID target from one authoritative record. | **Unknown** | Target is verified independently; cloudy row association is not. |
| Official DSen2-CR source convention uses the expected 13-channel order. | **Strongly supported** | Original channel-index comments plus order-preserving TIFF reader. |
| Those labels are confirmed for the local cloudy arrays. | **Unknown** | No channel labels or matching cloudy TIFF; `band_order` in manifests is declarative. |
| The observed values above 10,000 are handled by original model preprocessing. | **Verified** | Original config clips optical bands to 10,000 and scales by 2,000. |
| Physical cause of those high raw values. | **Unknown** | Array values alone do not identify sensor/processing cause. |

## Evidence needed to close the remaining gaps

For each patch, save an approved filtered Dataset Viewer response containing
the exact `season`, `scene`, `patch`, `cloudy`, `target`, and `opt_shape`
fields, plus retrieval time and response hash. Verify identifiers first,
decode the base64 binary fields as little-endian int16 HWC arrays, and compare
the retrieved values exactly against the local arrays. This would establish
that the local payloads match the mirror's row and that cloudy and target
belong to that row, while still not adding band names or geospatial metadata
to the mirror record.

For direct band identity and grid checks, obtain the exact official cloudy
GeoTIFF member for each patch and inspect its per-band metadata. If it lacks
band descriptions, use the official source's authoritative band-order
specification and a documented loader path that preserves the source TIFF
channel order; do not infer band identities from pixel values.

## Sources checked

- [Hugging Face dataset card/viewer](https://huggingface.co/datasets/Hermanni/sen12mscr) — record fields, p100/p101/p102 preview, array encoding, shapes, and the absence of band labels in the listed schema.
- [Hugging Face Dataset Viewer filter API](https://huggingface.co/docs/dataset-viewer/en/filter) — supported fields/parameters and exact predicate syntax; this audit did not retrieve a new row payload.
- [Original DSen2-CR `dataIO.py`](https://github.com/ameraner/dsen2-cr/blob/main/Code/tools/dataIO.py) — reads raster bands in stored order and applies clipping/scaling.
- [Original DSen2-CR `feature_detectors.py`](https://github.com/ameraner/dsen2-cr/blob/main/Code/tools/feature_detectors.py) — band names and zero-based channel-index mapping.
- [Original DSen2-CR `dsen2cr_main.py`](https://github.com/ameraner/dsen2-cr/blob/main/Code/dsen2cr_main.py) — 13-channel input, optical clip bounds, and scale 2000.
- [Original DSen2-CR unpack notebook](https://github.com/ameraner/dsen2-cr/blob/main/Data/unpack_dataset.ipynb) — downloads/extracts and renames archives without an explicit channel permutation.
- Local source of clear target pixels: `data/raw/sen12ms-cr/spring/ROIs1158_spring_s2.tar.gz`, members listed in the pairing table.

