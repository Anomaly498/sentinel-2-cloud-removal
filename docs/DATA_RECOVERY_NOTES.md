# SEN12MS-CR P100 Provenance and Recovery Notes

Investigation date: 2026-12-05

## Scope

This note separates evidence about the local cloud-free target from the
unverified origin of the local cloudy and SAR binary arrays. No data was
downloaded during this investigation.

## Sample identity and local files

| Evidence | Result | Confidence |
|---|---|---|
| Cloud-free source member | The local archive data/raw/sen12ms-cr/spring/ROIs1158_spring_s2.tar.gz contains ROIs1158_spring_s2/s2_1/ROIs1158_spring_s2_1_p100.tif. The member was read from the archive stream into memory. | Verified from member name and bytes |
| Target raster | 256 × 256, 13 bands, UInt16, EPSG:32737, 10 m pixels; affine origin approximately (390772.33899, 8114182.83606), x pixel size 10 m, y pixel size -10 m. No per-band descriptions, nodata value, or acquisition-date tags; only AREA_OR_POINT=Area dataset tag. | Verified |
| Target array | target.npy is HWC (256,256,13), int16. Transposing to CHW yields exact pixel equality with all 13 bands read from the named target TIFF: zero differing values. The decoded target.bin has the expected byte count for that array. | Verified |
| Cloudy array | cloudy.npy is HWC (256,256,13), int16; cloudy.bin has the expected byte count. The local decode_sample.py only reads the binary file and reshapes it; it records no source URL, filename, checksum, or row key. | Shape and decode verified; source identity not verified |
| SAR array | sar.npy is HWC (256,256,2), float32; the decoder similarly has no source URL, filename, checksum, or row key. | Shape and decode verified; source identity not verified |
| Pair identifier | The project manifest labels the pair spring_scene1_p100. The target filename and archive path support spring / scene 1 / p100 for the target. | Target verified; cloudy/SAR linkage is a project declaration |

The local cloud-free archive is 179,564,160 bytes and is incomplete: streaming
tar reading reaches the p100 target member, but reading onward ends with an
unexpected end-of-data error. Random-access full-archive indexing also fails
because the gzip stream lacks its complete end marker. The named p100 member
itself was fully read (1,706,432 bytes) and opened successfully in Rasterio.

## Dataset and decoder band order

The expected SEN12MS-CR / DSen2-CR optical sequence is:

B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B10, B11, B12.

Evidence for the expected sequence:

- The original DSen2-CR feature_detectors.py documents Sentinel-2 channel
  names against GDAL one-based and NumPy zero-based indices. Its cloud and
  shadow routines use the corresponding indices.
- The original DSen2-CR loader reads GeoTIFF bands in stored order with
  rasterio.read() and does not reorder them.
- The original DSen2-CR preprocessing clips each optical channel and divides
  by 2000 in place, also without channel reordering.
- The project’s DSen2-CR input constant matches that sequence.

The local target TIFF has no descriptions or per-band metadata. Its matching
target array preserves the TIFF's stored channel order exactly, but the
channel names are not encoded in either file. The expected sequence is
therefore supported by dataset/model conventions and original code, not by
per-band labels inside this p100 target TIFF.

The local cloudy array cannot yet be independently mapped to those bands:
there is no matching cloudy TIFF or metadata tied to cloudy.bin/cloudy.npy.
Hugging Face describes the arrays as HWC and int16, but its record schema has
no ordered band-name field. Shape, dtype, or appearance alone cannot prove
channel identity. Recovering and matching the exact cloudy source is required
to test that the local cloudy array has the same channel sequence and values.

## Cloudy/target pairing and exact missing data

The official TUM release separates cloudy and cloud-free spring optical data.
The original DSen2-CR unpacking notebook downloads:

- Cloud-free archive: ROIs1158_spring_s2.tar.gz
- Cloudy archive: ROIs1158_spring_s2_cloudy.tar.gz
- Official cloudy archive endpoint:
  https://dataserv.ub.tum.de/s/m1554803/download?path=%2F&files=ROIs1158_spring_s2_cloudy.tar.gz

The notebook's rename logic strips the sensor/source tokens while preserving
the ROI and patch identifier, allowing inputs from the cloudy and clear
folders to share a filename. The expected cloudy p100 basename is therefore
ROIs1158_spring_s2_cloudy_1_p100.tif before that rename step. Its exact
archive member path has not been inspected locally and remains to be confirmed
from the archive itself.

No matching cloudy GeoTIFF or complete cloudy archive exists in the local
project. The target p100 source member is confirmed, but the local cloudy
array has not been compared with the corresponding cloudy TIFF or with the
Hugging Face row payload. Thus the target is verified as p100, while the
cloudy/target pixel pairing is not independently verified for the local
arrays.

## Hugging Face mirror findings

The Hermanni/sen12mscr mirror is a reorganized Parquet copy of SEN12MS-CR.
Its card documents binary sar, cloudy, and target arrays, opt_shape,
sar_shape, season, scene, and patch; optical values are documented as int16
HWC arrays, typically (256,256,13). It does not document per-band names,
CRS/affine transforms, acquisition dates, or a pixel mask in the row schema.

The public dataset viewer shows a record with season=spring, scene=1,
patch=p100 and optical shape [256,256,13]. This confirms that the mirror has
a record carrying those identifiers. The viewer truncates the binary array
payloads; a filtered row/API response was not available in this
investigation. Consequently, the displayed identity does not prove that the
local cloudy.npy bytes came from that row. No Parquet file was downloaded.

The mirror's dataset card states CC BY 4.0. The SEN12MS-CR release is
distributed under CC BY 4.0 according to its publication and dataset page.
The original DSen2-CR code repository is GPL-3.0; that code license does not
replace the dataset license.

## Acquisition and temporal metadata

The official dataset description and paper state that SEN12MS-CR contains
2018 observations, with patches from the cloudy, cloud-free, and SAR
modalities georeferenced/co-registered and paired within the same
meteorological season to limit surface changes.

No exact cloudy or target acquisition date/time, product/tile identifier, or
elapsed time is recorded in the local arrays, the p100 target TIFF tags, the
Hugging Face row schema, or the inspected project manifest. The season is
not a date. The Zenodo cloud-coverage CSV records season, image identifiers,
and a scalar cloud percentage, but is not a source of p100 acquisition dates.

Temporal differences are a plausible contributor to pixelwise reconstruction
errors: the SEN12MS-CR paper explicitly lists land-cover, atmosphere, and
daytime acquisition changes between cloudy references and cloud-free targets
as challenging cases. The actual time difference for this p100 pair is
unknown, so temporal change cannot be assigned as the cause of any specific
dark region.

## Cloud and shadow masks

- No p100 pixel-level cloud/shadow mask is present in local files or the
  inspected Hugging Face schema.
- The Zenodo record at DOI 10.5281/zenodo.17114706 supplies
  cloud_coverage.csv with a continuous percentage per cloudy tile and
  reference clear tile. A scalar percentage is not a pixel mask. Previous
  inspection found no exact p100 filename/identifier row.
- The original SEN12MS-CR paper describes cloud-probability masks computed
  post hoc for cloud-coverage statistics; they were not used to select or
  construct samples.
- Original DSen2-CR code has a heuristic get_cloud_cloudshadow_mask()
  detector that estimates labels from spectral thresholds on a cloudy image.
  That is an algorithm-generated estimate, not an independently supplied
  p100 ground-truth annotation.

No cloud-specific p100 metrics should be reported until a correctly matched
pixel mask with documented provenance and label semantics is available.

## Geospatial alignment

The p100 target TIFF provides a verified reference grid. The existing output
GeoTIFF has matching CRS, affine transform, width, height, and band count;
its dtype is deliberately float32 rather than the reference's uint16, and it
assigns project band descriptions that the target source does not contain.
The output grid fields are copied from target-grid metadata.

The SEN12MS-CR documentation supports patch-level co-registration as a
dataset property. However, without the matching cloudy TIFF, this project
cannot compare the cloudy source CRS, transform, dimensions, resampling, or
spatial origin with the target for this particular pair. The target grid
provides a reasonable output reference, but it does not independently verify
that the local cloudy array corresponds to that same grid/pair.

## Sources checked

| Source | URL / file | Use and finding |
|---|---|---|
| Official SEN12MS-CR / MediaTUM release | [Record 1554803](https://mediatum.ub.tum.de/1554803) | Dataset source. The checked-in local clear archive is partial; its p100 target member is readable and verified. |
| Official expected cloudy archive | [TUM download endpoint](https://dataserv.ub.tum.de/s/m1554803/download?path=%2F&files=ROIs1158_spring_s2_cloudy.tar.gz) | Exact missing archive identified from the original DSen2-CR unpacking notebook; not downloaded. |
| Original DSen2-CR unpacking notebook | [Data/unpack_dataset.ipynb](https://github.com/ameraner/dsen2-cr/blob/main/Data/unpack_dataset.ipynb) | Confirms separate cloudy and clear archives and shared ROI/patch filename normalization. |
| Original DSen2-CR input loader | [Code/tools/dataIO.py](https://github.com/ameraner/dsen2-cr/blob/main/Code/tools/dataIO.py) | Reads raster bands in stored order and performs the optical normalization without channel permutation. |
| Original DSen2-CR channel-index comments | [Code/tools/feature_detectors.py](https://github.com/ameraner/dsen2-cr/blob/main/Code/tools/feature_detectors.py) | Documents band identities against GDAL/NumPy indices used by the original cloud detector. |
| SEN12MS-CR dataset description | [Dataset page](https://patricktum.github.io/cloud_removal/sen12mscr/) | States 2018, 175 ROIs, patch triplets, and patch-wise co-registration. |
| SEN12MS-CR paper | [Ebel et al. 2020](https://elib.dlr.de/138015/1/09211498.pdf) | States same-season pairing and documents temporal-change limitations and post-hoc cloud-probability estimates. |
| Hugging Face mirror | [Hermanni/sen12mscr dataset card](https://huggingface.co/datasets/Hermanni/sen12mscr) | Confirms HWC/int16 array encoding and identifier columns; viewer exposes spring/1/p100 but truncates binary values. |
| Cloud coverage annotations | [Zenodo record](https://zenodo.org/records/17114706); [cloud_coverage.csv](https://zenodo.org/records/17114706/files/cloud_coverage.csv?download=1) | Provides scalar cloud coverage and identifiers, not a pixel mask. Record license is CC BY 4.0. The 15.4 GB Data.zip was not downloaded. |

## Current recovery status and next verification

- Target p100 GeoTIFF member: recovered from the local partial clear archive
  stream and verified against target.npy.
- Cloudy p100 GeoTIFF: not recovered.
- Cloudy array source/identity and exact pairing to the target: not proven.
- Canonical model/dataset band sequence: supported by original DSen2-CR
  channel-index code and dataset conventions; not embedded in local arrays.
- Cloudy-array band mapping: unverified until exact cloudy source values or
  authoritative per-band metadata are matched.
- Acquisition dates/time delta: unavailable for this p100 pair.
- Trustworthy pixel-level mask: unavailable.

The next targeted retrieval should obtain only the matching member from the
official ROIs1158_spring_s2_cloudy.tar.gz archive or a verified row-level
Hugging Face response. Preserve it outside Git. Before using it, verify its
archive member identity, file hash, dimensions, band count/order convention,
pixel values against cloudy.npy, CRS, affine transform, and grid against the
target. Do not infer a per-pixel mask from cloud percentage or cloud
appearance.

## Targeted cloudy P100 retrieval investigation (2026-12-05)

### Network reachability

Project-shell DNS lookup was attempted for `huggingface.co`,
`datasets-server.huggingface.co`, `cdn-lfs.huggingface.co`,
`cas-bridge.xethub.hf.co`, `dataserv.ub.tum.de`, and `mediatum.ub.tum.de`.
All six returned Windows `getaddrinfo` error 11001 (name not known). Thus no
direct shell HTTP request or HEAD response could be obtained from those hosts.
Public documentation and repository pages were readable through the research
browser, which is a separate network path; this does not establish that the
project runtime can reach the hosts. No dataset bytes were downloaded.

### Hugging Face row-level retrieval

The mirror identifies a scene-specific file at
`https://huggingface.co/datasets/Hermanni/sen12mscr/resolve/main/spring/scene_1.parquet`.
The repository file listing reports that shard as 2.52 GB. Its README lists
`season`, `scene`, and `patch` identifiers along with binary `cloudy`,
`target`, and `sar` fields and their shapes; optical data is decoded as
HWC `(256,256,13)` int16. The viewer's first record preview carries
`spring / scene 1 / p100`, but its payload preview is truncated. The schema
does not include band labels, CRS, transform, acquisition dates, or a mask.

The documented Dataset Viewer `/filter` endpoint can return filtered rows
from Parquet without requiring the client to download the full Parquet shard.
The candidate query is:

`https://datasets-server.huggingface.co/filter?dataset=Hermanni%2Fsen12mscr&config=default&split=train&where=%22season%22%3D%27spring%27%20AND%20%22scene%22%3D%271%27%20AND%20%22patch%22%3D%27p100%27&offset=0&length=1`

This is a retrieval route to try after approval, not a verified response from
this environment. The dataset viewer documents filtered row slices and says
its filter index may be partial for datasets over 5 GB (only the first 5 GB
are indexed). Since the target is represented in the first listed spring
scene shard, it is a plausible route, but the response must be checked for
the exact identifiers and `partial` status before accepting it.

Estimated one-row transfer, if the API returns the row's complete binary
fields as JSON/base64: the 13-band int16 cloudy array is 1,703,936 raw bytes;
target is another 1,703,936 bytes and 2-channel float32 SAR is 524,288 bytes.
Together they are 3,932,160 raw bytes, or approximately 5,242,884 base64
bytes before JSON overhead (about 5.0 MiB decimal 5.24 MB). This is a size
estimate from the documented schema and shapes, not a measured API response;
compression and endpoint behavior may change the actual transfer. The row
endpoint returns full row values rather than the truncated first-rows
preview, according to Hugging Face documentation. It is not yet known from
this environment whether the mirror's filter endpoint supports this dataset
at runtime or returns the binary cells within any service limits.

Direct HTTP byte-range access to the 2.52 GB Parquet shard is conceptually
possible only if the host honors ranges and the required Parquet metadata and
data pages can be located. The shard footer/row-group/page-index metadata
was not inspected, and the project's shell could not resolve Hugging Face.
Consequently, direct range extraction for `p100` is not established as
efficient. The server-side filter is the better first candidate. The exact
row index and parquet row-group layout remain unverified.

### Official archive member retrieval

The original DSen2-CR unpacking notebook names the official cloudy archive
`ROIs1158_spring_s2_cloudy.tar.gz` and gives this source URL:

`https://dataserv.ub.tum.de/s/m1554803/download?path=%2F&files=ROIs1158_spring_s2_cloudy.tar.gz`

An upstream SEN12MS-CR downloader's volume table reports the full spring
cloudy archive as 48,569,368 **512-byte disk sectors**, not bytes. The
correct script-derived size is 24,867,516,416 bytes (about 24.87 GB decimal;
23.16 GiB). The corresponding clear archive is 24,867,278,848 bytes. An
earlier interpretation of the table as bytes was incorrect and is corrected
here. These are full archive sizes, not the size of the p100 member. The
archive URL did not yield a HEAD/range response here because shell DNS failed.

The original DSen2-CR notebook's rename code preserves ROI and patch tokens.
An upstream SEN12MS-CR loader documents the directory and filename pattern
with a p407 example. Applying that pattern to the target p100 identifier
gives this candidate member path:

`ROIs1158_spring_s2_cloudy/s2_cloudy_1/ROIs1158_spring_s2_cloudy_1_p100.tif`

The basename for the unpacking notebook's flattened output is expected to be
`ROIs1158_spring_s2_cloudy_1_p100.tif`. The `p100` member itself has not been
listed or read from the official archive; the exact path is a documented
pattern applied to the requested identifier, not proof that the member exists
at that path.

A standard `.tar.gz` is a gzip-compressed sequential tar stream. HTTP ranges
can return byte intervals if the server supports them, but a range beginning
at the member's compressed offset cannot normally be decompressed alone
without gzip restart/index information. No archive index or compressed
member offset was found. Streaming from byte zero until the p100 member may
avoid downloading the complete archive if that member occurs early, but its
position and resulting transfer size are unknown. Exact-member retrieval via
the official archive is therefore not shown to be selectively addressable
within this investigation.

### What is needed to verify the existing `cloudy.npy`

The safest small retrieval is a filtered mirror record after approval. Before
using it, confirm that the returned row says exactly `season=spring`,
`scene=1`, `patch=p100`, `opt_shape=[256,256,13]`, and that the payload byte
length is 1,703,936. Decode the cloudy bytes as int16 HWC and compare all
values with `cloudy.npy`; record a SHA-256 checksum for the raw retrieved
payload and decoded array. Also compare the returned target bytes with the
already verified `target.npy`. An exact value match would establish the
mirror-row provenance of these array bytes, but not add CRS, affine transform,
dates, or channel-name metadata that the mirror does not provide.

For geospatial provenance, the exact cloudy GeoTIFF member is still needed.
If recovered, inspect its member path, TIFF dimensions, 13-band count, dtype,
band descriptions/tags, CRS, affine transform, nodata, and pixel values.
Compare its grid with the known target raster and compare its pixels against
`cloudy.npy` after a layout-only transpose. Do not relabel bands based only
on appearance or expected Sentinel-2 conventions.

### Retrieval decision

- Shell-reachable source hosts: none of the six tested Hugging Face or
  MediaTUM/TUM hosts resolved by DNS. The documentation/repository pages were
  accessible through the web research provider only.
- Selective Parquet retrieval: technically supported by the documented
  server-side `/filter` API; an exact matching response and its transfer size
  have not been measured. Estimated one-row JSON payload is roughly 5.24 MB
  before overhead if all three binary fields are returned.
- Exact archive-member retrieval: not confirmed. The upstream script-derived
  full cloudy archive size is 24,867,516,416 bytes (512-byte sectors
  multiplied by 512); no index, member offset, or server range response was
  available to estimate a prefix-only extraction.
- Downloaded data: none. Existing `cloudy.npy`, `cloudy.bin`, `target.npy`,
  and inference outputs were not changed.

### Sources for this investigation

- [Hugging Face dataset card and schema](https://huggingface.co/datasets/Hermanni/sen12mscr): shard paths, array encoding, dimensions, record identifiers, and CC BY 4.0 license.
- [Hugging Face scene shard listing](https://huggingface.co/datasets/Hermanni/sen12mscr/tree/main/spring): `scene_1.parquet` listed as 2.52 GB.
- [Hugging Face `/filter` API documentation](https://huggingface.co/docs/dataset-viewer/en/filter): server-side row filtering and partial-index caveat.
- [Hugging Face `/rows` API documentation](https://huggingface.co/docs/dataset-viewer/en/rows): row slices without downloading the complete Parquet export.
- [Original DSen2-CR unpacking notebook](https://github.com/ameraner/dsen2-cr/blob/main/Data/unpack_dataset.ipynb): official cloud archive URL and rename procedure.
- [Upstream SEN12MS-CR loader](https://github.com/PatrickTUM/UnCRtainTS/blob/main/data/dataLoader.py): expected cloudy directory/name pattern, shown with p407.
- [Upstream downloader size table](https://github.com/PatrickTUM/SEN12MS-CR-TS/blob/master/util/dl_data.sh): spring cloudy archive size 48,569,368 sectors (512-byte units), or 24,867,516,416 bytes.

No download was performed in this investigation. A later bounded recovery
attempt should use the one-row filter only; the alternative archive path
would require a selective-member method whose transfer size is established
before any archive bytes are fetched.
