# Bounded Data Recovery Report: p100–p102

**Date:** 2026-12-06
**Scope:** one bounded attempt to recover the exact spring / scene 1 records for p100, p101 and p102 from the `Hermanni/sen12mscr` Hugging Face mirror. No other samples or sources were pursued.

## Result

No authoritative rows or optical/SAR payloads were recovered. The project environment could not resolve the Hugging Face Dataset Viewer API host, and the web retrieval tool separately reported the filtered endpoint inaccessible. No HTTP response status or body size was received. The attempt stopped without retrying through another source.

Therefore, this attempt did not establish that the local cloudy arrays are the requested Hugging Face rows, that they are authoritatively paired with the local targets, or that their 13 channels have the expected identities. The existing three samples remain unsuitable as trusted paired evaluation inputs for accuracy-improvement experiments. They remain usable for software smoke tests and explicitly provisional diagnostics.

## What was inspected

- `docs/DATA_RECOVERY_NOTES.md` and `docs/CLOUDY_INPUT_PROVENANCE_AUDIT.md`, including the prior API query, record schema, file layout, hashes, target TIFF checks, and earlier DNS failure.
- The project file search found `decode_sample.py` as the local binary decoder and no dedicated successful Hugging Face retrieval script or saved Dataset Viewer row response.
- Existing p100–p102 `.bin` payloads and `.npy` arrays were read only to record local checksums and sizes. Their prior decoding/equality checks are preserved in the provenance audit.
- Previously recorded candidate dataset keys are `dataset=Hermanni/sen12mscr`, `config=default`, `split=train`, with exact string keys `season=spring`, `scene=1`, and `patch=p100|p101|p102`.

The public viewer record keys and schema were previously observed, but the viewer truncates binary cells. They are candidate source records, not recovered payloads.

## Retrieval attempts

### Project environment DNS and HTTPS attempt

The one bounded direct attempt first checked DNS for `datasets-server.huggingface.co`. It returned:

```text
DNS ERROR: gaierror [Errno 11001] getaddrinfo failed
```

Because the host did not resolve, no HTTPS request was sent and there is no HTTP status, response `Content-Length`, or response-body size to report. The bounded client was configured to abort if a response body exceeded 10 MiB; it never received a response.

### Separate web retrieval attempt

One direct open was attempted for the p100 filter request. The tool returned an internal retrieval error stating that the `datasets-server.huggingface.co/filter` URL was not accessible via that tool. This was a tool access failure, not an HTTP status returned by Hugging Face. No record data was obtained.

### Exact candidate requests

These are the reproducible one-row filter URLs attempted/intended for the exact three keys. They use the Viewer API's previously documented exact-string predicate and do not request the Parquet shard directly:

- p100: `https://datasets-server.huggingface.co/filter?dataset=Hermanni%2Fsen12mscr&config=default&split=train&where=%22season%22%3D%27spring%27%20AND%20%22scene%22%3D%271%27%20AND%20%22patch%22%3D%27p100%27&offset=0&length=1`
- p101: `https://datasets-server.huggingface.co/filter?dataset=Hermanni%2Fsen12mscr&config=default&split=train&where=%22season%22%3D%27spring%27%20AND%20%22scene%22%3D%271%27%20AND%20%22patch%22%3D%27p101%27&offset=0&length=1`
- p102: `https://datasets-server.huggingface.co/filter?dataset=Hermanni%2Fsen12mscr&config=default&split=train&where=%22season%22%3D%27spring%27%20AND%20%22scene%22%3D%271%27%20AND%20%22patch%22%3D%27p102%27&offset=0&length=1`

The p100 URL was the sole request attempted in this turn. Since the host-level failure prevents all three requests, p101 and p102 were not separately retried. The documented filter API is a plausible selective retrieval mechanism; support for these rows at request time remains unverified. No full Parquet shard or large archive was downloaded.

## Local payload inventory and hashes

The values below identify the local files only. They are **not** hashes supplied by Hugging Face and do not prove source provenance. Optical binary payloads are 1,703,936 bytes each (`256 × 256 × 13 × 2`); SAR binaries are 524,288 bytes each (`256 × 256 × 2 × 4`). The `.npy` hashes include NumPy file headers and should not be compared directly with raw payload hashes.

| Patch | Local folder | Cloudy `.bin` SHA-256 | Target `.bin` SHA-256 | SAR `.bin` SHA-256 | Cloudy `.npy` SHA-256 | Target `.npy` SHA-256 |
|---|---|---|---|---|---|---|
| p100 | `data/raw/sen12ms-cr/sample/` | `d79fe29fd9cf3d5dc4db1a5420e85df7140bec27b04f462c453f7dac6b3f58cf` | `470b66beaae52b12946380e890641425bcd15284f095e7df26608c20ef9c277b` | `a25ed04dc517fb32e0811da07b83c6e7d357a6c496860c77628a207fd7303fc1` | `0b3da484f5e1bab84acbf5686d6e34ba34dcae5923c42ef1955f28281cf2fcb0` | `34660783ff258de0f07af77723038e7975af2b56657fc0df847c13251cbace08` |
| p101 | `data/raw/sen12ms-cr/hf_recovered/spring_scene1_p101/` | `f40f8a87b5a11ea083589be6a59112f00e4d17b2b6587a78d85ec43711e8c58a` | `feca5d0c901f7c17e7f56e58bf814769a007f1a81e2a418813227c8c66d34691` | `59ce1a316eb947621e01a9b5b66475c4696e5aa9dc526aea004ef31912eb6df3` | `76756fd851a1a575f901a4d50bcada47026adddd84e881adeb70692414a3c40a` | `159c9a94c603fd7c4ae7c9e94990db637f5123ee7eeed5ef3b4dbab542abe848` |
| p102 | `data/raw/sen12ms-cr/hf_recovered/spring_scene1_p102/` | `c24d0fdafabbfa696c88777dc54b7e6ef4d1d2d42254be32a0ae2c200e170b70` | `bdeb1ff26d6437b28eefc9245d1de4415bce1d68b5b9c0edd19911c455b73dea` | `c1e1cc992684d9f84658bf32ecbc2f47b2b6a6e06d903a92f04847a26d651a52` | `829bef2a2676650bb969a54088174a1daa3662118a8a41d576ae654dc53030df` | `c10da7bfcf5ce685a2aa646382480c448cca62c3c1260b8006e18ea36deaa872` |

Per the existing decoder and provenance audit, local optical arrays are HWC `(256,256,13)` `int16`, and SAR arrays are HWC `(256,256,2)` `float32`. Each local binary payload decodes exactly to its corresponding local NumPy array. No remote array was available for a local-versus-authoritative comparison, so no exact-match counts or cross-source maximum differences can be calculated.

## Per-record verification status

| Requested key | Candidate row visible in prior viewer evidence | Authoritative row response recovered now | Cloudy payload compared | Target payload compared | SAR payload recovered | Pairing established by one row | Channel order established |
|---|---|---|---|---|---|---|---|
| spring / 1 / p100 | Yes, previously observed; binary preview truncated | No | No | No | No | No | No |
| spring / 1 / p101 | Yes, previously observed; binary preview truncated | No | No | No | No | No | No |
| spring / 1 / p102 | Yes, previously observed; binary preview truncated | No | No | No | No | No | No |

The earlier clear-target checks remain valid: each local target array matches its named target GeoTIFF pixel-for-pixel. That verifies target content against the local clear archive, not that a cloudy payload and target were returned together in the same authoritative dataset row.

The previously inspected Hugging Face schema lists season, scene, patch, binary cloudy/target/SAR values and optical/SAR shapes. It does not include channel names/order, CRS, affine transform, pixel mask, or acquisition dates. Even a successful row match would establish content and row pairing, but would not alone establish the missing channel labels or geospatial metadata.

## Conclusion and experiment readiness

- **Recovered authoritative records:** 0 of 3.
- **Cloudy/target payloads downloaded:** none.
- **HTTP status / response size:** unavailable because neither access path returned an HTTP response.
- **Existing local files changed:** none. No predictions, source arrays, checkpoints, or recovery notes were overwritten.
- **Channel ordering:** still supported only by upstream DSen2-CR conventions; actual local cloudy-array channel mapping remains unverified.
- **Pairing:** remains unverified for all three cloudy arrays. The targets themselves remain verified against the clear TIFFs.
- **Suitability:** these samples are **not sufficiently trustworthy for further accuracy-improvement experiments or target-guided preprocessing/model selection**. They may still be used for provisional diagnostics and pipeline smoke tests if every result retains the provenance caveat.

This concludes the single bounded recovery attempt. No alternate source, scene, archive, or sample was pursued. Further recovery requires a separate decision if the Hugging Face API becomes reachable or if a specific selective retrieval path is approved.

