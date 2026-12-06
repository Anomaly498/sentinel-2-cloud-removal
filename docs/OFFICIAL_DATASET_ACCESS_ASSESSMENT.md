# Official SEN12MS-CR Dataset Access Assessment

**Investigation date:** 2026-12-06  
**Scope:** Official MediaTUM access for exactly three candidate pairs: spring / scene 106 / patch 0, summer / scene 119 / patch 0, and fall / scene 139 / patch 1.  
**Outcome:** The official release provides identifiable modality and season archives, but no verified standalone-patch API. Full archive retrieval for the six required optical archives is approximately 201.15 GB.

## Summary

MediaTUM distributes SEN12MS-CR optical data as separate season-level compressed TAR files: one cloud-free Sentinel-2 archive and one cloudy Sentinel-2 archive per season. The official download page also lists Sentinel-1 archives, which are not needed by our selected no-SAR model. The FTP directory listing exposed archive filenames, a loader script, a supporting document, and a checksum list; it did not expose individual TIFF patches as top-level downloadable files.

The upstream DSen2-CR split list maps each selected sample to a common filename in both the `s2_cloudy` and `s2_cloudFree` modality directories. The original unpack notebook extracts the full modality archives and renames their files to that common key. This gives a credible record-level pairing procedure **after the files are obtained**, while the SEN12MS-CR documentation describes the image triplets as patch-wise co-registered.

I measured archive sizes using FTP metadata requests, without downloading archive bodies. The clear/cloudy archives for the three requested seasons total **201,149,968,192 bytes (201.15 GB decimal; 187.34 GiB)**. The HTTPS endpoint also responded to a one-byte Range request with HTTP 206, but its `Content-Range` covered the *entire* 21,910,216,767-byte spring cloudy archive. Therefore it did not provide a bounded one-byte response and cannot be treated as a safe partial-transfer mechanism.

**Recommendation:** Do not retrieve these six complete archives for three patches. No supported sample-level endpoint or verified archive index was found. The official source remains scientifically preferable, but practical access for this exact subset is poor unless the dataset maintainers provide a per-patch package, an archive index enabling a bounded stream, or an approved small official split archive.

## Official sources inspected

- [MediaTUM record 1554803](https://mediatum.ub.tum.de/1554803) is the primary source named by the SEN12MS-CR project and its mirror. The browser research service could not load the MediaTUM HTML record during this check; direct HTTPS requests to its archive endpoint and the official FTP service were still examined.
- The [SEN12MS-CR project download page](https://patricktum.github.io/cloud_removal/sen12mscr/) describes 122,218 256×256 patch triplets, says the cloudy optical, clear optical and radar samples are patch-wise co-registered, and documents `wget` and `rsync` access with the dataset's published access password.
- The original [DSen2-CR unpack notebook](https://github.com/ameraner/dsen2-cr/blob/main/Data/unpack_dataset.ipynb) downloads one archive per modality/season and runs `tar -xzf` on each archive. It traverses extracted ROI folders and renames modality-specific filenames to a shared season/ROI/patch name.
- The [SEN12MS-CR-TS download script](https://github.com/PatrickTUM/SEN12MS-CR-TS/blob/master/util/dl_data.sh) contains the mono-temporal SEN12MS-CR archive URL list and a size table. Its comments say that table is in 512-byte disk sectors for the available-space check; those values are not live archive `Content-Length` measurements.
- The [SEN12MS-CR paper](https://elib.dlr.de/138015/1/09211498.pdf) states that the dataset is shared under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Reuse should attribute Ebel, Meraner, Schmitt and Zhu and cite the dataset/paper. The dataset license is separate from the GPL license of the DSen2-CR code.

## What the official server exposes

An FTP directory-listing request to `dataserv.ub.tum.de` returned these top-level entries before its listing connection timed out:

- `ROIs1158_spring_s1.tar.gz`, `ROIs1158_spring_s2.tar.gz`, `ROIs1158_spring_s2_cloudy.tar.gz`
- `ROIs1868_summer_s1.tar.gz`, `ROIs1868_summer_s2.tar.gz`, `ROIs1868_summer_s2_cloudy.tar.gz`
- `ROIs1970_fall_s1.tar.gz`, `ROIs1970_fall_s2.tar.gz`, `ROIs1970_fall_s2_cloudy.tar.gz`
- `ROIs2017_winter_s1.tar.gz`, `ROIs2017_winter_s2.tar.gz`, `ROIs2017_winter_s2_cloudy.tar.gz`
- `sen12ms_cr_dataLoader.py`, `SupportingDocument.txt`, and `checksums.sha512`

No sample-level TIFF appeared in this root listing. The DSen2 notebook confirms that the cloud-free and cloudy optical archives are separate `.tar.gz` files, expands them with GNU tar, iterates their ROI directories, and maps the source names to a common key. The split CSV available in this project independently lists each candidate under the `s2_cloudy` and `s2_cloudFree` folders with the same standardized filename:

| Candidate | Official split-list filename | Split |
|---|---|---:|
| spring / scene 106 / patch 0 | `ROIs1158_spring_106_0.tif` | 3 (test) |
| summer / scene 119 / patch 0 | `ROIs1868_summer_119_0.tif` | 3 (test) |
| fall / scene 139 / patch 1 | `ROIs1970_fall_139_1.tif` | 3 (test) |

This is pairing metadata, not evidence that those six TIFFs are available individually on the server. The candidate names come from the upstream split list; their mirror rows and image bytes remain unrecovered.

## Archive sizes for the fixed candidates

The sizes below are the live FTP `SIZE`/`Content-Length` values returned by `curl -I` on 2026-12-06. The requests transferred headers only. Values are bytes; GB is decimal. These are the archive download sizes, distinct from the upstream script's older sector-based free-space figures.

| Season | Clear archive | Bytes | Cloudy archive | Bytes | Required pair total |
|---|---|---:|---|---:|---:|
| Spring | `ROIs1158_spring_s2.tar.gz` | 34,953,924,853 | `ROIs1158_spring_s2_cloudy.tar.gz` | 21,910,216,767 | 56,864,141,620 B (56.86 GB) |
| Summer | `ROIs1868_summer_s2.tar.gz` | 40,141,465,440 | `ROIs1868_summer_s2_cloudy.tar.gz` | 24,766,970,197 | 64,908,435,637 B (64.91 GB) |
| Fall | `ROIs1970_fall_s2.tar.gz` | 49,228,247,908 | `ROIs1970_fall_s2_cloudy.tar.gz` | 30,149,143,027 | 79,377,390,935 B (79.38 GB) |
| **All three candidates** | **Three clear archives** | **124,323,638,201** | **Three cloudy archives** | **76,826,329,991** | **201,149,968,192 B (201.15 GB; 187.34 GiB)** |

The source script's sector figures convert to smaller figures than these live archive transfer lengths. For example, its spring clear/cloudy values are 48,568,904 and 48,569,368 sectors (512-byte units), or 24.87 GB each. Those values are for its disk-space check and should not be presented as current compressed archive sizes. For transfer planning, the live FTP `Content-Length` results above are the stronger evidence.

## Range requests and archive-member access

The official HTTPS spring-cloudy URL used was:

`https://dataserv.ub.tum.de/s/m1554803/download?path=%2F&files=ROIs1158_spring_s2_cloudy.tar.gz`

A metadata-only GET with `Range: bytes=0-0` followed the redirect to MediaTUM's public DAV file URL and returned:

- HTTP status: `206`
- `Content-Type`: `application/gzip`
- `Content-Length`: `21910216767`
- `Content-Range`: `bytes 0-21910216766/21910216767`
- ETag: `"e670fdf6e26bc05e4c6388503fa70759"`

The request asked for one byte but the returned range describes the entire archive. I disposed of the response without reading or saving its body. The result establishes the archive's total length, but **does not establish useful bounded HTTP range support**. Header-only FTP checks reported the archive sizes; the FTP command's `Accept-ranges: bytes` text was not followed by a bounded FTP transfer test and is not evidence of sample-level access.

Even a standards-compliant byte range would not by itself select a member from `.tar.gz`: gzip is a sequential compressed stream, and TAR member headers are encountered while decompressing from the start. No gzip seek index, TAR sidecar index, HTTP member endpoint, or remote TIFF path was found. A streaming extraction could stop after a target member only if its internal member path and position were known; it might still consume a large prefix of the archive. The archive ordering and per-member compressed offsets for these candidates were not established. This is a possible engineering experiment, not a supported or size-bounded acquisition route.

The public project page documents both `wget` and `rsync`, and the official script uses direct archive URLs. Those methods select dataset files/components, not TIFF members inside compressed archives. `rsync` was not installed in the project environment, so its module was not independently listed; the official FTP root listing and archive URL structure are the observed server evidence.

## Commands and what they would download

The official unpack notebook's direct archive form is:

```bash
wget --no-check-certificate -O ROIs1158_spring_s2_cloudy.tar.gz \
  "https://dataserv.ub.tum.de/s/m1554803/download?path=%2F&files=ROIs1158_spring_s2_cloudy.tar.gz"
tar -xzf ROIs1158_spring_s2_cloudy.tar.gz
```

For a selected pair, the same command would need to be run once for that season's `*_s2.tar.gz` clear archive and once for its `*_s2_cloudy.tar.gz` archive. Replacing the two filenames with the summer or fall names yields the other candidates. **This downloads the full archive component** (spring pair about 56.86 GB, summer 64.91 GB, fall 79.38 GB). The extraction command then expands all its contents. It is not a small-patch command and is not recommended for the current three-patch requirement.

The official page also documents this full-root rsync example:

```bash
rsync -chavzP --stats rsync://m1554803@dataserv.ub.tum.de/m1554803/ .
```

That example is not a subset recipe. A single-file rsync path was not verified in this environment, and even if it works for the seasonal archive filename, the transfer would still be the full archive. The site's access password is published on its dataset page; it is omitted from these commands so it is not embedded in project documentation.

There is therefore **no verified exact command/API that downloads only one of the selected TIFF patches**. The split CSV supplies sample-to-modality filenames for matching after extraction, but the official host exposes season archives.

## Provenance, pairing and geospatial implications

The strongest reproducible procedure, if data are later obtained, is:

1. Keep the original archive names and source URLs.
2. Verify each archive checksum using the official `checksums.sha512` file where available.
3. Extract the cloud-free and cloudy TIFFs whose names map to the same standardized candidate filename in the DSen2 split list.
4. Preserve the original TIFFs, inspect their 13-band order, dtype, values, CRS, affine transform, dimensions and resolution, then compare both grids.
5. Record the original member names, common split-list key, checksums and archive checksums in the dataset manifest.

The split list plus matching modality filenames establishes a stronger pairing chain than project folder names alone. The dataset's published co-registration statement supports expected grid compatibility at dataset level; the two actual candidate TIFFs still need their metadata checked before claiming their grids match. The three samples remain candidates until retrieved and individually verified.

## Feasibility decision

| Question | Finding |
|---|---|
| Official source offers separate clear/cloudy components? | Yes, separate season-level `.tar.gz` archives; SAR is a third, optional modality archive. |
| Individual candidate TIFF files visible at official FTP root? | No; root listing contained archives and support files only. |
| Supported small record endpoint or archive-member API? | None found. |
| HTTP Range useful for selective acquisition? | Not in the probe: `0-0` returned a range covering the full spring-cloudy archive. |
| Can pairing be recovered after archive access? | Yes: official DSen2 split list and notebook map same scene/patch key across cloudy and clear modality folders; verify the TIFFs themselves after extraction. |
| Transfer needed for these exact three cross-season pairs? | 201,149,968,192 bytes (201.15 GB), excluding extraction space. |
| Recommendation | Do not acquire the full archives for this small evaluation subset. Request a sample-level release or use an independently documented dataset with genuinely small paired access. |

No archive content was saved or extracted. No local samples, model code, checkpoints or predictions were changed. No Hugging Face requests were repeated. This assessment does not change the Phase F result: zero new image pairs have been acquired.

## References

- [Official MediaTUM SEN12MS-CR record 1554803](https://mediatum.ub.tum.de/1554803)
- [SEN12MS-CR dataset page and official terminal access instructions](https://patricktum.github.io/cloud_removal/sen12mscr/)
- [Original DSen2-CR unpacking notebook](https://github.com/ameraner/dsen2-cr/blob/main/Data/unpack_dataset.ipynb)
- [Original DSen2-CR README](https://github.com/ameraner/dsen2-cr/blob/main/README.md)
- [SEN12MS-CR-TS official download script, containing the SEN12MS-CR archive list](https://github.com/PatrickTUM/SEN12MS-CR-TS/blob/master/util/dl_data.sh)
- [Ebel et al. (2020), SEN12MS-CR paper and CC BY 4.0 statement](https://elib.dlr.de/138015/1/09211498.pdf)
- [Creative Commons Attribution 4.0 license](https://creativecommons.org/licenses/by/4.0/)
