# SEN12MS-CR p100 Data Recovery Notes

Investigation date: 2026-12-05

## Requested sample

- Dataset: SEN12MS-CR
- Season: spring
- Scene: 1
- Patch: `p100`
- Existing cloud-free reference filename: `ROIs1158_spring_s2_1_p100.tif`
- Existing archive member: `ROIs1158_spring_s2/s2_1/ROIs1158_spring_s2_1_p100.tif`
- Existing reference verification: 13 bands, 256 × 256, `uint16`, EPSG:32737, 10 m affine transform; all pixel values match `target.npy` exactly after changing `[H,W,C]` to `[C,H,W]`.
- Existing reference band descriptions: absent (`None` for all bands).

## Sources checked

| Source | URL / exact file | License information | Finding |
|---|---|---|---|
| Official MediaTUM release | [Record 1554803](https://mediatum.ub.tum.de/1554803). The separate cloudy spring archive is `ROIs1158_spring_s2_cloudy.tar.gz`; the DSen2-CR notebook's direct endpoint is `https://dataserv.ub.tum.de/s/m1554803/download?path=%2F&files=ROIs1158_spring_s2_cloudy.tar.gz`. | SEN12MS-CR is identified as CC BY 4.0 in its publication. The dataset page documents shared FTP credentials; no private credential was used. | The official release separates cloudy S2 from cloud-free S2. This project has the cloud-free archive (truncated, but p100 is readable) and not the cloudy archive. The expected cloudy member is likely `ROIs1158_spring_s2_cloudy/s2_cloudy/ROIs1158_spring_s2_cloudy_1_p100.tif`; this member path is inferred from the unpacking notebook's rename logic and has not been verified inside an archive. No multi-gigabyte archive was downloaded. |
| Original DSen2-CR unpacking notebook | [Data/unpack_dataset.ipynb](https://github.com/ameraner/dsen2-cr/blob/main/Data/unpack_dataset.ipynb) | Repository code is GPL-3.0; the dataset retains its own CC BY 4.0 terms. | Explicitly downloads distinct `_s2_cloudy.tar.gz` and `_s2.tar.gz` archives and renames cloudy and clear files to the same ROI/patch identifier. This establishes the official archive naming convention, not the contents of the missing local cloudy file. |
| Hugging Face mirror | [Hermanni/sen12mscr spring/scene_1.parquet](https://huggingface.co/datasets/Hermanni/sen12mscr/blob/main/spring/scene_1.parquet) | Dataset card states CC BY 4.0. | The mirror is Parquet and has columns including `season`, `scene`, `patch`, and binary cloudy/target arrays. `spring/scene_1.parquet` is 2.52 GB. It is a plausible route to the exact array row without downloading the entire dataset, but no row was extracted or matched. The dataset-viewer filter API was attempted; this environment could not resolve `datasets-server.huggingface.co`, and the web API endpoint was inaccessible. The file was not downloaded. |
| Zenodo cloud-coverage dataset, DOI 10.5281/zenodo.17114706 | [Record](https://zenodo.org/records/17114706); [cloud_coverage.csv](https://zenodo.org/records/17114706/files/cloud_coverage.csv?download=1); bundled `Data.zip` is 15.4 GB. | Record states Creative Commons Attribution 4.0 International. | The CSV columns are `Season, Clear Image, Cloudy Image, Cloud Coverage`; it contains a scalar cloud percentage, not a per-pixel mask. Searches of the CSV for `p100` and the exact clear/cloudy p100 names returned no match. Neither the CSV nor the 15.4 GB archive was downloaded to the project. |

## Recovery outcome

- Matching cloudy p100 GeoTIFF: **not recovered**.
- Matching pixel cloud mask: **not recovered**. The Zenodo record provides cloud percentages, not pixel masks.
- Geospatial reference: the actual cloud-free p100 TIFF is locally available and verified against `target.npy`; it provides a reference grid but does not supply the missing cloudy raster or a mask.
- No downloaded imagery or annotation files were added. Dataset files, archives, Parquet files, generated outputs, and model weights are excluded by `.gitignore`.

## Next safe recovery attempt

Use the Hugging Face row filter to select `season=spring`, `scene=1`, and
`patch=p100` from `spring/scene_1.parquet`, then verify the returned cloudy
array byte-for-byte against `cloudy.npy`. If that row-filter service remains
unavailable, retrieve the official cloudy archive only when an environment
with network access can stream/extract its single matching member. Verify the
TIFF's dimensions, 13 bands, CRS, affine transform, pixel values, and identity
against the known scene/patch before using it. Do not derive a mask from the
cloud-percentage label.
