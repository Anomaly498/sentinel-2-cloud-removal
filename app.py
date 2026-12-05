"""Minimal Streamlit entry point; visual design is intentionally deferred."""

from pathlib import Path

import streamlit as st

from src.inference.dsen2_cr_adapter import DEFAULT_DSEN2_CR_CHECKPOINT
from src.preprocessing.dsen2_cr_input import DSEN2_CR_BAND_ORDER


st.set_page_config(page_title="Sentinel-2 Cloud Removal")
st.title("Sentinel-2 Cloud Removal")
st.write(
    "Research application foundation for reconstructing cloudy Sentinel-2 imagery "
    "with the pretrained DSen2-CR no-SAR model."
)

st.header("Input files")
st.write(
    "The current geospatial pipeline accepts 13 separate single-band GeoTIFFs, "
    "one per band in the exact order below, a reference raster defining the "
    "target CRS and grid, and a trustworthy cloud-mask GeoTIFF. A multiband "
    "GeoTIFF adapter is not implemented."
)
st.code(", ".join(DSEN2_CR_BAND_ORDER))
st.caption("Upload the files in the displayed order; filenames are not used to silently reorder channels.")
st.file_uploader("Select 13 ordered single-band optical GeoTIFFs", type=["tif", "tiff"], accept_multiple_files=True)
st.file_uploader("Select reference raster", type=["tif", "tiff"], key="reference")
st.file_uploader("Select cloud-mask raster (required by current pipeline)", type=["tif", "tiff"], key="mask")
st.caption(
    "The mask uses configured source labels and nodata policy. The application "
    "does not create a mask or infer missing geospatial metadata."
)

checkpoint = Path(DEFAULT_DSEN2_CR_CHECKPOINT)
st.subheader("Model status")
st.write("Pretrained no-SAR checkpoint:", "available" if checkpoint.is_file() else "not found")
st.caption(str(checkpoint))

st.header("Reconstruction results")
st.info("Upload validation, reconstruction, export, and evaluation results will appear here.")
