"""Streamlit app for cloud segmentation and satellite image removal."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import rasterio
import streamlit as st
import torch
from rasterio.crs import CRS
from rasterio.io import MemoryFile

from src.evaluation import compute_reconstruction_metrics
from src.segmentation import (
    CLASS_NAMES,
    MODEL_ID,
    SENTINEL2_MODEL_ID,
    load_pretrained_cloud_model,
    load_pretrained_sentinel2_model,
    otsu_threshold,
    predict_cloud_classes,
    predict_sentinel2_classes,
)


MAX_PIXELS = 4_000_000
DSEN2_CHECKPOINT = Path(__file__).resolve().parent / "checkpoints" / "model_noSARcarl.hdf5"
DSEN2_CHECKPOINT_URL = "https://drive.google.com/uc?export=download&id=1VHZa5-lX68mA2FbHeCiQsUq13oECw9DA"
SENTINEL2_BAND_ORDER = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12")
CLASS_COLORS = ["#152c3b", "#f6c344", "#f0844a", "#9d7bf2"]

st.set_page_config(page_title="Satellite Cloud Removal", page_icon="🛰️", layout="wide")
st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
      :root { --ink: #edf4ed; --muted: #98a89f; --line: #26352e; --panel: #101914; --accent: #b9e769; }
      html, body, [class*="css"], [data-testid="stMarkdownContainer"], button, input, textarea, label {
        font-family: 'Inter', ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
      }
      .stApp { background: radial-gradient(ellipse at 75% -15%, #263e301f, transparent 48%), #080e0b; }
      [data-testid="stMainBlockContainer"] { max-width: 1480px; padding-top: 2.5rem; padding-bottom: 4rem; }
      [data-testid="stSidebar"] { background: #0c1410; border-right: 1px solid #1d2a23; }
      [data-testid="stSidebar"] > div:first-child { padding-top: 1.4rem; }
      [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: var(--muted); }
      [data-testid="stSidebar"] [data-testid="stFileUploader"] section { background: #101a14; border-color: #2a3a30; }
      [data-testid="stFileUploader"] section { border-radius: 12px; }
      [data-testid="stSelectbox"] [data-baseweb="select"] > div,
      [data-testid="stTextInput"] input { background: #101914; border-color: #2b3b31; border-radius: 10px; }
      [data-testid="stRadio"] label { color: #d5e1d8; }
      [data-testid="stMetric"] { background: linear-gradient(145deg, #121d16, #0e1611); border: 1px solid var(--line); border-radius: 13px; padding: 17px 18px; }
      [data-testid="stMetricLabel"] { color: #a6b7ac; }
      [data-testid="stMetricValue"] { color: var(--ink); font-weight: 600; letter-spacing: -.035em; }
      [data-testid="stImage"] { overflow: hidden; border-radius: 11px; }
      [data-testid="stVerticalBlockBorderWrapper"] { border-color: var(--line); border-radius: 15px; background: #0d1511; }
      h1, h2, h3 { letter-spacing: -.04em; }
      h1 { font-size: clamp(2rem, 3vw, 2.8rem) !important; }
      h2, h3 { color: #e9f0e9; }
      [data-testid="stSubheader"] { margin-top: 1.8rem; }
      .dashboard-brand { display:flex; align-items:center; gap:10px; padding:5px 2px 21px; color:#edf4ed; font-weight:600; font-size:17px; letter-spacing:-.04em; }
      .dashboard-brand-mark { display:grid; place-items:center; width:31px; height:31px; border:1px solid #607b48; border-radius:10px; color:var(--accent); background:#19251a; font-size:16px; }
      .dashboard-brand small { color:#8f9e94; font-size:10px; font-weight:500; letter-spacing:.14em; text-transform:uppercase; margin-left:auto; }
      .dashboard-kicker { color:#a9cc76; font-size:11px; font-weight:600; letter-spacing:.16em; text-transform:uppercase; margin-bottom:9px; }
      .dashboard-state { flex:none; display:flex; align-items:center; gap:8px; border:1px solid #314532; background:#111c14; border-radius:999px; padding:8px 12px; color:#c8e6a6; font-size:11px; font-weight:600; letter-spacing:.08em; }
      .dashboard-state-wrap { display:flex; justify-content:flex-end; margin:0 0 13px; }
      .dashboard-state i { width:7px; height:7px; border-radius:50%; background:#b9e769; box-shadow:0 0 12px #b9e76966; }
      .empty-state { border:1px solid #2a3930; border-radius:18px; background:linear-gradient(145deg,#111b15,#0c1410); padding:clamp(28px,5vw,64px); margin-top:12px; }
      .empty-state .empty-icon { display:grid; place-items:center; width:52px; height:52px; border-radius:16px; border:1px solid #435a39; background:#18251a; font-size:24px; margin-bottom:22px; }
      .empty-state h2 { margin:0; font-size:25px; letter-spacing:-.04em; }
      .empty-state p { max-width:610px; margin:10px 0 0; color:#9aa99f; line-height:1.7; }
      .empty-steps { display:grid; grid-template-columns:repeat(3,1fr); gap:12px; margin-top:31px; }
      .empty-step { border-top:1px solid #2a3930; padding-top:13px; color:#91a197; font-size:12px; line-height:1.6; }
      .empty-step b { display:block; color:#dce8df; font-size:13px; font-weight:500; margin-bottom:4px; }
      .section-label { margin:23px 0 12px; color:#a6c67a; font-size:11px; font-weight:600; letter-spacing:.13em; text-transform:uppercase; }
      .eval-header-row { display:flex; align-items:baseline; justify-content:space-between; margin:28px 0 10px; }
      .eval-title { font-size:clamp(1.6rem, 2.4vw, 2.15rem); font-weight:600; letter-spacing:-.04em; color:#edf4ed; margin:0; }
      .eval-card { border-radius:16px; padding:18px 20px; min-height:152px; display:flex; flex-direction:column; justify-content:space-between; }
      .eval-card-accent { background:#b9e769; color:#0c1410; border:1px solid #c9ef84; }
      .eval-card-dark { background:linear-gradient(145deg,#121d16,#0d1510); color:#edf4ed; border:1px solid #26352e; }
      .eval-card-psnr { background:radial-gradient(ellipse at 65% 40%, #24382455, #0d1510 75%); color:#edf4ed; border:1px solid #354b35; }
      .eval-card-head { display:flex; justify-content:space-between; align-items:center; font-size:13px; font-weight:600; }
      .eval-card-dir { font-size:11px; font-weight:500; opacity:.72; }
      .eval-card-val { font-size:clamp(1.65rem, 2.5vw, 2.25rem); font-weight:600; letter-spacing:-.04em; margin:16px 0; }
      .eval-card-foot { font-size:12px; opacity:.75; }
      .eval-badge-temporal { display:inline-block; padding:4px 10px; border-radius:999px; border:1px solid #594b22; background:#231d0e; color:#f2cf66; font-size:11px; font-weight:500; margin-bottom:10px; }
      .eval-badge-gt { display:inline-block; padding:4px 10px; border-radius:999px; border:1px solid #2f4d36; background:#102216; color:#9de09d; font-size:11px; font-weight:500; margin-bottom:10px; }
      @media (max-width: 760px) { .empty-steps { grid-template-columns:1fr; } .dashboard-state-wrap { justify-content:flex-start; } }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def cached_rgb_cloud_model():
    """Keep the pretrained RGB CLIPSeg model in memory across reruns."""
    return load_pretrained_cloud_model()


@st.cache_resource(show_spinner=False)
def cached_sentinel2_model():
    """Keep the pretrained 13-band CloudSEN12+ model in memory across reruns."""
    return load_pretrained_sentinel2_model()


@st.cache_resource(show_spinner=False)
def cached_dsen2_model():
    """Load the pretrained DSen2-CR no-SAR reconstruction network."""
    from src.models.dsen2_cr import DSen2CR, load_dsen2_cr_hdf5_weights

    if not DSEN2_CHECKPOINT.is_file():
        DSEN2_CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
        try:
            urlretrieve(DSEN2_CHECKPOINT_URL, DSEN2_CHECKPOINT)
            with DSEN2_CHECKPOINT.open("rb") as checkpoint_file:
                if checkpoint_file.read(8) != b"\x89HDF\r\n\x1a\n":
                    raise ValueError("The downloaded file is not an HDF5 model checkpoint.")
        except Exception:
            DSEN2_CHECKPOINT.unlink(missing_ok=True)
            raise
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    model = DSen2CR().to(device)
    load_dsen2_cr_hdf5_weights(model, DSEN2_CHECKPOINT)
    model.eval()
    return model


def reconstruct_cloud_regions(image: np.ndarray, valid: np.ndarray, classes: np.ndarray, profile: dict):
    """Run pretrained DSen2-CR on 13 optical bands and restore only masked pixels."""
    band_p99 = [float(np.percentile(image[band, valid], 99)) for band in range(image.shape[0])]
    reflectance_scale = 10_000.0 if float(np.median(band_p99)) <= 1.5 else 1.0
    if image.shape[0] != len(SENTINEL2_BAND_ORDER):
        raise ValueError("DSen2-CR reconstruction requires all 13 Sentinel-2 optical bands.")
    target_cloud = valid & (classes > 0)
    output = image.copy()
    if not np.any(target_cloud):
        return output, target_cloud, reflectance_scale

    normalized_input = image.astype(np.float32, copy=True)
    normalized_input[:, ~valid] = 0.0
    normalized_input *= reflectance_scale
    np.clip(normalized_input, 0.0, 10000.0, out=normalized_input)
    normalized_input /= 2000.0

    model = cached_dsen2_model()
    device = next(model.parameters()).device
    height, width = normalized_input.shape[1:]
    patch_height = patch_width = 128
    stride = 64
    padded_height = max(patch_height, height + ((patch_height - height) % stride))
    padded_width = max(patch_width, width + ((patch_width - width) % stride))
    axis_y = np.hanning(patch_height + 2)[1:-1].astype(np.float32)
    axis_x = np.hanning(patch_width + 2)[1:-1].astype(np.float32)
    window = np.maximum(np.outer(axis_y, axis_x), 0.05).astype(np.float32)
    totals = np.zeros((13, height, width), dtype=np.float32)
    weights = np.zeros((height, width), dtype=np.float32)
    batch_size = 4
    was_training = model.training
    model.eval()

    def infer_batch(pending_patches: list[tuple[np.ndarray, tuple[int, int, int, int]]]) -> None:
        if not pending_patches:
            return
        batch = np.stack([patch for patch, _ in pending_patches])
        tensor = torch.from_numpy(np.ascontiguousarray(batch)).to(device)
        prediction = model(tensor)
        expected_shape = (len(pending_patches), 13, patch_height, patch_width)
        if tuple(prediction.shape) != expected_shape:
            raise ValueError(f"DSen2-CR returned unexpected shape {tuple(prediction.shape)}")
        if not torch.isfinite(prediction).all():
            raise ValueError("DSen2-CR returned non-finite values")
        patch_outputs = prediction.detach().cpu().numpy()
        for patch_output, (_, (row, column, valid_height, valid_width)) in zip(
            patch_outputs, pending_patches, strict=True
        ):
            local_weight = window[:valid_height, :valid_width]
            target = (slice(row, row + valid_height), slice(column, column + valid_width))
            totals[(slice(None), *target)] += patch_output[:, :valid_height, :valid_width] * local_weight
            weights[target] += local_weight

    try:
        with torch.inference_mode():
            pending_patches: list[tuple[np.ndarray, tuple[int, int, int, int]]] = []
            for row in range(0, padded_height - patch_height + 1, stride):
                valid_height = max(0, min(patch_height, height - row))
                if valid_height == 0:
                    continue
                for column in range(0, padded_width - patch_width + 1, stride):
                    valid_width = max(0, min(patch_width, width - column))
                    if valid_width == 0:
                        continue
                    if not np.any(target_cloud[row : row + valid_height, column : column + valid_width]):
                        continue
                    patch = normalized_input[
                        :, row : row + valid_height, column : column + valid_width
                    ]
                    padding = ((0, 0), (0, patch_height - valid_height), (0, patch_width - valid_width))
                    patch = np.pad(patch, padding, mode="edge")
                    pending_patches.append((patch, (row, column, valid_height, valid_width)))
                    if len(pending_patches) == batch_size:
                        infer_batch(pending_patches)
                        pending_patches.clear()
            infer_batch(pending_patches)
    finally:
        model.train(was_training)

    normalized_reconstruction = totals / weights[np.newaxis, ...]
    masked_predictions = normalized_reconstruction[:, target_cloud].reshape(13, 1, -1)
    restored_cloud = np.clip(
        masked_predictions.astype(np.float32, copy=False) * np.float32(2000.0),
        0.0,
        10000.0,
    )[:, 0, :] / reflectance_scale
    output[:, target_cloud] = restored_cloud
    return output, target_cloud, reflectance_scale


def read_uploaded_raster(uploaded) -> tuple[np.ndarray, np.ndarray, dict, dict]:
    """Read one, RGB, or canonical 13-band GeoTIFF and retain its grid."""
    with MemoryFile(uploaded.getvalue()) as memory_file:
        with memory_file.open() as dataset:
            if dataset.count not in (1, 3, 13):
                raise ValueError("Upload a one-band image, a three-band RGB image, or a 13-band Sentinel-2 L1C image.")
            if dataset.width * dataset.height > MAX_PIXELS:
                raise ValueError(f"This raster exceeds the {MAX_PIXELS:,}-pixel app limit.")
            values = dataset.read().astype(np.float32, copy=False)
            valid = np.all(dataset.read_masks() > 0, axis=0) & np.all(np.isfinite(values), axis=0)
            if not np.any(valid):
                raise ValueError("The raster contains no valid pixels.")
            profile = dataset.profile.copy()
            descriptions = tuple(dataset.descriptions)
            details = {
                "width": dataset.width,
                "height": dataset.height,
                "bands": dataset.count,
                "crs": dataset.crs.to_string() if dataset.crs else "Not set",
                "resolution": dataset.res,
                "transform": dataset.transform,
                "descriptions": descriptions,
                "band_order_verified": False,
            }

    if values.shape[0] == 13:
        normalized_names = tuple((name or "").strip().upper().replace(" ", "") for name in details["descriptions"])
        if set(normalized_names) == set(SENTINEL2_BAND_ORDER) and len(set(normalized_names)) == 13:
            reorder = [normalized_names.index(name) for name in SENTINEL2_BAND_ORDER]
            values = values[reorder]
            details["band_order_verified"] = True
        else:
            details["band_order_verified"] = False
        details["descriptions"] = SENTINEL2_BAND_ORDER
    return values, valid, profile, details


def matching_grids(first: dict, second: dict) -> bool:
    """Require exact alignment for temporal or reference-mask comparisons."""
    return all(first[key] == second[key] for key in ("width", "height", "crs", "transform"))


def make_mask_geotiff(mask: np.ndarray, valid: np.ndarray, profile: dict, description: str) -> bytes:
    """Serialize a categorical mask to GeoTIFF on the source grid."""
    output = np.full(mask.shape, 255, dtype=np.uint8)
    output[valid] = mask[valid]
    output_profile = profile.copy()
    output_profile.update(driver="GTiff", count=1, dtype="uint8", nodata=255, compress="deflate", predictor=2)
    with MemoryFile() as memory_file:
        with memory_file.open(**output_profile) as dataset:
            dataset.write(output, 1)
            dataset.set_band_description(1, description)
        return memory_file.read()


def make_composite_geotiff(
    image: np.ndarray,
    profile: dict,
    descriptions: tuple[str, ...],
    processing: str,
) -> bytes:
    """Serialize a cloud-removed image with its source grid metadata."""
    output_profile = profile.copy()
    output_profile.update(driver="GTiff", count=image.shape[0], dtype="float32", compress="deflate", predictor=3)
    with MemoryFile() as memory_file:
        with memory_file.open(**output_profile) as dataset:
            dataset.write(image.astype(np.float32, copy=False))
            for index, description in enumerate(descriptions, start=1):
                dataset.set_band_description(index, description or f"Band {index}")
            dataset.update_tags(
                processing=processing,
            )
        return memory_file.read()


def downsample(array: np.ndarray, max_side: int = 1200) -> np.ndarray:
    """Downsample previews while preserving channel-first image arrays."""
    if array.ndim == 3 and array.shape[-1] in (3, 4):
        height, width = array.shape[:2]
        step = max(1, int(np.ceil(max(height, width) / max_side)))
        return array[::step, ::step, :]
    height, width = array.shape[-2:]
    step = max(1, int(np.ceil(max(height, width) / max_side)))
    return array[..., ::step, ::step]


def display_class_colors(classes: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Convert class indices into an RGB preview with invalid pixels darkened."""
    palette = np.array(
        [[int(color[index : index + 2], 16) for index in (1, 3, 5)] for color in CLASS_COLORS],
        dtype=np.uint8,
    )
    rgb = palette[np.clip(classes, 0, len(palette) - 1)]
    rgb[~valid] = (20, 24, 30)
    return rgb


def display_rgb(values: np.ndarray, limits: tuple[tuple[float, float], ...] | None = None):
    """Build a contrast-stretched RGB preview from one, three, or 13 bands."""
    if values.shape[0] == 1:
        channels = np.repeat(values, 3, axis=0)
    elif values.shape[0] == 3:
        channels = values
    else:
        # Canonical band order: B04 red, B03 green, B02 blue.
        channels = values[[3, 2, 1]]
    output = np.zeros_like(channels, dtype=np.float32)
    calculated_limits = []
    for index, channel in enumerate(channels):
        if limits is None:
            low, high = np.percentile(channel[np.isfinite(channel)], [2, 98])
            calculated_limits.append((float(low), float(high)))
        else:
            low, high = limits[index]
        output[index] = np.clip((channel - low) / max(float(high - low), 1e-6), 0, 1)
    return output.transpose(1, 2, 0), tuple(calculated_limits) if limits is None else limits


def segment_scene(image: np.ndarray, valid: np.ndarray, band_count: int):
    """Select the pretrained cloud model matching the uploaded band layout."""
    if band_count == 13:
        return predict_sentinel2_classes(image, valid, cached_sentinel2_model()), SENTINEL2_MODEL_ID
    processor, model, torch, device = cached_rgb_cloud_model()
    rgb_input = image[0] if band_count == 1 else image
    classes = predict_cloud_classes(rgb_input, valid, processor, model, torch, device)
    return classes, MODEL_ID


def confusion_metrics(predicted: np.ndarray, reference: np.ndarray, valid: np.ndarray) -> dict[str, float]:
    """Calculate multiclass and binary cloud-mask scores against labels."""
    evaluated = valid & np.isin(reference, (0, 1, 2, 3)) & np.isin(predicted, (0, 1, 2, 3))
    if not np.any(evaluated):
        raise ValueError("The reference mask has no valid labels overlapping the prediction.")
    y_true = reference[evaluated].astype(np.uint8)
    y_pred = predicted[evaluated].astype(np.uint8)
    matrix = np.bincount(y_true * 4 + y_pred, minlength=16).reshape(4, 4)
    diagonal = np.diag(matrix).astype(np.float64)
    unions = matrix.sum(axis=0) + matrix.sum(axis=1) - diagonal
    present = unions > 0
    multiclass_iou = float(np.mean(diagonal[present] / unions[present]))
    multiclass_accuracy = float(diagonal.sum() / matrix.sum())
    truth_cloud = y_true > 0
    pred_cloud = y_pred > 0
    true_positive = int(np.sum(truth_cloud & pred_cloud))
    false_positive = int(np.sum(~truth_cloud & pred_cloud))
    false_negative = int(np.sum(truth_cloud & ~pred_cloud))
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    return {
        "accuracy": multiclass_accuracy,
        "mean_iou": multiclass_iou,
        "cloud_precision": precision,
        "cloud_recall": recall,
        "cloud_f1": 2 * precision * recall / max(precision + recall, 1e-12),
        "cloud_iou": true_positive / max(true_positive + false_positive + false_negative, 1),
    }


def cloud_area_km2(mask: np.ndarray, valid: np.ndarray, profile: dict) -> float | None:
    """Return projected cloud area in km² when the CRS units are metric."""
    crs_value = profile.get("crs")
    if not crs_value:
        return None
    crs = CRS.from_user_input(crs_value)
    if crs.is_geographic:
        return None
    try:
        _, meters_per_unit = crs.linear_units_factor
    except (AttributeError, TypeError, ValueError):
        return None
    if not np.isfinite(meters_per_unit) or meters_per_unit <= 0:
        return None
    transform = profile["transform"]
    pixel_area_m2 = abs(transform.a * transform.e - transform.b * transform.d) * meters_per_unit**2
    return float(np.count_nonzero((mask > 0) & valid) * pixel_area_m2 / 1_000_000)


def render_evaluation_dashboard(
    dsen2_reconstruction: np.ndarray | None,
    valid: np.ndarray | None,
    classes: np.ndarray | None,
    details: dict | None,
) -> None:
    """Render the Quality, measured. reconstruction evaluation dashboard."""
    st.markdown('<div class="section-label">Reconstruction evaluation</div>', unsafe_allow_html=True)
    header_left, header_right = st.columns([3, 2])
    with header_left:
        st.markdown('<h2 class="eval-title">Quality, measured.</h2>', unsafe_allow_html=True)
    with header_right:
        eval_reference_file = st.file_uploader(
            "Add a reference · 13-band GeoTIFF (↗)",
            type=["tif", "tiff"],
            key="eval_reference_scene",
        )

    toggle_col, region_caption_col = st.columns([2, 3])
    with toggle_col:
        scope_label = st.radio(
            "Evaluation scope",
            ["Whole image", "Cloud region"],
            horizontal=True,
            label_visibility="collapsed",
            key="eval_scope_toggle",
        )
    scope = "whole_image" if scope_label == "Whole image" else "cloud_region"
    cards_container = st.container()

    with st.expander("Evaluation settings", expanded=False):
        unit_choice = st.selectbox(
            "Reflectance units",
            ["Reflectance (0–1)", "L1C scaled (0–10,000)", "Raw input units"],
            key="eval_unit_choice",
        )
        unit_mode_map = {
            "Reflectance (0–1)": "auto_0_1",
            "L1C scaled (0–10,000)": "native_0_10000",
            "Raw input units": "raw",
        }
        unit_mode = unit_mode_map[unit_choice]
        is_temporal_ref = st.checkbox(
            "Reference is from a different date (temporal reference)",
            value=True,
            key="eval_is_temporal_ref",
        )
        exclude_ref_clouds = st.checkbox(
            "Exclude cloudy pixels detected in reference scene",
            value=True,
            key="eval_exclude_ref_clouds",
        )
        mask_source = st.radio(
            "Cloud-region mask source",
            ["Expert cloud mask (if uploaded), else predicted mask", "Require expert cloud mask"],
            key="eval_mask_source",
        )

    ctrl_status_col, ctrl_mask_col, ctrl_btn_col = st.columns([3, 2, 1.3])
    with ctrl_mask_col:
        eval_mask_file = st.file_uploader(
            "Add mask + (expert cloud mask GeoTIFF)",
            type=["tif", "tiff"],
            key="eval_expert_mask_file",
        )

    validation_error: str | None = None
    ref_image = None
    ref_valid = None
    target_cloud_mask: np.ndarray | None = None
    mask_status_text = "No validated cloud mask"

    if dsen2_reconstruction is None or details is None or details["bands"] != 13:
        validation_error = "Upload and reconstruct a 13-band cloudy Sentinel-2 scene first."
    else:
        # Determine cloud mask for Cloud region mode
        if eval_mask_file is not None:
            try:
                exp_mask, exp_valid, _, exp_details = read_uploaded_raster(eval_mask_file)
                if exp_details["bands"] != 1 or not matching_grids(details, exp_details):
                    validation_error = "Expert cloud mask must be a single-band GeoTIFF matching scene dimensions, CRS, and transform."
                else:
                    raw_labels = exp_mask[0]
                    valid_labels = exp_valid & np.isin(raw_labels, (0, 1, 2, 3))
                    if not np.any(valid_labels):
                        validation_error = "Expert cloud mask has no valid labels in {0, 1, 2, 3}."
                    else:
                        target_cloud_mask = valid_labels & (raw_labels > 0)
                        mask_status_text = f"Expert cloud mask · {int(target_cloud_mask.sum()):,} cloud px"
            except Exception as exc:
                validation_error = f"Expert cloud mask error: {exc}"
        elif mask_source == "Require expert cloud mask":
            mask_status_text = "No validated cloud mask (expert mask required)"
            if scope == "cloud_region":
                validation_error = "Upload a validated expert cloud mask for Cloud-region evaluation."
        else:
            target_cloud_mask = valid & (classes > 0)
            mask_status_text = f"Predicted cloud mask · {int(target_cloud_mask.sum()):,} cloud px"

        # Validate reference scene if provided
        if validation_error is None and eval_reference_file is None:
            validation_error = "Add a 13-band reference GeoTIFF on the same grid to evaluate."
        elif validation_error is None and eval_reference_file is not None:
            try:
                ref_image, ref_valid, _, ref_details = read_uploaded_raster(eval_reference_file)
                if ref_details["bands"] != 13 or not matching_grids(details, ref_details):
                    validation_error = (
                        "Reference scene must be a 13-band GeoTIFF with identical dimensions, CRS, and affine transform."
                    )
                else:
                    shared_valid = valid & ref_valid
                    if not np.any(shared_valid):
                        validation_error = "Reference scene has zero valid-pixel overlap with the target scene."
            except Exception as exc:
                validation_error = f"Reference scene error: {exc}"

    with region_caption_col:
        st.markdown(
            f'<div style="text-align:right;color:#98a89f;font-size:12px;padding-top:6px;">'
            f'{"All shared valid pixels" if scope == "whole_image" else mask_status_text}</div>',
            unsafe_allow_html=True,
        )

    can_evaluate = validation_error is None and ref_image is not None
    with ctrl_btn_col:
        st.write("")
        evaluate_clicked = st.button(
            "Evaluate scene ✓",
            type="primary" if can_evaluate else "secondary",
            disabled=not can_evaluate,
            key="eval_scene_button",
            use_container_width=True,
        )

    if evaluate_clicked and can_evaluate:
        try:
            shared_eval_mask = valid & ref_valid
            if exclude_ref_clouds:
                with st.spinner("Checking reference scene for residual clouds…"):
                    ref_classes, _ = segment_scene(ref_image, ref_valid, 13)
                shared_eval_mask &= ref_classes == 0
                if not np.any(shared_eval_mask):
                    raise ValueError("No clear shared valid pixels remain after excluding reference clouds.")

            results_by_scope = {}
            results_by_scope["whole_image"] = compute_reconstruction_metrics(
                dsen2_reconstruction,
                ref_image,
                shared_eval_mask,
                details["descriptions"],
                scope="whole_image",
                unit_mode=unit_mode,
            )
            if target_cloud_mask is not None and np.any(shared_eval_mask & target_cloud_mask):
                results_by_scope["cloud_region"] = compute_reconstruction_metrics(
                    dsen2_reconstruction,
                    ref_image,
                    shared_eval_mask,
                    details["descriptions"],
                    scope="cloud_region",
                    cloud_mask=target_cloud_mask,
                    unit_mode=unit_mode,
                )
            st.session_state["eval_results_by_scope"] = results_by_scope
            st.session_state["eval_meta"] = {
                "is_temporal": is_temporal_ref,
                "exclude_ref_clouds": exclude_ref_clouds,
                "mask_status": mask_status_text,
            }
            st.session_state.pop("eval_runtime_error", None)
        except Exception as exc:
            st.session_state.pop("eval_results_by_scope", None)
            st.session_state["eval_runtime_error"] = str(exc)

    eval_runtime_error = st.session_state.get("eval_runtime_error")
    results_by_scope = st.session_state.get("eval_results_by_scope")
    active_result = results_by_scope.get(scope) if isinstance(results_by_scope, dict) else None
    eval_meta = st.session_state.get("eval_meta", {})

    with cards_container:
        if active_result is not None:
            if eval_meta.get("is_temporal", is_temporal_ref):
                st.markdown(
                    '<span class="eval-badge-temporal">Temporal-reference evaluation (different date) · not ground-truth accuracy</span>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<span class="eval-badge-gt">Same-date reference evaluation</span>',
                    unsafe_allow_html=True,
                )

        mae_str = f"{active_result.mae:.4f}" if active_result is not None else "—"
        rmse_str = f"{active_result.rmse:.4f}" if active_result is not None else "—"
        if active_result is None:
            psnr_str = "—"
        elif np.isinf(active_result.psnr):
            psnr_str = "∞ dB"
        else:
            psnr_str = f"{active_result.psnr:.2f} dB"

        card_cols = st.columns(3, gap="medium")
        card_cols[0].markdown(
            f'<div class="eval-card eval-card-accent">'
            f'<div class="eval-card-head"><span>MAE</span><span class="eval-card-dir">Lower is better ↘</span></div>'
            f'<div class="eval-card-val">{mae_str}</div>'
            f'<div class="eval-card-foot">Mean absolute error</div></div>',
            unsafe_allow_html=True,
        )
        card_cols[1].markdown(
            f'<div class="eval-card eval-card-dark">'
            f'<div class="eval-card-head"><span>RMSE</span><span class="eval-card-dir">Lower is better ↘</span></div>'
            f'<div class="eval-card-val">{rmse_str}</div>'
            f'<div class="eval-card-foot">Root mean squared error</div></div>',
            unsafe_allow_html=True,
        )
        card_cols[2].markdown(
            f'<div class="eval-card eval-card-psnr">'
            f'<div class="eval-card-head"><span>PSNR</span><span class="eval-card-dir">Higher is better ↗</span></div>'
            f'<div class="eval-card-val">{psnr_str}</div>'
            f'<div class="eval-card-foot">Peak signal-to-noise ratio</div></div>',
            unsafe_allow_html=True,
        )

    with ctrl_status_col:
        if eval_runtime_error:
            st.error(eval_runtime_error)
        elif validation_error:
            st.caption(f"{validation_error} · {mask_status_text}")
        elif active_result is not None:
            st.caption(
                f"Evaluated {active_result.pixel_count:,} valid shared pixels · "
                f"{active_result.unit_label} · {mask_status_text}"
            )
        elif results_by_scope and scope == "cloud_region" and "cloud_region" not in results_by_scope:
            st.warning("Cloud-region metrics unavailable: no valid shared pixels overlap the target cloud mask.")
        else:
            st.caption(f"Ready to evaluate DSen2-CR output · {mask_status_text}")

    expander_summary = (
        f"{scope_label} · {active_result.unit_label}"
        if active_result is not None
        else f"Awaiting results · {scope_label} · {unit_choice}"
    )
    with st.expander(f"13-band evaluation — {expander_summary}", expanded=False):
        if active_result is None:
            st.info("Click Evaluate scene ✓ with a valid 13-band reconstruction and reference to view per-band MAE, RMSE, and PSNR.")
        else:
            band_rows = [
                {
                    "Band": item.band,
                    "MAE": round(item.mae, 6),
                    "RMSE": round(item.rmse, 6),
                    "PSNR (dB)": "∞" if np.isinf(item.psnr) else round(item.psnr, 3),
                    "Valid pixels": item.pixel_count,
                }
                for item in active_result.per_band
            ]
            st.dataframe(band_rows, use_container_width=True, hide_index=True)


SAMPLE_DIR = Path(__file__).resolve().parent / "data" / "samples"
SAMPLE_IMAGES = {
    "13-band demo · cloudsen12_13band_example.tif": SAMPLE_DIR / "cloudsen12_13band_example.tif",
    "South America · mixed clouds · cloudsen12_l1c_south_america_mixed.tif": SAMPLE_DIR / "cloudsen12_l1c_south_america_mixed.tif",
}
with st.sidebar:
    st.markdown(
        '<div class="dashboard-brand"><span class="dashboard-brand-mark">✳</span>'
        'sentinel <small>cloud lab</small></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="section-label">Workspace inputs</div>', unsafe_allow_html=True)
    sample_choice = st.selectbox("Choose a sample image", ["Select a sample…", *SAMPLE_IMAGES])
    uploaded_source = st.file_uploader("Upload satellite image · GeoTIFF", type=["tif", "tiff"], key="source")
    source_file = uploaded_source
    if uploaded_source is None and sample_choice in SAMPLE_IMAGES:
        sample_path = SAMPLE_IMAGES[sample_choice]
        if sample_path.is_file():
            source_file = BytesIO(sample_path.read_bytes())
            st.caption(f"Selected sample: {sample_path.name}")
        else:
            st.error(f"The selected sample is missing: {sample_path.name}")

    st.markdown('<div class="section-label">Processing method</div>', unsafe_allow_html=True)
    method = st.radio(
        "Segmentation method",
        ["Pretrained segmentation", "Temporal bright-change · one band and two dates"],
        label_visibility="collapsed",
    )
    reference_file = None
    reference_scene_file = None
    if method.startswith("Temporal"):
        reference_file = st.file_uploader(
            "Earlier / baseline · aligned single-band GeoTIFF", type=["tif", "tiff"], key="reference"
        )
        st.caption("Positive change is a simple temporal baseline; seasonal or lighting changes can also be detected.")
    else:
        reference_scene_file = st.file_uploader(
            "Optional clear-date reference · same bands and grid",
            type=["tif", "tiff"],
            key="clear_reference",
        )
        st.caption("On 13-band inputs DSen2-CR reconstructs masked pixels. A clearer aligned date can supply observed replacements.")

    st.markdown('<div class="section-label">Accuracy check</div>', unsafe_allow_html=True)
    reference_mask_file = st.file_uploader(
        "Optional expert cloud mask · GeoTIFF", type=["tif", "tiff"], key="reference_mask"
    )
    st.caption("Mask labels: 0 clear · 1 thick · 2 thin · 3 shadow · 255 nodata.")

st.markdown(
    f'<div class="dashboard-state-wrap"><div class="dashboard-state"><i></i>'
    f'{"SCENE READY" if source_file is not None else "AWAITING SCENE"}</div></div>',
    unsafe_allow_html=True,
)
st.markdown('<div class="dashboard-kicker">SENTINEL-2 · CLOUD RECONSTRUCTION</div>', unsafe_allow_html=True)
st.title("Satellite cloud removal")
st.caption("Segment clouds. Inspect the mask. Preview the reconstruction.")
dsen2_reconstruction = None
eval_valid = None
eval_classes = None
eval_details = None

if source_file is None:
    st.markdown(
        '<div class="empty-state"><div class="empty-icon">🛰️</div><h2>Your workspace is ready</h2>'
        '<p>Choose one of the sample scenes or upload a GeoTIFF from the left panel. '
        'The dashboard will show the source, predicted cloud mask, and cloud-removed preview together.</p>'
        '<div class="empty-steps"><div class="empty-step"><b>01 · Choose imagery</b>Use a bundled sample or your own raster.</div>'
        '<div class="empty-step"><b>02 · Segment clouds</b>Review clear, thick cloud, thin cloud, and shadow classes.</div>'
        '<div class="empty-step"><b>03 · Inspect results</b>Compare previews, metrics, and export GeoTIFFs.</div></div></div>',
        unsafe_allow_html=True,
    )
else:
    try:
        image, valid, profile, details = read_uploaded_raster(source_file)
        st.caption(
            f"{details['width']:,} × {details['height']:,} pixels · {details['bands']} band(s) · "
            f"{details['crs']} · {details['resolution'][0]:g} × {details['resolution'][1]:g} CRS units per pixel"
        )
        if details["bands"] != 13:
            st.warning("This image uses the RGB CLIPSeg model. A single band is stretched to grayscale and repeated across RGB; that adaptation is experimental. Use 13-band Sentinel-2 L1C for the multispectral model.")
        if details["bands"] == 13 and not details["band_order_verified"]:
            st.warning("No recognizable band labels were found. This model assumes the uploaded bands follow canonical Sentinel-2 order.")

        classes = None
        threshold_label = None
        reference = None
        if method.startswith("Pretrained") and details["bands"] == 13:
            with st.spinner("Loading CloudSEN12+ 13-band model. The first run downloads its weights."):
                model = cached_sentinel2_model()
            with st.spinner("Segmenting the 13-band Sentinel-2 image…"):
                classes = predict_sentinel2_classes(image, valid, model)
            model_name = SENTINEL2_MODEL_ID
        elif method.startswith("Pretrained"):
            with st.spinner("Loading the CloudSEN12+ RGB model and segmenting the target…"):
                classes, model_name = segment_scene(image, valid, details["bands"])
        elif details["bands"] == 1 and reference_file is not None:
            reference, reference_valid, _, reference_details = read_uploaded_raster(reference_file)
            if reference_details["bands"] != 1 or not matching_grids(details, reference_details):
                st.error("Temporal comparison needs two single-band rasters with identical dimensions, CRS, and affine transform.")
                st.stop()
            valid &= reference_valid
            change = image[0].astype(np.float64) - reference[0].astype(np.float64)
            threshold = otsu_threshold(change, valid)
            classes = np.zeros(image.shape[1:], dtype=np.uint8)
            classes[valid & (change > max(0.0, threshold))] = 1
            threshold_label = "Positive change threshold"
            model_name = "Temporal Otsu baseline"
        else:
            st.caption("Temporal mode needs a single-band target and baseline. Pretrained segmentation supports 1, 3, or 13 bands.")
            st.stop()

        valid &= classes != 255
        eval_valid = valid
        eval_classes = classes
        eval_details = details
        binary_mask = ((classes > 0) & valid).astype(np.uint8)
        cloud_removed = None
        reconstructed_pixels = 0
        reference_filled_pixels = 0
        remaining_cloud_pixels = 0
        removal_method = None

        if method.startswith("Pretrained") and details["bands"] == 13:
            with st.spinner("Running DSen2-CR cloud reconstruction on the masked regions…"):
                cloud_removed, reconstructed_mask, reflectance_scale = reconstruct_cloud_regions(
                    image, valid, classes, profile
                )
            dsen2_reconstruction = cloud_removed.copy()
            reconstructed_pixels = int(reconstructed_mask.sum())
            removal_method = "DSen2-CR mask-guided reconstruction"
            if reflectance_scale != 1:
                st.caption("Input reflectance was scaled from 0–1 to 0–10,000 for DSen2-CR; output is returned to the input scale.")

        if method.startswith("Temporal"):
            cloud_removed = image.copy()
            changed_pixels = valid & (classes > 0)
            cloud_removed[:, changed_pixels] = reference[:, changed_pixels]
            reconstructed_pixels = int(changed_pixels.sum())
            removal_method = "Temporal positive-change fill from baseline"

        if method.startswith("Pretrained") and reference_scene_file is not None:
            reference_image, reference_valid, _, reference_details = read_uploaded_raster(reference_scene_file)
            if reference_details["bands"] != details["bands"] or not matching_grids(details, reference_details):
                st.error("The clear-date reference must have the same band count, dimensions, CRS, and affine transform as the target.")
                st.stop()
            with st.spinner("Segmenting the reference date to find clear replacement pixels…"):
                reference_classes, _ = segment_scene(reference_image, reference_valid, reference_details["bands"])
            reference_clear = reference_valid & (reference_classes == 0)
            target_cloud = valid & (classes > 0)
            replaceable = target_cloud & reference_clear
            if cloud_removed is None:
                cloud_removed = image.copy()
            cloud_removed[:, replaceable] = reference_image[:, replaceable]
            reference_filled_pixels = int(replaceable.sum())
            if removal_method is None:
                removal_method = "Clear-date pixel replacement"
                remaining_cloud_pixels = int(np.sum(target_cloud & ~replaceable))
            else:
                removal_method += " + clear-date pixel replacement"

        original_rgb, rgb_limits = display_rgb(image)
        st.markdown('<div class="section-label">Scene workspace · previews</div>', unsafe_allow_html=True)
        preview_columns = st.columns(3, gap="small")
        with preview_columns[0].container(border=True):
            st.image(
                downsample(original_rgb),
                caption="Input RGB preview" if details["bands"] != 1 else "Input band",
                width="stretch",
            )
        with preview_columns[1].container(border=True):
            st.image(
                downsample(display_class_colors(classes, valid)),
                caption="Segmentation · clear / thick / thin / shadow",
                width="stretch",
            )
        with preview_columns[2].container(border=True):
            if cloud_removed is not None:
                removed_rgb, _ = display_rgb(cloud_removed, rgb_limits)
                st.image(
                    downsample(removed_rgb),
                    caption="Cloud-removed · same RGB color stretch as input",
                    width="stretch",
                )
            else:
                st.info("Add a 13-band image or aligned clearer date to create a cloud-removed preview.")

        valid_count = int(valid.sum())
        class_counts = {name: int(np.sum((classes == index) & valid)) for index, name in enumerate(CLASS_NAMES)}
        cloud_percent = 100 * (class_counts["thick cloud"] + class_counts["thin cloud"] + class_counts["cloud shadow"]) / max(valid_count, 1)
        area = cloud_area_km2(binary_mask, valid, profile)
        st.markdown('<div class="section-label">Cloud summary</div>', unsafe_allow_html=True)
        metric_cols = st.columns(2)
        metric_cols[0].metric("Valid pixels", f"{valid_count:,}")
        metric_cols[1].metric("Cloud + shadow", f"{cloud_percent:.2f}%")
        detail_cols = st.columns(2)
        detail_cols[0].metric("Cloud pixels", f"{class_counts['thick cloud'] + class_counts['thin cloud']:,}")
        detail_cols[1].metric("Cloud area", f"{area:.3f} km²" if area is not None else "CRS needed")
        if cloud_removed is not None:
            removal_cols = st.columns(2)
            removal_cols[0].metric("Masked pixels reconstructed", f"{reconstructed_pixels:,}")
            removal_cols[1].metric("Pixels sourced from clear date", f"{reference_filled_pixels:,}")
            if removal_method and removal_method.startswith("DSen2-CR"):
                st.caption("Clear pixels are kept from the input. DSen2-CR estimates the masked spectra; predictions under thick cloud are reconstructed estimates, not observed ground truth.")
            elif removal_method == "Temporal positive-change fill from baseline":
                st.caption("This experimental single-band temporal result copies changed pixels from the earlier date. Positive changes can also come from land, vegetation, or illumination differences.")
            elif reference_filled_pixels == 0 and removal_method == "Clear-date pixel replacement":
                st.warning("No masked target pixels had clear counterparts in the reference, so the output is unchanged. Choose a clearer aligned date.")
            if remaining_cloud_pixels:
                st.metric("Masked pixels without clear-date coverage", f"{remaining_cloud_pixels:,}")
        st.markdown('<div class="section-label">Predicted class breakdown</div>', unsafe_allow_html=True)
        for index, name in enumerate(CLASS_NAMES):
            percent = class_counts[name] / max(valid_count, 1) * 100
            if index % 2 == 0:
                class_cols = st.columns(2)
            class_cols[index % 2].metric(
                f"{name.title()} · {percent:.2f}%",
                f"{class_counts[name]:,}",
            )
        st.caption(f"Segmentation model: {model_name}. Coverage and class balance describe predictions; they are not accuracy scores.")
        if threshold_label:
            st.metric(threshold_label, f"{threshold:.6g}")

        if reference_mask_file is not None:
            reference_mask, reference_valid, _, reference_details = read_uploaded_raster(reference_mask_file)
            if reference_details["bands"] != 1 or not matching_grids(details, reference_details):
                st.error("The reference mask must be a single band on the exact same dimensions, CRS, and affine transform.")
            else:
                scores = confusion_metrics(classes, reference_mask[0], valid & reference_valid)
                st.markdown('<div class="section-label">Reference-mask scores</div>', unsafe_allow_html=True)
                score_keys = list(scores)
                for start in range(0, len(score_keys), 2):
                    score_cols = st.columns(2)
                    for column, key in zip(score_cols, score_keys[start : start + 2]):
                        column.metric(key.replace("_", " ").title(), f"{scores[key]:.3f}")

        st.markdown('<div class="section-label">Exports</div>', unsafe_allow_html=True)
        if details["bands"] == 13:
            st.download_button(
                "Download 4-class GeoTIFF",
                data=make_mask_geotiff(classes, valid, profile, "0=clear, 1=thick cloud, 2=thin cloud, 3=cloud shadow, 255=nodata"),
                file_name="cloud_segmentation_classes.tif",
                mime="image/tiff",
            )
        if cloud_removed is not None:
            st.download_button(
                "Download cloud-removed image GeoTIFF",
                data=make_composite_geotiff(cloud_removed, profile, details["descriptions"], removal_method or "Cloud removal"),
                file_name="cloud_removed_image.tif",
                mime="image/tiff",
            )
        st.download_button(
            "Download binary cloud mask GeoTIFF",
            data=make_mask_geotiff(binary_mask, valid, profile, "0=clear, 1=cloud or shadow, 255=nodata"),
            file_name="cloud_candidate_mask.tif",
            mime="image/tiff",
        )
        st.caption("Exports preserve the source grid. Binary values: 0 = clear, 1 = cloud or shadow, 255 = nodata.")
    except Exception as error:
        st.error(f"Processing failed: {error}")

render_evaluation_dashboard(dsen2_reconstruction, eval_valid, eval_classes, eval_details)
