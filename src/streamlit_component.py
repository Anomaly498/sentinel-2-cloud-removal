"""Register the packaged React dashboard as a Streamlit Components v2 UI."""

from __future__ import annotations

import json
from typing import Any

import streamlit as st
from streamlit.components.v2 import component


COMPONENT_NAME = "sentinel-2-cloud-removal.sentinel_react_dashboard"
MAX_EVENT_BYTES = 100_000
ALLOWED_EVENT_TYPES = {
    "workspace_state",
    "reconstruction_state",
    "evaluation_state",
    "export_state",
    "notification",
    "component_error",
}

_HTML = '<div class="sentinel-react-root" aria-label="Sentinel cloud reconstruction dashboard"></div>'


def _validate_runtime_config(runtime: dict[str, Any]) -> dict[str, Any]:
    """Keep frontend configuration to public, small, JSON-safe values."""
    if not isinstance(runtime, dict):
        raise TypeError("runtime must be a dictionary")
    safe = {
        "apiBaseUrl": runtime.get("apiBaseUrl"),
        "apiAvailable": bool(runtime.get("apiAvailable")),
        "backendStatus": runtime.get("backendStatus"),
        "requiredBandOrder": runtime.get("requiredBandOrder"),
        "checkpoint": runtime.get("checkpoint"),
    }
    try:
        encoded = json.dumps(safe, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("runtime configuration must contain only finite JSON values") from exc
    if len(encoded.encode("utf-8")) > 10_000:
        raise ValueError("runtime configuration is unexpectedly large")
    return safe


def _on_component_event_change() -> None:
    """Retain only bounded, recognized component events in the session."""
    result = st.session_state.get("sentinel_dashboard")
    event = getattr(result, "event", None)
    if not isinstance(event, dict) or event.get("type") not in ALLOWED_EVENT_TYPES:
        return
    try:
        encoded = json.dumps(event, allow_nan=False)
    except (TypeError, ValueError):
        return
    if len(encoded.encode("utf-8")) <= MAX_EVENT_BYTES:
        st.session_state["sentinel_dashboard_event"] = event


def render_react_dashboard(runtime: dict[str, Any]) -> Any:
    """Mount the React app from installed package assets and pass small state.

    The v2 manifest maps the qualified component name to
    ``sentinel_2_cloud_removal/frontend``. CSS and JavaScript are served through the
    component asset route; no app-static URL is constructed here. TIFF files
    and raster values remain in the browser and use the existing multipart
    FastAPI API instead of crossing Streamlit component state.
    """
    renderer = component(
        name=COMPONENT_NAME,
        html=_HTML,
        css="dashboard.css",
        js="component.js",
        isolate_styles=False,
    )
    return renderer(
        key="sentinel_dashboard",
        data={"runtime": _validate_runtime_config(runtime)},
        height="content",
        on_event_change=_on_component_event_change,
    )
