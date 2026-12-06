"""Register the canonical React dashboard as a Streamlit Components v2 UI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import streamlit as st
from streamlit.components.v2 import component


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DASHBOARD_ASSETS = PROJECT_ROOT / "static" / "sentinel_dashboard"
ASSET_URL = "/app/static/sentinel_dashboard"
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
_JS = r"""
export default function(component) {
  const root = component.parentElement.querySelector('.sentinel-react-root');
  if (!root) return;
  const runtime = component.data?.runtime || {};
  root.__sentinelSend = event => component.setTriggerValue('event', {
    ...event,
    eventId: globalThis.crypto?.randomUUID?.() || `${Date.now()}-${Math.random()}`
  });
  if (root.__sentinelMounted) return;
  root.__sentinelMounted = true;
  globalThis.__SENTINEL_RUNTIME_CONFIG__ = runtime;
  const bundleUrl = new URL(
  component.data.bundleUrl,
  globalThis.location.href
).href;

import(bundleUrl)
    .then(module => {
      root.__sentinelUnmount = module.mountDashboard(
        root,
        runtime,
        event => root.__sentinelSend?.(event)
      );
    })
    .catch(error => {
      root.__sentinelMounted = false;
      root.textContent = `Sentinel dashboard failed to load: ${error.message}`;
      root.setAttribute('role', 'alert');
      root.__sentinelSend?.({ type: 'component_error', message: error.message });
    });
}
"""


def _validate_runtime_config(runtime: dict[str, Any]) -> dict[str, Any]:
    """Keep the frontend configuration to public, small, JSON-safe values."""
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


def _build_renderer():
    """Build a v2 component renderer from the generated dashboard assets."""
    script = DASHBOARD_ASSETS / "dashboard.js"
    stylesheet = DASHBOARD_ASSETS / "dashboard.css"
    if not script.is_file() or not stylesheet.is_file():
        raise FileNotFoundError(
            "React component assets are missing. From frontend/, run `npm run build:streamlit`."
        )
    css = stylesheet.read_text(encoding="utf-8")
    # Vite's public font URLs are rewritten to Streamlit's static-file route.
    # The v2 API classifies path-looking, single-line strings as file paths.
    # Keep generated CSS inline by separating a comment from the minified CSS.
    css = "/* Streamlit dashboard styles */\n" + css.replace(
        "url(/fonts/", f"url({ASSET_URL}/fonts/"
    )
    return component(
        name="sentinel_react_dashboard",
        html=_HTML,
        css=css,
        js=_JS,
        isolate_styles=False,
    )


def _on_component_event_change() -> None:
    """Remember only a bounded event for host diagnostics and session state."""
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
    """Mount the original React app and accept small UI events from its bridge.

    TIFF files, image arrays and GeoTIFF outputs remain in the browser or move
    through the existing multipart FastAPI API. Only small JSON state and
    status events cross the Streamlit component bridge.
    """
    renderer = _build_renderer()
    data = {
        "bundleUrl": f"{ASSET_URL}/dashboard.js",
        "runtime": _validate_runtime_config(runtime),
    }
    return renderer(
        key="sentinel_dashboard",
        data=data,
        height="content",
        on_event_change=_on_component_event_change,
    )
