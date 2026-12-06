"""Streamlit host for the original React Sentinel dashboard."""

from __future__ import annotations

import json
import os
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlsplit
from urllib.request import Request, urlopen

import streamlit as st

from src.inference.dsen2_cr_adapter import DEFAULT_DSEN2_CR_CHECKPOINT
from src.preprocessing.dsen2_cr_input import DSEN2_CR_BAND_ORDER
from src.streamlit_component import render_react_dashboard


DEFAULT_API_BASE_URL = "http://127.0.0.1:8000/"

st.set_page_config(
    page_title="Sentinel · Cloud Reconstruction",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
      [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"],
      [data-testid="stHeader"], [data-testid="stToolbar"], #MainMenu, footer {
        display: none !important;
      }
      [data-testid="stMainBlockContainer"] {
        width: 100%; max-width: none; padding: 0 !important;
      }
      .stApp, [data-testid="stAppViewContainer"] { background: #090e0a; }
      .sentinel-host-error { max-width: 52rem; margin: 8vh auto; }
    </style>
    """,
    unsafe_allow_html=True,
)


def _api_url(base_url: str) -> str:
    """Validate a credential-free HTTP(S) base URL for the existing API."""
    parsed = urlsplit(base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("DSEN2_API_BASE_URL must be an HTTP(S) URL.")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("DSEN2_API_BASE_URL must not contain credentials, query parameters, or a fragment.")
    return base_url.rstrip("/") + "/"


@st.cache_data(ttl=5, show_spinner=False)
def _read_backend_status(base_url: str) -> dict[str, object]:
    """Read the existing API health endpoint without loading the model."""
    try:
        request = Request(urljoin(base_url, "v1/status"), headers={"Accept": "application/json"})
        with urlopen(request, timeout=1.5) as response:
            if response.status != 200:
                return {"status": "unavailable", "message": f"API returned HTTP {response.status}."}
            payload = json.loads(response.read(64 * 1024))
        if not isinstance(payload, dict):
            return {"status": "unavailable", "message": "API status response was not a JSON object."}
        return payload
    except (HTTPError, URLError, TimeoutError, OSError, ValueError, json.JSONDecodeError) as exc:
        return {"status": "unavailable", "message": str(exc)}


def _read_component_event() -> None:
    """Keep the latest bounded UI event in the Streamlit session."""
    result = st.session_state.get("sentinel_dashboard")
    if isinstance(result, dict):
        event = result.get("event")
    else:
        event = getattr(result, "event", None)
    if not isinstance(event, dict):
        return
    try:
        encoded = json.dumps(event, allow_nan=False)
    except (TypeError, ValueError):
        return
    if len(encoded.encode("utf-8")) <= 100_000:
        st.session_state["sentinel_dashboard_event"] = event


def main() -> None:
    """Mount the existing React dashboard and pass public runtime settings."""
    configured_url = os.environ.get("DSEN2_API_BASE_URL", DEFAULT_API_BASE_URL).strip()
    try:
        base_url = _api_url(configured_url)
        backend_status = _read_backend_status(base_url)
    except ValueError as exc:
        base_url = ""
        backend_status = {"status": "unavailable", "message": str(exc)}

    band_order = list(DSEN2_CR_BAND_ORDER)
    checkpoint_available = bool(
        backend_status.get("status") == "ok"
        and backend_status.get("checkpointAvailable") is True
        and backend_status.get("bandOrder") == band_order
    )
    runtime = {
        "apiBaseUrl": base_url if checkpoint_available else None,
        "apiAvailable": checkpoint_available,
        "backendStatus": backend_status,
        "requiredBandOrder": band_order,
        "checkpoint": str(backend_status.get("checkpoint") or DEFAULT_DSEN2_CR_CHECKPOINT.name),
    }

    try:
        render_react_dashboard(runtime)
    except FileNotFoundError as exc:
        st.markdown('<div class="sentinel-host-error">', unsafe_allow_html=True)
        st.error(str(exc))
        st.markdown("Run `npm run build:streamlit` from the `frontend/` directory, then reload this page.")
        st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
