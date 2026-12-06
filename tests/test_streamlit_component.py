"""Focused tests for the Streamlit React component adapter."""

from __future__ import annotations

import pytest

from src import streamlit_component


def test_runtime_config_keeps_only_small_public_fields() -> None:
    runtime = streamlit_component._validate_runtime_config(
        {
            "apiBaseUrl": "http://localhost:8000/",
            "apiAvailable": True,
            "backendStatus": {"status": "ok"},
            "requiredBandOrder": ["B01", "B02"],
            "checkpoint": "model_noSARcarl.hdf5",
            "secret": "must-not-cross-component-boundary",
        }
    )

    assert runtime["apiAvailable"] is True
    assert "secret" not in runtime


def test_runtime_config_rejects_non_json_and_oversized_values() -> None:
    with pytest.raises(ValueError, match="finite JSON"):
        streamlit_component._validate_runtime_config({"backendStatus": {"value": float("nan")}})
    with pytest.raises(ValueError, match="unexpectedly large"):
        streamlit_component._validate_runtime_config({"checkpoint": "x" * 11_000})


def test_component_uses_inline_css_and_streamlit_font_urls(tmp_path, monkeypatch) -> None:
    assets = tmp_path / "sentinel_dashboard"
    assets.mkdir()
    (assets / "dashboard.js").write_text("export function mountDashboard() {}", encoding="utf-8")
    (assets / "dashboard.css").write_text(".root { font-family: url(/fonts/test.woff2); }", encoding="utf-8")
    captured = {}

    monkeypatch.setattr(streamlit_component, "DASHBOARD_ASSETS", assets)
    monkeypatch.setattr(streamlit_component, "component", lambda **kwargs: captured.update(kwargs) or "renderer")

    assert streamlit_component._build_renderer() == "renderer"
    assert "\n" in captured["css"]
    assert "/app/static/sentinel_dashboard/fonts/test.woff2" in captured["css"]

