"""Focused tests for the Streamlit React component adapter."""

from __future__ import annotations

import pytest

from src import streamlit_component
from streamlit.components.v2.manifest_scanner import scan_component_manifests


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


def test_component_uses_qualified_package_name_and_relative_asset_paths(monkeypatch) -> None:
    registration = {}
    mounted = {}

    def fake_component(**kwargs):
        registration.update(kwargs)

        def mount(**mount_kwargs):
            mounted.update(mount_kwargs)
            return "mounted"

        return mount

    monkeypatch.setattr(streamlit_component, "component", fake_component)
    result = streamlit_component.render_react_dashboard({"apiAvailable": False})

    assert result == "mounted"
    assert registration["name"] == "sentinel-2-cloud-removal.sentinel_react_dashboard"
    assert registration["css"] == "dashboard.css"
    assert registration["js"] == "component.js"
    assert mounted["data"] == {"runtime": {"apiBaseUrl": None, "apiAvailable": False, "backendStatus": None, "requiredBandOrder": None, "checkpoint": None}}


def test_installed_manifest_is_discovered_and_assets_resolve_from_package() -> None:
    matches = [
        (manifest, package_root)
        for manifest, package_root in scan_component_manifests()
        if manifest.name == "sentinel-2-cloud-removal"
        and any(component.name == "sentinel_react_dashboard" for component in manifest.components)
    ]

    assert len(matches) == 1
    manifest, package_root = matches[0]
    component = next(item for item in manifest.components if item.name == "sentinel_react_dashboard")
    asset_root = component.resolve_asset_root(package_root)
    assert asset_root == package_root / "frontend"
    for relative_path in (
        "component.js",
        "dashboard.js",
        "dashboard.css",
        "favicon.svg",
        "fonts/font-0.ttf",
        "licenses/dmsans-OFL.txt",
    ):
        assert (asset_root / relative_path).is_file(), relative_path

