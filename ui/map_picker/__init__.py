"""Interactive map for Streamlit: pick a video location, or show all video locations.

Uses Google Maps when a key is configured (GOOGLE_MAPS_API_KEY in .streamlit/secrets.toml or
in the environment), otherwise OpenStreetMap through the bundled Leaflet library. The map only
downloads map tiles; no image, video or face data is sent.
"""
from __future__ import annotations

import os
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

_FRONTEND = Path(__file__).resolve().parent / "frontend"
_component = components.declare_component("fs_map_picker", path=str(_FRONTEND))

DEFAULT_CENTER = (17.9757, 102.6331)   # Vientiane, Lao PDR
STATUS_MARKER_COLORS = {"found": "#1E8E5A", "review": "#D9730D", "not_found": "#8A90A2"}


def google_maps_key() -> str | None:
    """The Google Maps API key, or None (then OpenStreetMap is used)."""
    key = os.environ.get("GOOGLE_MAPS_API_KEY") or None
    try:
        key = st.secrets.get("GOOGLE_MAPS_API_KEY", key)
    except Exception:  # no secrets.toml
        pass
    key = str(key).strip() if key else ""
    return key or None


def provider() -> str:
    """'google' or 'osm'."""
    return "google" if google_maps_key() else "osm"


def map_picker(value: tuple[float, float] | None, key: str, height: int = 320, hint: str = "") -> dict | None:
    """Show a map with the current location (if any). Clicking sets a new location.

    Returns the last click as {'lat', 'lng', 'ts'} (ts changes on every click) or None.
    """
    api_key = google_maps_key()
    center = list(value) if value else list(DEFAULT_CENTER)
    return _component(mode="pick", provider="google" if api_key else "osm", api_key=api_key or "",
                      center=center, zoom=14 if value else 12, value=list(value) if value else None,
                      markers=[], height=height, hint=hint, key=key, default=None)


def map_markers(markers: list[dict], key: str, height: int = 420, path: list[list[float]] | None = None) -> dict | None:
    """Show markers on a map and return the last clicked marker as {'id', 'ts'} (or None).

    Each marker: {'lat', 'lng', 'color'} and optionally 'num' (number inside the marker), 'tip' (hover text),
    'popup' (HTML shown on click), 'id' (sent back on click), 'selected' (highlight + open popup),
    'radius' (size of an un-numbered dot), 'tag' (short text always shown under the marker, e.g. the Unit ID). `path` = [[lat, lng], ...] draws a dashed line in that order.
    """
    api_key = google_maps_key()
    center = [markers[0]["lat"], markers[0]["lng"]] if markers else list(DEFAULT_CENTER)
    return _component(mode="show", provider="google" if api_key else "osm", api_key=api_key or "", center=center,
                      zoom=12, value=None, markers=markers, path=path or [], height=height, hint="", key=key,
                      default=None)
