"""Form for the required details of a video: name, recording date, Unit ID and location (map)."""
from __future__ import annotations

from datetime import date, time

import streamlit as st

from i18n import t
from ui.map_picker import map_picker, provider


def _parse_coord(text: str) -> float | None:
    try:
        return float(str(text).replace(",", ".").strip())
    except ValueError:
        return None


def location_picker(prefix: str, defaults: dict, required: bool, map_height: int = 300) -> tuple[float | None, float | None]:
    """Location chosen by clicking on the map (or typed). Returns (lat, lng), (None, None) if not set.

    Values live in st.session_state[prefix + '_lat' / '_lng'] so several pickers can live on one page.
    """
    ss = st.session_state
    ss.setdefault(f"{prefix}_lat", "" if defaults.get("lat") is None else f"{float(defaults['lat']):.6f}")
    ss.setdefault(f"{prefix}_lng", "" if defaults.get("lng") is None else f"{float(defaults['lng']):.6f}")
    # a click on the map (value of the map widget) updates the coordinates before anything is drawn
    map_key, ts_key = f"{prefix}_map", f"{prefix}_map_ts"
    click = ss.get(map_key)
    if isinstance(click, dict) and click.get("ts") and click.get("ts") != ss.get(ts_key):
        ss[ts_key] = click["ts"]
        ss[f"{prefix}_lat"], ss[f"{prefix}_lng"] = f"{click['lat']:.6f}", f"{click['lng']:.6f}"
    lat, lng = _parse_coord(ss[f"{prefix}_lat"]), _parse_coord(ss[f"{prefix}_lng"])

    label = t("meta.location") + (" \\*" if required else f" ({t('meta.optional')})")
    st.markdown(f"**{label}**")
    if lat is not None and lng is not None:
        c1, c2 = st.columns([3, 1], vertical_alignment="center")
        c1.markdown(f":material/location_on: `{lat:.5f}, {lng:.5f}`")
        if not required:
            def _clear() -> None:
                ss[f"{prefix}_lat"] = ss[f"{prefix}_lng"] = ""
            c2.button(t("meta.loc_clear"), key=f"{prefix}_loc_clear", on_click=_clear, width="stretch")
    else:
        st.caption(t("meta.loc_none"))
    map_picker((lat, lng) if lat is not None and lng is not None else None, key=map_key, height=map_height,
               hint=t("meta.map_hint"))
    st.caption(t("meta.provider_google") if provider() == "google" else t("meta.provider_osm"))
    with st.expander(t("meta.manual")):
        st.text_input(t("meta.lat"), key=f"{prefix}_lat", placeholder="17.975700")
        st.text_input(t("meta.lng"), key=f"{prefix}_lng", placeholder="102.633100")
    return _parse_coord(ss[f"{prefix}_lat"]), _parse_coord(ss[f"{prefix}_lng"])


def details_form(prefix: str, defaults: dict, units: list[str]) -> dict:
    """Draw the video details form and return {title, date (ISO), unit_id, lat, lng}.

    All values are kept in st.session_state under `prefix`, so several forms can live on one page.
    """
    ss = st.session_state
    ss.setdefault(f"{prefix}_title", defaults.get("title", ""))
    ss.setdefault(f"{prefix}_date", date.fromisoformat(defaults["date"]) if defaults.get("date") else date.today())
    left, right = st.columns([2, 3], gap="large")
    with left:
        title = st.text_input(f"{t('meta.name')} *", key=f"{prefix}_title", max_chars=120)
        rec_date = st.date_input(f"{t('meta.date')} *", key=f"{prefix}_date", format="DD/MM/YYYY")
        start_default = None
        if defaults.get("start_time"):
            try:
                start_default = time.fromisoformat(defaults["start_time"])
            except ValueError:
                start_default = None
        start_tm = st.time_input(f"{t('meta.start_time')} ({t('meta.optional')})", value=start_default,
                                 key=f"{prefix}_start", step=60, help=t("meta.start_time_help"))
        unit_default = defaults.get("unit_id") or None
        options = sorted(set(units) | ({unit_default} if unit_default else set()))
        unit = st.selectbox(f"{t('meta.unit')} *", options=options, key=f"{prefix}_unit",
                            index=options.index(unit_default) if unit_default in options else None,
                            accept_new_options=True, placeholder=t("meta.unit_ph"), help=t("meta.unit_help"))
    with right:
        lat, lng = location_picker(prefix, defaults, required=True)
    return {"title": (title or "").strip(), "date": rec_date.isoformat() if rec_date else None,
            "start_time": start_tm.strftime("%H:%M:%S") if start_tm else "",
            "unit_id": (unit or "").strip() if unit else "", "lat": lat, "lng": lng}


def clear_form(prefix: str) -> None:
    """Forget the values of one form (after saving)."""
    for k in [k for k in st.session_state.keys() if str(k).startswith(prefix + "_")]:
        del st.session_state[k]
