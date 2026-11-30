"""Page - Video library: grid of every stored video (kept after the app is closed).

Each video tile has a ⋮ menu: play, view details (+ edit), search this video, add new videos, delete.
The actions open dialogs, so the grid itself stays compact.
"""
from __future__ import annotations

import streamlit as st

from core import storage
from core import video_search as vs
from i18n import t
from ui import common as ui
from ui import tiles
from ui import videos as vids
from ui.map_picker import map_markers
from ui.video_form import clear_form

ui.require_shell("pages/library.py")  # run inside app.py (language, sidebar, state)

ss = st.session_state
PER_ROW = 4
ACTIONS = ["play", "details", "search", "add", "delete"]

ui.page_header("lib.title", "lib.intro", [15], star=(15,))

# messages left by a dialog that closed itself (saving / deleting reruns the page)
if ss.pop("libadd_saved", 0):
    st.toast(t("lib.saved_ok"), icon=":material/check:")
for msg in ss.pop("libadd_errors", []):
    st.error(msg)
if flash := ss.pop("lib_flash", None):
    st.toast(flash, icon=":material/check:")
request = ss.pop("lib_dialog", None)          # (action, video) asked by another dialog or by Person Search

lib = storage.video_library()
by_name = {v["name"]: v for v in lib}
infos = {v["name"]: vids.video_info(v["name"]) for v in lib}


def labels() -> dict[str, str]:
    return {"play": t("tile.play"), "details": t("tile.details"), "search": t("lib.search_this"),
            "add": t("lib.add"), "delete": t("tile.delete")}


def fmt_location(meta: dict) -> str:
    if meta.get("lat") is None or meta.get("lng") is None:
        return "–"
    return f"{float(meta['lat']):.5f}, {float(meta['lng']):.5f}"


def reopen(action: str, name: str) -> None:
    """Close this dialog and open another one for the same video."""
    ss["lib_dialog"] = (action, name)
    st.rerun()


def search_in(name: str) -> None:
    vids.select_only(name)
    st.switch_page("pages/search.py")


# ---------------------------------------------------------------- dialogs
def meta_parts(v: dict, with_duration: bool = False) -> list[str]:
    """Short info line of a video: date, Unit ID chip (and length)."""
    unit, info = v["meta"].get("unit_id"), infos.get(v["name"])
    parts = [vids.fmt_date(v["meta"].get("date")), f'<b class="fs-unit">{tiles.esc(unit)}</b>' if unit else ""]
    if with_duration and info:
        parts.append(vs.format_timestamp(info["duration"]))
    return [p for p in parts if p]


def play_dialog(name: str) -> None:
    vids.video_player(storage.UPLOAD_VIDEO_DIR / name, 0.0, key="libdlg")
    st.markdown('<div class="fs-tile-meta">' + "".join(f"<span>{p}</span>" for p in meta_parts(by_name[name], True))
                + "</div>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    if c1.button(t("tile.details"), icon=":material/info:", width="stretch", key="libdlg_to_details"):
        reopen("details", name)
    if c2.button(t("lib.search_this"), icon=":material/person_search:", type="primary", width="stretch",
                 key="libdlg_play_search"):
        search_in(name)


def details_dialog(name: str) -> None:
    v = by_name[name]
    meta, info = v["meta"], infos.get(name)
    if not v["has_details"]:
        st.warning(t("meta.missing_this"))
    left, right = st.columns([3, 2], gap="medium")
    with left:
        codec = "–"
        if info:
            codec = tiles.esc(info["fourcc"] or "?")
            if not info["playable"]:
                codec += f' <span class="fs-muted">({tiles.esc(t("lib.not_playable"))})</span>'
        rows = [
            (t("col.title"), tiles.esc(vids.video_title(name, meta))),
            (t("col.date"), vids.fmt_date(meta.get("date"))),
            (t("meta.start_time"), tiles.esc(meta.get("start_time") or "–")),
            (t("col.unit"), tiles.esc(meta.get("unit_id") or "–")),
            (t("col.location"), fmt_location(meta)),
            (t("col.duration"), vs.format_timestamp(info["duration"]) if info else "–"),
            (t("col.resolution"), f"{info['w']} × {info['h']} · {info['fps']:.1f} FPS" if info else "–"),
            (t("lib.codec"), codec),
            (t("lib.size"), f"{v['size_bytes'] / 1e6:.1f} MB"),
            (t("lib.uploaded"), tiles.esc(meta.get("uploaded_at", "").replace("T", " ") or "–")),
            (t("col.file"), tiles.esc(name)),
        ]
        st.markdown(tiles.facts_html(rows), unsafe_allow_html=True)
    with right:
        thumb = vids.thumbnail(name)
        if thumb:
            st.image(thumb, width="stretch")
        if meta.get("lat") is not None and meta.get("lng") is not None:
            map_markers([{"lat": float(meta["lat"]), "lng": float(meta["lng"]), "color": "#3B4FA8",
                          "label": vids.video_title(name, meta)}], key="libdlg_map", height=190)
    c1, c2 = st.columns(2)
    if c1.button(t("tile.play"), icon=":material/play_arrow:", width="stretch", key="libdlg_to_play"):
        reopen("play", name)
    if c2.button(t("lib.search_this"), icon=":material/person_search:", type="primary", width="stretch",
                 key="libdlg_details_search"):
        search_in(name)
    with st.expander(t("meta.edit"), icon=":material/edit:", expanded=not v["has_details"]):
        vids.edit_details(name, key="libdlg_edit")


def delete_dialog(name: str) -> None:
    title = vids.video_title(name, by_name[name]["meta"])
    st.write(t("lib.delete_text", title=title))
    c1, c2 = st.columns(2)
    if c1.button(t("lib.delete_confirm"), type="primary", icon=":material/delete:", width="stretch",
                 key="libdlg_del_yes"):
        vids.remove_video(name)
        ss["lib_flash"] = t("lib.deleted", title=title)
        st.rerun()
    if c2.button(t("tile.cancel"), width="stretch", key="libdlg_del_no"):
        st.rerun()


def add_dialog() -> None:
    vids.upload_videos("libadd")          # saving reruns the page, which closes this dialog


def open_action(action: str, name: str | None) -> None:
    if action == "add":
        tiles.open_dialog(t("lib.add"), ":material/upload:", add_dialog)
    elif name not in by_name:
        return
    elif action == "play":
        tiles.open_dialog(vids.video_title(name, by_name[name]["meta"]), ":material/play_circle:",
                          play_dialog, name, width="medium")
    elif action == "details":
        clear_form(f"edit_{name}")        # the edit form starts from the stored details
        tiles.open_dialog(t("tile.details"), ":material/info:", details_dialog, name)
    elif action == "search":
        search_in(name)
    elif action == "delete":
        tiles.open_dialog(t("lib.delete_title"), ":material/delete:", delete_dialog, name, width="small")


# ---------------------------------------------------------------- one tile
def draw_tile(v: dict) -> str | None:
    name, meta, info = v["name"], v["meta"], infos.get(v["name"])
    badges = [("dur", vs.format_timestamp(info["duration"]))] if info else []
    if not v["has_details"]:
        badges.append(("warn", t("meta.no_details")))
    text = tiles.text_html(vids.video_title(name, meta), meta_parts(v))
    return tiles.tile(tiles.item_key("v", name), tiles.thumb_html(tiles.jpeg_uri(vids.thumbnail(name)), "video", badges),
                      text, ACTIONS, labels())


# ---------------------------------------------------------------- page
if not lib:
    with st.container(border=True, key="lib_empty", horizontal_alignment="center"):
        st.markdown(f"**{t('lib.empty_title')}**", text_alignment="center")
        st.caption(t("lib.empty"), text_alignment="center")
        add_clicked = st.button(t("lib.add"), icon=":material/add:", type="primary", key="lib_add_empty")
    if add_clicked or (request and request[0] == "add"):
        open_action("add", None)
    st.stop()

total_s = sum((i or {}).get("duration", 0.0) for i in infos.values())
st.caption(t("lib.summary", n=len(lib), dur=vs.format_timestamp(total_s),
             mb=f"{sum(v['size_bytes'] for v in lib) / 1e6:.1f}"))
missing = [v for v in lib if not v["has_details"]]
if missing:
    st.warning(t("meta.missing_some_lib", n=len(missing)))

f1, f2, f3 = st.columns([3, 2, 1.4], vertical_alignment="bottom")
query = f1.text_input(t("lib.filter_text"), key="lib_q", placeholder=t("lib.filter_text_ph")).strip().lower()
units = sorted({v["meta"].get("unit_id") for v in lib if v["meta"].get("unit_id")})
sel_units = f2.multiselect(t("dash.filter_unit"), units, key="lib_units", placeholder=t("lib.all_units"))
add_clicked = f3.button(t("lib.add"), icon=":material/add:", type="primary", width="stretch", key="lib_add")
items = [v for v in lib
         if (not query or query in (vids.video_title(v["name"], v["meta"]) + " " + v["name"] + " "
                                    + str(v["meta"].get("unit_id", ""))).lower())
         and (not sel_units or v["meta"].get("unit_id") in sel_units)]

if not items:
    st.info(t("dash.no_match_filter"))
chosen = tiles.grid(items, PER_ROW, draw_tile)

if add_clicked:
    open_action("add", None)
elif chosen:
    open_action(chosen[0], chosen[1]["name"])
elif request:
    open_action(*request)
