"""Dashboard tracking map: every sighting of the person as a numbered marker (time order), a path that shows
the movement, popups and an information panel with person, date & time, video, location and the clip."""
from __future__ import annotations

import base64
import html
from datetime import datetime

import cv2
import pandas as pd
import streamlit as st

from core import face_registry as reg
from core import image_ops as ops
from core import report as rp
from core import storage
from core import video_search as vs
from i18n import t
from ui import common as ui
from ui import videos as vids
from ui.map_picker import STATUS_MARKER_COLORS, map_markers

COLORS = {"accepted": STATUS_MARKER_COLORS["found"], "review": STATUS_MARKER_COLORS["review"]}


@st.cache_data(show_spinner=False, max_entries=512)
def _img_uri(path: str, mtime: float, size: int = 96) -> str:
    img = cv2.imread(path)
    if img is None:
        return ""
    ok, buf = cv2.imencode(".jpg", ops.resize_max_side(img, size), [cv2.IMWRITE_JPEG_QUALITY, 82])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""


def img_uri(rel_or_path) -> str:
    """Small JPEG as a data: URI (for popups), '' if the file is missing."""
    p = storage.from_rel(str(rel_or_path)) if rel_or_path else None
    return _img_uri(str(p), p.stat().st_mtime) if p is not None and p.is_file() else ""


def person_info(summary: dict) -> dict:
    """Name, Face ID, label and reference photo of the searched person."""
    tgt = summary.get("target") or {}
    face = reg.load_faces().get(tgt.get("face_id", "")) if tgt.get("face_id") else None
    photo = (reg.cover(face).get("crop") if face else None) or storage.to_rel(storage.RESULTS_DIR / "target_face.jpg")
    return {"name": (face or tgt).get("name") or "", "face_id": tgt.get("face_id") or "",
            "label": tgt.get("label") or tgt.get("source") or "–", "photo": photo}


def ref_image(r, person: dict) -> tuple[str, str]:
    """(image, caption) of the reference photo that matched this sighting; the person's photo if unknown."""
    n = vs.ref_number(r.get("ref_no"))
    if n:
        p = storage.ref_photo_path(n)
        if p.is_file():
            return str(p), t("track.reference_n", n=n)
    return person["photo"], t("track.reference")


def when_text(r) -> str:
    """'29/11/2026 09:00:03' or '29/11/2026 · 00:03 in the video'."""
    if r["detected_at"]:
        return datetime.strptime(r["detected_at"], "%Y-%m-%d %H:%M:%S").strftime("%d/%m/%Y %H:%M:%S")
    return f"{vids.fmt_date(r['date'])} · {t('track.in_video', t=vs.format_timestamp(r['t_start']))}"


def unit_tag(unit_id) -> str:
    """Text tag shown under a map marker: the Unit ID of the video ('' if it has none)."""
    return "" if unit_id is None or (isinstance(unit_id, float) and pd.isna(unit_id)) else str(unit_id).strip()


def tag_time(r) -> str:
    """Date-time of a sighting for its map tag ('23/11/2026 19:09:05'), '' if it is not known."""
    return when_text(r) if r["detected_at"] else ""


def _loc(r) -> str:
    return f"{r['lat']:.5f}, {r['lng']:.5f}" if pd.notna(r["lat"]) and pd.notna(r["lng"]) else "–"


def _popup(r, person: dict) -> str:
    e = html.escape
    chip = f'<span class="chip" style="background:{COLORS[r["status"]]}">{e(t("status." + r["status"]))} {r["best_pct"]:.1f}%</span>'
    imgs = ""
    ref_path, ref_cap = ref_image(r, person)
    for uri, cap in ((img_uri(ref_path), ref_cap), (img_uri(r["face_crop"]), t("track.detected"))):
        if uri:
            imgs += f'<figure><img src="{uri}"><figcaption>{e(cap)}</figcaption></figure>'
    rows = [(t("ref.person_name"), person["name"] or t("ref.unnamed")), (t("ref.face_id"), person["face_id"] or "–"),
            (t("track.when"), when_text(r)), (t("col.title"), r["title"]), (t("col.unit"), r["unit_id"] or "–"),
            (t("col.location"), _loc(r))]
    table = "".join(f"<tr><td>{e(k)}</td><td>{e(str(v))}</td></tr>" for k, v in rows)
    return (f'<div class="pop"><div class="head">#{int(r["order"])} · {chip}</div>'
            f'<div class="imgs">{imgs}</div><table>{table}</table></div>')


def tracking_section(matches: pd.DataFrame, rep: pd.DataFrame, summary: dict, accept: float, possible: float,
                     title: bool = True) -> None:
    """The tracking map with its information panel and timeline (title=False inside a named tab)."""
    ss = st.session_state
    if title:
        st.markdown(f"#### {t('track.title')}")
    st.caption(t("track.note"))
    person = person_info(summary)
    meta = storage.load_video_meta()

    c1, c2, c3 = st.columns([2, 2, 2.6], vertical_alignment="bottom")
    with c1:
        statuses = ui.persistent(st.multiselect, t("track.show"), "track_status", ["accepted", "review"],
                                 per_lang=True, options=["accepted", "review"], format_func=ui.status_text)
    show_empty = c2.toggle(t("track.show_empty"), value=True, key="track_empty")
    m = matches[matches["video"].isin(rep["video"])] if not matches.empty else matches
    s = rp.spread_points(rp.sightings(m, meta, accept, possible, statuses=tuple(statuses)))
    n = len(s)
    upto = n
    if n > 1:
        upto = c3.slider(t("track.replay"), 1, n, n, key=f"track_upto_{n}", help=t("track.replay_help"))

    # ---- which sighting is selected: map click (newest), prev/next buttons, or the last one shown
    click = ss.get("track_map")
    if isinstance(click, dict) and click.get("ts") and click.get("ts") != ss.get("track_click_ts"):
        ss["track_click_ts"] = click["ts"]
        ss["track_sel"] = int(click["id"])
    if ss.get("track_upto_seen") != (n, upto):           # replay moved: follow the newest sighting shown
        ss["track_upto_seen"] = (n, upto)
        ss["track_sel"] = upto
    sel = min(max(int(ss.get("track_sel", upto) or 1), 1), max(upto, 1))
    ss["track_sel"] = sel

    shown = s[s["order"] <= upto]
    markers, path = [], []
    for _, r in shown.iterrows():
        if pd.isna(r["plot_lat"]):
            continue
        markers.append({"lat": float(r["plot_lat"]), "lng": float(r["plot_lng"]), "color": COLORS[r["status"]],
                        "num": int(r["order"]), "id": int(r["order"]), "selected": int(r["order"]) == sel,
                        "tip": f"#{int(r['order'])} · {when_text(r)} · {r['title']}", "popup": _popup(r, person),
                        "tag": "\n".join(x for x in (unit_tag(r["unit_id"]), tag_time(r)) if x)})
        path.append([float(r["plot_lat"]), float(r["plot_lng"])])
    if show_empty:
        seen = set(s["video"])
        for r in rep.itertuples():
            if r.video not in seen and pd.notna(r.lat) and pd.notna(r.lng):
                markers.append({"lat": float(r.lat), "lng": float(r.lng), "color": STATUS_MARKER_COLORS["not_found"],
                                "radius": 7, "tip": f"{r.title} · {t('dash.status.not_found')}",
                                "tag": unit_tag(r.unit_id),
                                "popup": f"<div class='pop'><div class='head'>{html.escape(str(r.title))}</div>"
                                         f"{html.escape(vids.fmt_date(r.date))} · {html.escape(r.unit_id or '–')}<br>"
                                         f"{html.escape(t('track.no_sighting'))}</div>"})

    left, right = st.columns([3, 2], gap="large")
    with left:
        if markers:
            map_markers(markers, key="track_map", height=480, path=path)
            st.caption(t("track.legend"))
        else:
            st.info(t("dash.map_none"))
        if n:
            mv = rp.movement_summary(shown)
            st.markdown(t("track.summary", n=mv["sightings"], places=mv["places"], km=f"{mv['distance_km']:.2f}",
                          first=when_text(shown.iloc[0]), last=when_text(shown.iloc[-1])))
    with right:
        if not n:
            st.info(t("track.none"))
            return
        r = s[s["order"] == sel].iloc[0]
        st.markdown(f"##### {t('track.sighting', k=sel, n=upto)}")
        p1, p2, p3 = st.columns([1, 1, 2], vertical_alignment="center")
        ref_path, ref_cap = ref_image(r, person)
        ref = storage.from_rel(ref_path)
        if ref.is_file():
            p1.image(str(ref), caption=ref_cap, width="stretch")
        det = storage.from_rel(r["face_crop"]) if r["face_crop"] else None
        if det is not None and det.is_file():
            p2.image(str(det), caption=t("track.detected"), width="stretch")
        p3.markdown(f"**{person['name'] or t('ref.unnamed')}**  \n`{person['face_id'] or '–'}`  \n"
                    f"{ui.status_text(r['status'])} · **{r['best_pct']:.1f}%**")
        st.markdown("\n".join([
            f"- **{t('track.when')}:** {when_text(r)}",
            f"- **{t('col.title')}:** {r['title']}",
            f"- **{t('col.unit')}:** {r['unit_id'] or '–'}",
            f"- **{t('col.location')}:** {_loc(r)}",
            f"- **{t('track.in_video_label')}:** {vs.format_timestamp(r['t_start'])} – {vs.format_timestamp(r['t_end'])}",
        ]))
        b1, b2 = st.columns(2)
        b1.button(t("track.prev"), icon=":material/chevron_left:", width="stretch", disabled=sel <= 1,
                  key="track_prev", on_click=lambda: ss.update(track_sel=sel - 1))
        b2.button(t("track.next"), icon=":material/chevron_right:", width="stretch", disabled=sel >= upto,
                  key="track_next", on_click=lambda: ss.update(track_sel=sel + 1))
        info = vids.video_info(r["video"])
        a, b = vs.clip_window(r["t_start"], [{"start": r["t_start"], "end": r["t_end"]}],
                              (info or {}).get("duration", r["t_end"] + 3))
        vids.video_player(storage.UPLOAD_VIDEO_DIR / r["video"], a, key="track_player", end_s=b)
        st.caption(t("ev.clip", a=vs.format_timestamp(a), b=vs.format_timestamp(b)))

    # ---- timeline: the movement in time order
    st.markdown(f"##### {t('track.timeline')}")
    st.dataframe(pd.DataFrame({
        "#": shown["order"], t("track.when"): [when_text(r) for _, r in shown.iterrows()],
        t("col.title"): shown["title"], t("col.unit"): [u or "–" for u in shown["unit_id"]],
        t("col.location"): [_loc(r) for _, r in shown.iterrows()],
        t("track.in_video_label"): [f"{vs.format_timestamp(a)} – {vs.format_timestamp(b)}" for a, b in zip(shown["t_start"], shown["t_end"])],
        t("col.match"): shown["best_pct"], t("col.status"): [ui.status_text(x) for x in shown["status"]],
    }), hide_index=True, width="stretch",
        column_config={t("col.match"): st.column_config.NumberColumn(format="%.1f%%")})
