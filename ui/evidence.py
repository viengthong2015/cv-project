"""Visual evidence of a search: the best matches (or, if nothing matched, the closest faces)
with the face box, the whole frame, and the video playing from that moment."""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from core import faces as fc
from core import features as feat
from core import image_ops as ops
from core import storage
from core import video_search as vs
from i18n import t
from ui import common as ui
from ui import tiles
from ui.videos import video_info, video_player, video_title

N_CARDS = 6        # best matches shown as cards (also the cards per row of the grid)
N_CLOSEST = 3      # closest faces shown when nothing matched
CARD_PX = 320      # size of the square picture of a card


@st.cache_data(show_spinner=False, max_entries=64)
def _frame(video: str, frame_idx: int, snapshot: str, width: int) -> np.ndarray | None:
    """The processed frame: the saved snapshot if there is one, otherwise read again from the video
    and resized to the processing width (so the logged face box fits)."""
    if snapshot:
        img = cv2.imread(str(storage.from_rel(snapshot)))
        if img is not None:
            return img
    path = storage.UPLOAD_VIDEO_DIR / video
    if not path.is_file():
        return None
    frame = vs.read_frame_index(path, frame_idx)
    return None if frame is None else ops.resize_to_width(frame, width)


def _box(r: pd.Series) -> np.ndarray:
    return np.array([r["x"], r["y"], r["w"], r["h"]], np.float32)


def _select(key: str, i: int) -> None:
    st.session_state[key] = i


def card_badges(status: str, score_pct: float, time_s: float) -> list[tuple[str, str]]:
    """Labels on a card picture: status + match % (top left, in the status colour), time in the video
    (bottom right, like the duration on Video library tiles)."""
    return [(f"ev-{status}", f"{t('status.' + status)} {score_pct:.1f}%"), ("dur", vs.format_timestamp(time_s))]


def _card_jpeg(img: np.ndarray, r: pd.Series, status: str) -> bytes | None:
    """Square picture of the face and its surroundings, with the face box in the status colour."""
    boxed = feat.draw_rect(img, (r["x"], r["y"]), (r["w"], r["h"]), fc.STATUS_COLORS[status], 2)
    square = ops.resize_max_side(fc.crop_square(boxed, _box(r), scale=3.0)[0], CARD_PX)
    ok, buf = cv2.imencode(".jpg", square, [cv2.IMWRITE_JPEG_QUALITY, 86])
    return buf.tobytes() if ok else None


def _cards(rows: pd.DataFrame, width: int, key: str, sel_key: str, sel: int) -> None:
    """Grid of equal cards: square picture with labels, one title line, one detail line, Play button.
    Every card has the same height, so the buttons line up whatever the language."""
    items = list(rows.iterrows())
    for start in range(0, len(items), N_CARDS):
        for col, (i, r) in zip(st.columns(N_CARDS, gap="small"), items[start:start + N_CARDS]):
            status = str(r["status"])
            img = _frame(str(r["video"]), int(r["frame"]), str(r.get("snapshot", "") or ""), width)
            src = tiles.jpeg_uri(_card_jpeg(img, r, status)) if img is not None else None
            n_ref = vs.ref_number(r.get("ref_no"))
            meta = [tiles.esc(str(r["video"]))] + ([tiles.esc(t("ev.ref", n=n_ref))] if n_ref else [])
            chosen = "_sel" if i == sel else ""
            with col.container(border=True, key=f"evcard{chosen}_{key}_{i}", gap="small"):
                st.markdown(tiles.thumb_html(src, "ev", card_badges(status, float(r["score_pct"]), float(r["time_s"]))),
                            unsafe_allow_html=True)
                st.markdown(tiles.text_html(video_title(str(r["video"])), meta), unsafe_allow_html=True)
                st.button("▶ " + t("ev.play", ts=vs.format_timestamp(float(r["time_s"]))), key=f"{key}_play_{i}",
                          on_click=_select, args=(sel_key, i), width="stretch",
                          type="primary" if i == sel else "secondary")


def show_evidence(matches: pd.DataFrame, detections: pd.DataFrame, summary: dict,
                  accept_pct: float, possible_pct: float, key: str = "ev", title: bool = True) -> None:
    """Evidence section (Dashboard tab, and Results when nothing matched). title=False inside a named tab."""
    if title:
        st.markdown(f"#### {t('ev.title')}")
    width = int((summary.get("settings") or {}).get("process_width", 640))
    shown = vs.apply_thresholds(matches, accept_pct, possible_pct) if not matches.empty else pd.DataFrame()

    source = pd.DataFrame()
    if not shown.empty:
        source = shown
        rows = vs.pick_evidence(shown, N_CARDS)
        st.caption(t("ev.note"))
    elif detections.empty:
        st.info(t("ev.no_faces"))
        return
    elif not {"x", "y", "w", "h"} <= set(detections.columns):
        st.info(t("ev.search_again"))        # results saved by an older version (no face boxes)
        return
    else:
        st.warning(t("ev.none", p=f"{possible_pct:.0f}"))
        rows = vs.pick_evidence(detections, N_CLOSEST)
        rows = rows.assign(status=[fc.match_status(s, accept_pct, possible_pct) for s in rows["score_pct"]],
                           snapshot="")
    rows = rows.reset_index(drop=True)

    sel_key = f"{key}_sel"
    if st.session_state.get(sel_key, 0) >= len(rows):
        st.session_state[sel_key] = 0
    sel = st.session_state.get(sel_key, 0)

    # ---- cards: a grid of equal tiles (picture with status, match % and time; video; Play button)
    _cards(rows, width, key, sel_key, sel)

    # ---- selected evidence: whole frame with the box + the clip of that appearance
    r = rows.loc[sel]
    status = str(r["status"])
    ts = vs.format_timestamp(float(r["time_s"]))
    same = source[source["video"] == r["video"]] if not source.empty else source
    groups = vs.group_appearances(same["time_s"].tolist(), same["score_pct"].tolist()) if not same.empty else []
    info = video_info(str(r["video"]))
    clip_a, clip_b = vs.clip_window(float(r["time_s"]), groups, (info or {}).get("duration", float(r["time_s"]) + 3))
    st.markdown(f"**{t('res.detail', video=r['video'], ts=ts)}**")
    left, right = st.columns(2, gap="large")
    img = _frame(str(r["video"]), int(r["frame"]), str(r.get("snapshot", "") or ""), width)
    if img is not None:
        left.image(ui.rgb(fc.draw_face_boxes(img, _box(r).reshape(1, -1), colors=[fc.STATUS_COLORS[status]],
                                             labels=[f"{float(r['score_pct']):.0f}%"], landmarks=False)),
                   caption=t("res.frame_caption", f=int(r["frame"]), s=f"{float(r['score_pct']):.1f}"),
                   width="stretch")
    else:
        left.info(t("res.no_snapshot"))
    path = storage.UPLOAD_VIDEO_DIR / str(r["video"])
    with right:
        video_player(path, clip_a, key=f"{key}_player", end_s=clip_b)
        st.caption(t("ev.clip", a=vs.format_timestamp(clip_a), b=vs.format_timestamp(clip_b)))
        st.markdown(f"{ui.status_text(status)} · **{float(r['score_pct']):.1f}%**")
