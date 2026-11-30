"""Shared UI for the stored videos: upload with required details, edit, remove, thumbnails, player.

Used by the Video library page and the Video Search page (no duplicated code).
Videos are stored permanently in data/uploads/videos/, their details in videos.json.
"""
from __future__ import annotations

import math
from datetime import date, datetime
from pathlib import Path

import cv2
import streamlit as st

from core import image_ops as ops
from core import storage
from core import video_search as vs
from i18n import t
from ui import common as ui
from ui.video_form import clear_form, details_form


# ---------------------------------------------------------------- info, labels, thumbnails
@st.cache_data(show_spinner=False)
def _probe(path: str, mtime: float) -> dict | None:
    try:
        info = vs.probe_video(Path(path))
    except ValueError:
        return None
    return {"fps": info.fps, "frames": info.frame_count, "w": info.width, "h": info.height,
            "duration": info.duration, "fourcc": info.fourcc,
            "playable": vs.browser_playable(Path(path).suffix, info.fourcc)}


def video_info(name: str) -> dict | None:
    """Technical data of a stored video (cached until the file changes); None if unreadable."""
    p = storage.UPLOAD_VIDEO_DIR / name
    return _probe(str(p), p.stat().st_mtime) if p.is_file() else None


def video_title(name: str, meta: dict | None = None) -> str:
    """The name entered by the user, or the file name."""
    m = meta if meta is not None else storage.load_video_meta().get(name, {})
    return m.get("title") or name


def fmt_date(iso: str | None) -> str:
    return date.fromisoformat(iso).strftime("%d/%m/%Y") if iso else "–"


@st.cache_data(show_spinner=False, max_entries=256)
def _thumb(path: str, mtime: float) -> bytes | None:
    frame = vs.read_frame_at(Path(path), 1.0) if Path(path).is_file() else None
    if frame is None:
        frame = vs.read_frame_index(Path(path), 0)
    if frame is None:
        return None
    ok, buf = cv2.imencode(".jpg", ops.resize_max_side(frame, 480), [cv2.IMWRITE_JPEG_QUALITY, 80])
    return buf.tobytes() if ok else None


def thumbnail(name: str) -> bytes | None:
    """JPEG preview (frame at 1 s) of a stored video."""
    p = storage.UPLOAD_VIDEO_DIR / name
    return _thumb(str(p), p.stat().st_mtime) if p.is_file() else None


# ---------------------------------------------------------------- selection for the search
def selected() -> set[str]:
    """Videos ticked for the next search (kept while the app runs)."""
    return st.session_state.setdefault("search_selected", set())


def select_only(name: str) -> None:
    st.session_state["search_selected"] = {name}
    st.session_state["ps_init"] = True       # keep this choice (no "select all" on the first visit)


# ---------------------------------------------------------------- remove
def remove_video(name: str) -> None:
    """Delete a stored video, its details, its snapshots and its results."""
    ss = st.session_state
    storage.remove_video(name)
    selected().discard(name)
    m, d = ss.matches, ss.detections
    if not m.empty:
        m = m[m["video"] != name].reset_index(drop=True)
    if not d.empty:
        d = d[d["video"] != name].reset_index(drop=True)
    ui.set_results(m, d, ss.summary or {})


# ---------------------------------------------------------------- upload with required details
def upload_videos(key: str) -> None:
    """File uploader + a details form per file; files are stored only after 'Save videos'.

    Newly saved videos are ticked for the next search.
    """
    ss = st.session_state
    gen_key = f"{key}_gen"
    ss.setdefault(gen_key, 0)
    uploads = st.file_uploader(t("search.upload"), type=["mp4", "avi"], accept_multiple_files=True,
                               key=f"{key}_up_{ss[gen_key]}_{ss.uploader_gen}",
                               help=t("search.upload_help", mb=storage.MAX_VIDEO_MB))
    for msg in ss.pop(f"{key}_errors", []):
        st.error(msg)
    if ss.pop(f"{key}_saved", 0):
        st.success(t("lib.saved_ok"))
    if not uploads:
        return
    st.markdown(f"##### {t('meta.title')}")
    st.caption(t("meta.note"))
    units = storage.known_unit_ids()
    pending = []
    for up in uploads:
        with st.container(border=True):
            st.markdown(f":material/movie: **{up.name}** · {up.size / 1e6:.1f} MB")
            pending.append((up, details_form(f"new_{up.file_id}", {"title": Path(up.name).stem}, units)))
    if not st.button(t("meta.save"), type="primary", icon=":material/save:", key=f"{key}_save"):
        return
    bad = [(up.name, storage.validate_video_meta(m)) for up, m in pending]
    bad = [(n, miss) for n, miss in bad if miss]
    if bad:
        for name, miss in bad:
            st.error(t("meta.missing", name=name, fields=", ".join(t(f"meta.f.{f}") for f in miss)))
        return
    errors, saved = [], 0
    for up, meta in pending:
        try:
            path = storage.save_upload(up.getvalue(), up.name, storage.UPLOAD_VIDEO_DIR,
                                       storage.VIDEO_EXTS, storage.MAX_VIDEO_MB)
        except storage.UploadError as err:
            errors.append(f"{up.name}: {t('err.' + err.code, mb=storage.MAX_VIDEO_MB)}")
            continue
        try:
            vs.probe_video(path)
        except ValueError:
            path.unlink(missing_ok=True)
            errors.append(t("err.bad_video", name=up.name))
            continue
        storage.save_video_meta(path.name, {**meta, "original_name": up.name, "size_bytes": up.size,
                                            "uploaded_at": datetime.now().isoformat(timespec="seconds")})
        selected().add(path.name)
        clear_form(f"new_{up.file_id}")
        saved += 1
    ss[f"{key}_errors"], ss[f"{key}_saved"] = errors, saved
    ss[gen_key] += 1          # new key = empty uploader, so the files are not saved twice
    st.rerun()


def edit_details(name: str, key: str) -> None:
    """Edit form for the details of one stored video (also for videos stored without details)."""
    d = storage.load_video_meta().get(name, {})
    meta = details_form(f"edit_{name}", {**d, "title": d.get("title") or Path(name).stem},
                        storage.known_unit_ids())
    if st.button(t("meta.save_changes"), icon=":material/save:", key=f"{key}_save_{name}"):
        miss = storage.validate_video_meta(meta)
        if miss:
            st.error(t("meta.missing", name=name, fields=", ".join(t(f"meta.f.{f}") for f in miss)))
        else:
            storage.save_video_meta(name, {**d, **meta})
            st.toast(t("meta.saved"), icon=":material/check:")
            st.rerun()


# ---------------------------------------------------------------- player
def video_player(path: Path, start_s: float = 0.0, key: str = "player", end_s: float | None = None) -> None:
    """Play a stored video from `start_s` (and, for a clip, until `end_s`, looping).

    Browsers only play MP4 with H.264/VP9/AV1; for other videos (e.g. AVI) a time slider shows
    the frame at the chosen time instead (limited to the clip when `end_s` is given)."""
    path = Path(path)
    if not path.is_file():
        st.info(t("res.video_missing"))
        return
    info = video_info(path.name) if path.parent.resolve() == storage.UPLOAD_VIDEO_DIR.resolve() \
        else _probe(str(path), path.stat().st_mtime)
    if info is None:
        st.error(t("err.bad_video", name=path.name))
        return
    if info["playable"]:
        if end_s is not None and end_s > start_s:
            st.video(str(path), start_time=int(start_s), end_time=int(math.ceil(end_s)), loop=True)
        else:
            st.video(str(path), start_time=int(start_s))
        return
    st.caption(t("player.frames_only", codec=info["fourcc"] or "?"))
    last = round(max(0.0, info["duration"] - 1.0 / info["fps"]), 1)
    if end_s is not None:                       # a clip: slider limited to the clip
        lo, hi = min(round(float(start_s), 1), last), min(round(float(end_s), 1), last)
        first = lo
    else:                                       # the whole video, starting at start_s
        lo, hi = 0.0, last
        first = min(round(float(start_s), 1), last)
    if hi > lo:
        ts = st.slider(t("player.time"), lo, hi, first, step=0.1, format="%.1f s",
                       key=f"{key}_t_{path.name}_{int(start_s * 10)}")
    else:                                       # one frame only: nothing to slide
        ts = lo
    frame = vs.read_frame_at(path, ts)
    if frame is not None:
        st.image(ui.rgb(ops.resize_max_side(frame, 960)), caption=vs.format_timestamp(ts), width="stretch")
