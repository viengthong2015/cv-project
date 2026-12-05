"""Page 3 - Person Search: (1) choose the person, (2) choose the stored videos, (3) search -> dashboard."""
from __future__ import annotations

import shutil
import time
from dataclasses import asdict
from datetime import datetime

import cv2
import pandas as pd
import streamlit as st

from core import face_registry as reg
from core import faces as fc
from core import storage
from core import video_search as vs
from i18n import t
from ui import common as ui
from ui import faces_ui as fu
from ui import tiles
from ui import videos as vids
from ui.person import person_facts, person_form, village_location
from ui.video_form import clear_form

ui.require_shell("pages/search.py")  # run inside app.py (language, sidebar, state)

ss = st.session_state
MATCH_COLS = ["video", "frame", "time_s", "timestamp", "score_pct", "cosine", "x", "y", "w", "h",
              "snapshot", "face_crop", "review", "ref_no", "stamp_time"]
DET_COLS = ["video", "frame", "time_s", "score_pct", "x", "y", "w", "h", "ref_no"]
WIDTHS = [320, 480, 640, 800, 960, 1280, 1920]

if ss.pop("_goto_library", False):
    st.switch_page("pages/library.py")

ui.page_header("search.title", "search.intro", [15, 16, 2, 5, 6, 11], star=(15, 16, 2, 5, 6, 11))
if not ui.require_models():
    st.stop()
flash = ss.pop("_ps_flash", None)
flash_box = st.container()          # always present, so the layout below never shifts (keeps the map open)
if flash:
    flash_box.success(flash, icon=":material/check_circle:")

# ---------------------------------------------------------------- sidebar settings
with st.sidebar:
    st.markdown(f"**{t('search.settings')}**")
    dflt = vs.SearchSettings()                    # one place for the defaults
    interval = ui.persistent(st.slider, t("search.interval"), "interval", dflt.frame_interval, min_value=1,
                             max_value=60, help=t("search.interval_help"))
    min_face = ui.persistent(st.slider, t("search.min_face"), "min_face", dflt.min_face_size, min_value=10,
                             max_value=200, step=5, help=t("search.min_face_help"))
    width = ui.persistent(st.select_slider, t("search.width"), "width", dflt.process_width, options=WIDTHS,
                          help=t("search.width_help"))
    denoise = ui.persistent(st.toggle, t("search.denoise"), "denoise", dflt.denoise, help=t("search.denoise_help"))
    clahe = ui.persistent(st.toggle, t("search.clahe"), "clahe", dflt.clahe, help=t("search.clahe_help"))

target = ss.target
lib = storage.video_library()
chosen = vids.selected()
chosen &= {v["name"] for v in lib}               # forget videos that were deleted
if not ss.get("ps_init"):                         # first visit: every stored video is ticked
    chosen.update(v["name"] for v in lib)
    ss.ps_init = True
changing = bool(ss.get("ps_change")) or target is None
ui.stepper([t("ps.s1"), t("ps.s2"), t("ps.s3")], current=0 if changing else 1)


# ---------------------------------------------------------------- 1. who
def pick_registered(face_id: str) -> None:
    fu.set_target_from_face(reg.load_faces()[face_id])
    ss.ps_change = False


MAX_CANDIDATES = 3


def use_unregistered(sel: dict) -> None:
    fu.set_target_from_selection(sel)
    ss.ps_change = False


def identify_tab(faces: list[dict]) -> None:
    """Search by photo: who is this? Compare the chosen face with every registered person and show their
    details; then search the videos for that person (or for the face itself if nobody matches)."""
    st.caption(t("ps.identify_note"))
    sel = fu.photo_face_picker("psid")
    if sel is None:
        return
    aligned, emb = fu.embed(sel)
    accept, possible = ss.accept_pct, ss.possible_pct
    ranked = [dict(r, pct=fc.to_percent(r["similarity"])) for r in reg.identify(emb, faces)]
    found = [r for r in ranked if r["pct"] >= possible][:MAX_CANDIDATES]
    st.markdown(f"**{t('ps.identify_result')}**")
    if not faces:
        st.info(t("ps.no_registered"))
    elif not found:
        best = ranked[0]["pct"] if ranked else 0.0
        st.warning(t("ps.identify_none", n=len(faces), s=f"{best:.1f}", p=f"{possible:.0f}"))
    for i, r in enumerate(found):
        f, pct = r["face"], r["pct"]
        status = fc.match_status(pct, accept, possible)
        with st.container(border=True):
            c1, c2, c3 = st.columns([1, 4, 1.6], gap="medium")
            c1.image(ui.rgb(aligned), caption=t("ps.identify_query"), width="stretch")
            crop = reg.cover(f).get("crop")
            if crop and reg.abs_path(crop).is_file():
                c1.image(str(reg.abs_path(crop)), caption=t("ps.identify_registered", k=r["ref_no"]), width="stretch")
            with c2:
                st.markdown(f"**{reg.display_name(f)}** · {ui.status_text(status)} **{pct:.1f}%**")
                st.markdown(tiles.facts_html(person_facts(f)), unsafe_allow_html=True)
                if status == "review":
                    st.caption(t("ps.identify_review", a=f"{accept:.0f}"))
            c3.button(t("ps.identify_pick"), icon=":material/person_search:", key=f"psid_pick_{f['face_id']}",
                      type="primary" if i == 0 and status == "accepted" else "secondary", width="stretch",
                      on_click=pick_registered, args=(f["face_id"],))
    if not found or all(fc.match_status(r["pct"], accept, possible) != "accepted" for r in found):
        st.button(t("ps.identify_use_face"), icon=":material/face:", key="psid_unreg",
                  type="primary" if not found else "secondary", on_click=use_unregistered, args=(sel,),
                  help=t("ps.identify_use_face_help"))


st.markdown(f"#### {t('ps.step1')}")
if not changing:
    c1, c2, c3 = st.columns([1, 6, 2], vertical_alignment="center")
    if target.get("aligned") is not None:
        c1.image(target["aligned"], width=90)
    n_refs = len(fu.target_vectors(target))
    c2.markdown(f"**{fu.target_label(target)}**  \n{t('ps.source', file=target.get('source') or '–')}  \n"
                f":material/photo_library: {t('ps.n_refs', n=n_refs)}")
    c3.button(t("ps.change"), icon=":material/swap_horiz:", width="stretch",
              on_click=lambda: ss.update(ps_change=True))
    shown_refs = [(i, r) for i, r in enumerate(target.get("refs") or [], start=1) if r is not None]
    if len(shown_refs) > 1:                        # every reference photo the search will use
        st.image([r for _, r in shown_refs], width=64, caption=[t("ref.photo_no", k=i) for i, _ in shown_refs])
else:
    faces = reg.faces_list()
    tab_labels = [t("ps.tab_registered"), t("ps.tab_identify"), t("ps.tab_upload")]
    tab_reg, tab_id, tab_up = st.tabs(tab_labels, default=tab_labels[0] if faces else tab_labels[2])
    with tab_reg:
        if not faces:
            st.info(t("ps.no_registered"))
            st.page_link("pages/reference.py", label=t("ps.go_reference"), icon=":material/face:")
        else:
            st.caption(t("ps.pick_registered"))
            query = st.text_input(t("ref.filter_text"), key="ps_face_q", placeholder=t("ref.filter_text_ph"),
                                  icon=":material/search:").strip().lower()
            shown = [f for f in faces if not query or query in " ".join(
                [f.get("name", ""), f["face_id"], *reg.person_details(f).values()]).lower()]
            if shown:
                fu.face_cards(shown, "pscard", [(t("ps.select"), ":material/check:", pick_registered)],
                              current=(target or {}).get("face_id"))
            else:
                st.info(t("ref.no_match"))
    with tab_id:
        identify_tab(faces)
    with tab_up:
        sel = fu.photo_face_picker("ps")
        if sel is not None:
            save = st.checkbox(t("ps.save_face"), value=True, key="ps_save", help=t("ps.save_face_help"))
            details, face_id, lat, lng = {}, "", None, None
            if save:                                   # the same details as Reference Face › Register
                ss.setdefault("ps_fid", reg.next_face_id())
                with st.container(border=True):
                    st.markdown(f"**{t('ref.person_info')}**")
                    details = person_form("psp", {})
                    c1, c2 = st.columns([2, 3], gap="large")
                    with c1:
                        face_id = st.text_input(t("ref.face_id"), key="ps_fid", max_chars=30,
                                                help=t("ref.face_id_help"))
                    with c2:
                        lat, lng = village_location(details, "ps_map")
            if st.button(t("ps.use_face"), type="primary", icon=":material/check:"):
                try:
                    if save:
                        rec = fu.register_selected(sel, face_id, lat=lat, lng=lng, origin="search", details=details)
                        fu.set_target_from_face(rec)
                        ss["_ps_flash"] = t("ref.registered", who=reg.display_name(rec))
                    else:
                        fu.set_target_from_selection(sel)
                except ValueError as err:
                    st.error(t(f"ref.err.{err}", fid=face_id))
                else:
                    ss.ps_change = False
                    ss["ps_gen"] = ss.get("ps_gen", 0) + 1
                    ss.pop("ps_fid", None)                 # new Face ID + empty form next time
                    clear_form("psp")
                    st.rerun()
    if target is not None:
        st.button(t("ps.keep", who=fu.target_label(target)), icon=":material/undo:",
                  on_click=lambda: ss.update(ps_change=False))
    st.stop()                                      # step 2 appears once a person is chosen


# ---------------------------------------------------------------- 2. which videos
def _toggle(name: str) -> None:
    if ss[f"pick_{name}"]:
        chosen.add(name)
    else:
        chosen.discard(name)


def _select_all(value: bool) -> None:
    chosen.clear()
    if value:
        chosen.update(v["name"] for v in lib)


def _play(name: str) -> None:
    ss["lib_dialog"] = ("play", name)          # the library opens this video in its player dialog
    ss["_goto_library"] = True


st.markdown(f"#### {t('ps.step2')}")
if not lib:
    st.info(t("search.no_videos"))
else:
    st.caption(t("search.choose_note"))
    b1, b2, b3 = st.columns([1.2, 1.2, 4], vertical_alignment="center")
    b1.button(t("search.select_all"), icon=":material/select_all:", on_click=_select_all, args=(True,), width="stretch")
    b2.button(t("search.select_none"), icon=":material/deselect:", on_click=_select_all, args=(False,), width="stretch")
    b3.page_link("pages/library.py", label=t("search.open_library"), icon=":material/video_library:")
    widths = [0.5, 3.4, 1.3, 1.2, 1.1, 1.4, 0.9, 0.6, 0.6]
    head = st.columns(widths, vertical_alignment="center")
    for col, key in zip(head[1:], ["col.title", "col.date", "col.unit", "col.duration", "col.resolution", "col.fps"]):
        col.markdown(f"**{t(key)}**")
    for v in lib:
        name, d = v["name"], v["meta"]
        info = vids.video_info(name)
        cols = st.columns(widths, vertical_alignment="center")
        ss[f"pick_{name}"] = name in chosen
        cols[0].checkbox(t("search.pick"), key=f"pick_{name}", on_change=_toggle, args=(name,),
                         label_visibility="collapsed")
        loc = (f":material/location_on: {float(d['lat']):.4f}, {float(d['lng']):.4f} · "
               if d.get("lat") is not None and d.get("lng") is not None else "")
        extra = "" if v["has_details"] else f"  \n:orange[{t('meta.no_details')}]"
        cols[1].markdown(f"**{vids.video_title(name, d)}**  \n{loc}{name}{extra}")
        cols[2].write(vids.fmt_date(d.get("date")))
        cols[3].write(d.get("unit_id") or "–")
        if info:
            cols[4].write(vs.format_timestamp(info["duration"]))
            cols[5].write(f"{info['w']} × {info['h']}")
            cols[6].write(f"{info['fps']:.1f}")
        else:
            cols[4].write(t("err.bad_video", name=""))
        cols[7].button("", key=f"play_{name}", icon=":material/play_arrow:", help=t("search.play_help"),
                       on_click=_play, args=(name,))
        cols[8].button("", key=f"rm_{name}", icon=":material/delete:", help=t("search.remove_help"),
                       on_click=vids.remove_video, args=(name,))
    missing = [v["name"] for v in lib if not v["has_details"]]
    if missing:
        st.warning(t("meta.missing_some", n=len(missing)))
        with st.expander(t("meta.edit"), icon=":material/edit:", expanded=True):
            pick = st.selectbox(t("meta.edit_pick"), missing, key="edit_pick")
            vids.edit_details(pick, key="search_edit")

with st.expander(t("search.add_videos"), icon=":material/upload:", expanded=not lib):
    vids.upload_videos("search")

with st.expander(t("ps.match_settings", a=ss.accept_pct, p=ss.possible_pct), icon=":material/tune:"):
    det_scores = ss.detections["score_pct"].tolist() if not ss.detections.empty else []
    left, right = st.columns([3, 2], gap="large")
    with left:
        ui.threshold_controls("search", det_scores)
    with right:
        ui.topic_badges([16], star=(16,))
        ui.how_it_works([("cosine", [r"\cos\theta=\frac{\mathbf{a}\cdot\mathbf{b}}{\lVert\mathbf{a}\rVert\,\lVert\mathbf{b}\rVert}",
                                     r"\text{match \%}=\operatorname{clip}(100\cdot\cos\theta,\ 0,\ 100)"]),
                         ("yunet", []), ("pipeline", [r"t\,[\mathrm{s}]=\frac{\text{frame index}}{\text{FPS}}"])])
accept_pct, possible_pct = ss.accept_pct, ss.possible_pct

videos = [storage.UPLOAD_VIDEO_DIR / v["name"] for v in lib if v["name"] in chosen]
start = st.button(t("ps.search_n", n=len(videos), who=fu.target_label(target)), type="primary",
                  icon=":material/person_search:", disabled=not videos, width="stretch")
if not videos:
    st.caption(t("search.start_disabled"))

# ---------------------------------------------------------------- 3. search -> dashboard
if start and videos:
    st.markdown(f"#### {t('ps.step3')}")
    settings = vs.SearchSettings(frame_interval=int(interval), min_face_size=int(min_face),
                                 process_width=int(width), denoise=bool(denoise), clahe=bool(clahe),
                                 possible_pct=float(possible_pct))
    shutil.rmtree(storage.SNAPSHOT_DIR, ignore_errors=True)  # a new search replaces old snapshots
    storage.ensure_dirs()
    targets = fu.target_vectors(target)                      # (K, 128): every reference photo of the person
    det, rec = fc.get_detector(), fc.get_recognizer()
    all_m: list[dict] = []
    all_d: list[dict] = []
    per_video: list[dict] = []
    t0 = time.perf_counter()
    for path in videos:
        try:
            info = vs.probe_video(path)
        except ValueError:
            st.error(t("err.bad_video", name=path.name))
            continue
        label = vids.video_title(path.name)
        bar = st.progress(0.0, text=t("search.progress", name=label, pct=0))
        last = {"pct": -1}

        def update(frac: float, bar=bar, name=label, last=last) -> None:
            pct = int(frac * 100)
            if pct != last["pct"]:
                last["pct"] = pct
                bar.progress(frac, text=t("search.progress", name=name, pct=pct))

        res = vs.search_video(info, targets, det, rec, settings,
                              storage.snapshot_dir_for(info.name), progress_cb=update)
        bar.progress(1.0, text=t("search.done_video", name=label, n=len(res.matches), s=f"{res.seconds:.1f}"))
        all_m += res.matches
        all_d += res.detections
        per_video.append({"video": info.name, "duration_s": round(info.duration, 2),
                          "frames_processed": res.frames_processed, "faces": len(res.detections),
                          "matches": len(res.matches), "seconds": round(res.seconds, 2)})
    total = time.perf_counter() - t0
    video_s = sum(v["duration_s"] for v in per_video)
    if target.get("aligned") is not None:          # picture of the searched person for the dashboard
        cv2.imwrite(str(storage.RESULTS_DIR / "target_face.jpg"), cv2.cvtColor(target["aligned"], cv2.COLOR_RGB2BGR))
    # copies of the reference photos (ref_1.jpg ...) - written only now, together with the new results, so an
    # interrupted search never pairs the previous results with this person's photos
    storage.save_ref_photos([cv2.cvtColor(r, cv2.COLOR_RGB2BGR) if r is not None else None
                             for r in target.get("refs") or []])
    summary = {
        "videos": len(per_video), "faces": len(all_d), "matches_saved": len(all_m),
        "frames": sum(v["frames_processed"] for v in per_video), "seconds": round(total, 2),
        "video_seconds": round(video_s, 2),
        "sec_per_min": round(total / (video_s / 60), 2) if video_s else None,
        "possible_pct_at_search": float(possible_pct), "settings": asdict(settings),
        "target": {"source": target.get("source", ""), "face_no": target.get("face_no", 0),
                   "face_id": target.get("face_id", ""), "name": target.get("name", ""),
                   "label": fu.target_label(target), "n_refs": len(targets)},
        "per_video": per_video, "finished": datetime.now().isoformat(timespec="seconds"),
    }
    ui.set_results(pd.DataFrame(all_m, columns=MATCH_COLS), pd.DataFrame(all_d, columns=DET_COLS), summary)
    ss["_dash_flash"] = t("search.finished", v=len(per_video), s=f"{total:.1f}", n=len(all_m))
    st.switch_page("pages/dashboard.py")            # search completed -> results dashboard

# ---------------------------------------------------------------- last search
summary = ss.summary or {}
if summary.get("videos"):
    st.divider()
    st.caption(t("ps.last", who=(summary.get("target") or {}).get("label", "–"), v=summary["videos"],
                 when=summary.get("finished", "").replace("T", " ")))
    c1, c2 = st.columns(2)
    c1.page_link("pages/dashboard.py", label=t("search.go_dashboard"), icon=":material/dashboard:")
    c2.page_link("pages/results.py", label=t("search.go_results"), icon=":material/table_chart:")
