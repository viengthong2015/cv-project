"""Page 4 - Results: a header (which search, live counts) and four tabs:
review the matches, matching settings, appearances, export & data."""
from __future__ import annotations

import html

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from core import face_registry as reg
from core import faces as fc
from core import storage
from core import video_search as vs
from i18n import t
from ui import common as ui
from ui import person
from ui.evidence import show_evidence
from ui.videos import video_player

ui.require_shell("pages/results.py")  # run inside app.py (language, sidebar, state)

ss = st.session_state
ui.page_header("res.title", "res.intro", [15, 16], star=(15, 16))
matches: pd.DataFrame = ss.matches
dets: pd.DataFrame = ss.detections
summary: dict = ss.summary or {}
STATUSES = ["accepted", "review"]


def delete_zone() -> None:
    """Delete every upload, result, snapshot and registered face (with a confirmation)."""
    with st.popover(t("res.delete_all"), icon=":material/delete_forever:"):
        st.write(t("res.delete_text"))
        if st.button(t("res.delete_confirm"), type="primary", key="res_delete_yes"):
            ui.delete_everything()
            st.session_state["_deleted"] = True
            st.rerun()


def ref_text(value) -> str:
    """'#2' = reference photo 2 matched; '–' for results of the older one-photo version."""
    n = vs.ref_number(value)
    return f"#{n}" if n else "–"


if ss.pop("_deleted", False):
    st.success(t("res.deleted"))

if matches.empty and dets.empty and not summary.get("videos"):
    st.info(t("res.empty"))
    st.page_link("pages/search.py", label=t("res.go_search"), icon=":material/person_search:")
    delete_zone()
    st.stop()

accept, possible = ss.accept_pct, ss.possible_pct
videos_all = [v["video"] for v in summary.get("per_video", [])] or sorted(matches["video"].unique().tolist())
det_scores = dets["score_pct"].tolist() if not dets.empty else []
review_label = {"": "—", "correct": t("res.review.correct"), "wrong": t("res.review.wrong")}


# ---------------------------------------------------------------- header: which search + live counts
def header() -> None:
    who = (summary.get("target") or {}).get("label") or "–"
    when = summary.get("finished", "").replace("T", " ")[:16] or "–"
    n_acc, n_rev = vs.count_by_status(matches["score_pct"].tolist() if not matches.empty else [], accept, possible)
    with st.container(border=True, key="res_head"):
        left, right = st.columns([3, 2], vertical_alignment="center")
        left.markdown(f"**{html.escape(t('res.head_search', who=who))}**  \n"
                      f":material/schedule: {t('res.head_meta', when=when, v=summary.get('videos', len(videos_all)))}")
        right.markdown(
            f'<div class="fs-head-counts"><span class="fs-chip accepted">{html.escape(t("res.n_accepted", n=n_acc))}</span>'
            f'<span class="fs-chip review">{html.escape(t("res.n_review", n=n_rev))}</span>'
            f'<div class="fs-muted">{html.escape(t("res.head_thr", a=accept, p=possible))}</div></div>',
            unsafe_allow_html=True)


def matches_at_thresholds(order: str = "desc") -> pd.DataFrame:
    """Matches with a status at the current thresholds (accepted + to review), sorted by match %."""
    return vs.matches_at_thresholds(matches, accept, possible, order)


def _sync_hidden_videos() -> None:
    ss["p_res_hidden_videos"] = ui.hidden_videos(videos_all, ss["w_res_videos"])


# ---------------------------------------------------------------- tab 1: review the matches
def review_tab() -> None:
    if matches.empty:
        st.info(t("res.no_matches"))
        show_evidence(matches, dets, summary, accept, possible, key="ev_results", title=False)
        return
    f1, f2, f3 = st.columns([3, 3, 2])
    # the filter remembers the REMOVED videos, so videos of a newer search are always shown
    ss["w_res_videos"] = ui.shown_videos(videos_all, ss.get("p_res_hidden_videos", []))
    sel_videos = f1.multiselect(t("res.filter_video"), videos_all, key="w_res_videos", on_change=_sync_hidden_videos)
    with f2:
        sel_status = ui.persistent(st.multiselect, t("res.filter_status"), "res_status", STATUSES,
                                   per_lang=True, options=STATUSES, format_func=ui.status_text)
    with f3:
        order = ui.persistent(st.radio, t("res.sort"), "res_sort", "desc", per_lang=True, options=["desc", "asc"],
                              format_func=lambda o: t(f"res.sort.{o}"), horizontal=True)
    view = matches_at_thresholds(order)
    view = view[view["video"].isin(sel_videos) & view["status"].isin(sel_status)]
    ref_col = [ref_text(v) for v in (view["ref_no"] if "ref_no" in view.columns else [None] * len(view))]
    show = pd.DataFrame({
        "snap": [ui.thumb_data_uri(str(p)) for p in view["face_crop"]],
        "video": view["video"], "timestamp": view["timestamp"], "frame": view["frame"],
        "score": view["score_pct"], "ref": ref_col, "status": [ui.status_text(s) for s in view["status"]],
        "review": [review_label.get(str(r), "—") for r in view["review"]],
    }, index=view.index)
    st.caption(t("res.table_hint", n=len(show)))
    event = st.dataframe(
        show, hide_index=True, width="stretch", height=min(420, 40 + 35 * max(len(show), 1)), key="res_sel_table",
        on_select="rerun", selection_mode="single-row",
        column_config={
            "snap": st.column_config.ImageColumn(t("col.snapshot"), width="small"),
            "video": st.column_config.TextColumn(t("col.video")),
            "timestamp": st.column_config.TextColumn(t("col.timestamp")),
            "frame": st.column_config.NumberColumn(t("col.frame"), format="%d"),
            "score": st.column_config.ProgressColumn(t("col.match"), min_value=0, max_value=100, format="%.1f%%"),
            "ref": st.column_config.TextColumn(t("col.ref_photo"), help=t("res.ref_help")),
            "status": st.column_config.TextColumn(t("col.status")),
            "review": st.column_config.TextColumn(t("col.review")),
        })
    rows = event.selection.rows if event is not None else []
    if rows and rows[0] < len(show):
        selected_match(show.index[rows[0]], view)
    else:
        st.caption(t("res.select_hint"))


def selected_match(idx, view: pd.DataFrame) -> None:
    """Frame with the face box, the video from that moment, the matched reference photo, review buttons."""
    r = matches.loc[idx]
    status = view.loc[idx, "status"]
    with st.container(border=True, key="res_detail"):
        st.markdown(f"##### {t('res.detail', video=r['video'], ts=r['timestamp'])}")
        d1, d2 = st.columns(2, gap="large")
        frame = cv2.imread(str(storage.from_rel(str(r["snapshot"]))))
        if frame is not None:
            box = np.zeros((1, 15), np.float32)
            box[0, :4] = [r["x"], r["y"], r["w"], r["h"]]
            d1.image(ui.rgb(fc.draw_face_boxes(frame, box, colors=[fc.STATUS_COLORS[status]],
                                               labels=[f"{r['score_pct']:.0f}%"], landmarks=False)),
                     caption=t("res.frame_caption", f=int(r["frame"]), s=f"{r['score_pct']:.1f}"),
                     width="stretch")
        else:
            d1.warning(t("res.no_snapshot"))
        with d2:
            video_player(storage.UPLOAD_VIDEO_DIR / str(r["video"]), float(r["time_s"]), key="res_player")
            st.caption(t("res.video_from", ts=r["timestamp"]))
            c1, c2 = st.columns([1, 3], vertical_alignment="center")
            n_ref = vs.ref_number(r.get("ref_no"))
            ref_img = storage.ref_photo_path(n_ref) if n_ref else None
            if ref_img is not None and ref_img.is_file():
                c1.image(str(ref_img), width=80, caption=t("res.matched_ref", n=n_ref))
            c2.markdown(ui.status_text(status) + f" · **{r['score_pct']:.1f}%**")

            def set_review(value: str, idx=idx) -> None:
                m = ss.matches.copy()
                m.loc[idx, "review"] = value
                ui.set_results(m, ss.detections, ss.summary)

            if status == "review":
                st.write(t("res.review_q"))
                b1, b2, b3 = st.columns(3)
                b1.button(t("res.review.correct"), on_click=set_review, args=("correct",), width="stretch")
                b2.button(t("res.review.wrong"), on_click=set_review, args=("wrong",), width="stretch")
                b3.button(t("res.review.clear"), on_click=set_review, args=("",), width="stretch")


# ---------------------------------------------------------------- tab 2: matching settings
def settings_tab() -> None:
    left, right = st.columns([2, 3], gap="large")
    with left:
        ui.threshold_controls("results", det_scores)
        at_search = summary.get("possible_pct_at_search")
        if at_search is not None and ss.possible_pct < at_search:
            st.info(t("res.below_search", p=f"{at_search:.0f}"))
    with right:
        st.markdown(f"#### {t('res.histogram')}")
        st.caption(t("res.histogram_note"))
        if det_scores:
            ui.score_histogram(dets, ss.accept_pct, ss.possible_pct, height=300)
        else:
            st.info(t("ev.no_faces"))


# ---------------------------------------------------------------- tab 3: appearances
def appearances_tab() -> None:
    st.markdown(f"#### {t('res.per_video')}")
    table = vs.summarize_per_video(matches, accept, possible, videos=videos_all, detections=dets)
    names = {"video": t("col.video"), "appearances": t("col.appearances"),
             "to_review": t("col.to_review"), "best_pct": t("col.best")}
    left, right = st.columns([3, 2], gap="large")
    left.dataframe(table.rename(columns=names), hide_index=True, width="stretch",
                   column_config={t("col.best"): st.column_config.NumberColumn(format="%.1f%%")})
    if not table.empty and int(table[["appearances", "to_review"]].to_numpy().sum()) > 0:
        chart = table.set_index("video")[["appearances", "to_review"]].rename(columns=names)
        right.bar_chart(chart, stack=False, color=["#1E8E5A", "#D9730D"], height=220,
                        x_label=t("col.video"), y_label=t("chart.count"))
    st.markdown(f"#### {t('res.appearances')}")
    acc_rows = matches_at_thresholds()
    acc_rows = acc_rows[acc_rows["status"] == "accepted"] if not acc_rows.empty else acc_rows
    app_rows = []
    for name in videos_all:
        part = acc_rows[acc_rows["video"] == name] if not acc_rows.empty else acc_rows
        for g in vs.group_appearances(part["time_s"].tolist(), part["score_pct"].tolist()) if not part.empty else []:
            app_rows.append({t("col.video"): name, t("col.start"): vs.format_timestamp(g["start"]),
                             t("col.end"): vs.format_timestamp(g["end"]),
                             t("col.best"): g["best"], t("col.count"): g["count"]})
    if app_rows:
        st.dataframe(pd.DataFrame(app_rows), hide_index=True, width="stretch",
                     column_config={t("col.best"): st.column_config.NumberColumn(format="%.1f%%")})
        st.caption(t("res.appearances_note", gap=vs.GROUP_GAP_S))
    else:
        st.caption(t("res.no_appearances"))


# ---------------------------------------------------------------- tab 4: export & data
def data_tab() -> None:
    left, right = st.columns(2, gap="large")
    with left.container(border=True, key="res_export"):
        st.markdown(f"##### :material/download: {t('res.export_title')}")
        st.caption(t("res.export_note"))
        view = matches_at_thresholds()
        if view.empty:
            st.caption(t("res.no_matches"))
        else:
            export = pd.DataFrame({
                t("col.video"): view["video"], t("col.timestamp"): view["timestamp"], t("col.time_s"): view["time_s"],
                t("col.frame"): view["frame"], t("col.match"): view["score_pct"],
                t("col.ref_photo"): [ref_text(v) for v in (view["ref_no"] if "ref_no" in view.columns
                                                          else [None] * len(view))],
                t("col.status"): [t("status." + s) for s in view["status"]],
                t("col.review"): [review_label.get(str(r), "") for r in view["review"]],
                t("col.snapshot"): view["snapshot"],
            })
            # every row starts with the searched person as registered in Reference Face
            face = person.searched_face(summary.get("target") or {}, reg.load_faces())
            export = person.with_person_columns(export, person.export_columns(face))
            st.download_button(t("res.export"), data=storage.to_csv_bytes(export),
                               file_name=person.export_file_name("face_search_results", (face or {}).get("face_id", "")),
                               mime="text/csv", icon=":material/download:")
    with right.container(border=True, key="res_delete"):
        st.markdown(f"##### :material/delete_forever: {t('res.delete_all')}")
        st.caption(t("res.delete_note"))
        delete_zone()


header()
tab, box = ui.page_tabs("res", [
    ("matches", t("res.tab.matches"), ":material/fact_check:"),
    ("settings", t("res.tab.settings"), ":material/tune:"),
    ("appearances", t("res.tab.appearances"), ":material/timeline:"),
    ("data", t("res.tab.data"), ":material/download:"),
])
with box:
    {"matches": review_tab, "settings": settings_tab, "appearances": appearances_tab, "data": data_tab}[tab]()
