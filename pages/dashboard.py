"""Page - Dashboard: the findings of the last search. A header (who was searched, filters) and five tabs:
overview, tracking map, matching clips, charts, all videos."""
from __future__ import annotations

import re
from datetime import date

import pandas as pd
import streamlit as st

from core import face_registry as reg
from core import report as rp
from core import storage
from core import video_search as vs
from i18n import t
from ui import common as ui
from ui import tiles
from ui.evidence import show_evidence
from ui.person import export_columns, export_file_name, person_facts, searched_face, with_person_columns
from ui.tracking import tracking_section

ui.require_shell("pages/dashboard.py")  # run inside app.py (language, sidebar, state)

ss = st.session_state
STATUS_DOT = {"found": "🟢", "review": "🟠", "not_found": "⚪"}

ui.page_header("dash.title", "dash.intro", [15, 16], star=(15, 16))
flash = ss.pop("_dash_flash", None)
flash_box = st.container()          # always present, so the layout below never shifts (keeps the map open)
if flash:
    flash_box.success(flash, icon=":material/check_circle:")


def fmt_date(iso: str) -> str:
    """'2026-11-28' -> '28/11/2026' ('–' if empty)."""
    return date.fromisoformat(iso).strftime("%d/%m/%Y") if iso else "–"


def status_label(s: str) -> str:
    return f"{STATUS_DOT[s]} {t('dash.status.' + s)}"


def ref_photos() -> list[str]:
    """data/results/ref_1.jpg, ref_2.jpg ... saved with the last search, in photo order."""
    files = storage.RESULTS_DIR.glob("ref_*.jpg")
    return [str(p) for p in sorted(files, key=lambda p: int(re.sub(r"\D", "", p.stem) or 0))]


summary = ss.summary or {}
existing = {p.name for p in storage.list_videos()}
per_video = [v for v in summary.get("per_video", []) if v["video"] in existing]
if not per_video:
    st.info(t("dash.empty"))
    st.page_link("pages/search.py", label=t("res.go_search"), icon=":material/person_search:")
    st.stop()

accept, possible = ss.accept_pct, ss.possible_pct
ui.stepper([t("ps.s1"), t("ps.s2"), t("ps.s3")], current=2)
rep_all = rp.video_report(per_video, ss.matches, ss.detections, storage.load_video_meta(), accept, possible)

# ---------------------------------------------------------------- header: who was searched + filters
who = summary.get("target") or {}
with st.container(border=True, key="dash_head"):
    c1, c2, c3 = st.columns([1, 7, 2], vertical_alignment="center")
    face_img = storage.RESULTS_DIR / "target_face.jpg"
    if face_img.is_file():
        c1.image(str(face_img), width=84)
    refs = ref_photos()
    n_refs = int(who.get("n_refs") or len(refs) or 1)
    when = summary.get("finished", "").replace("T", " ")[:16]
    with c2:
        st.markdown(f"**{t('dash.searched_for', who=who.get('label') or who.get('source') or '–')}**  \n"
                    f":material/schedule: {t('dash.head_meta', when=when, v=len(per_video), n=n_refs)}")
        if len(refs) > 1:
            st.image(refs, width=40)
        # everything registered about the person (current values from Reference Face)
        face = reg.load_faces().get(who.get("face_id", "")) if who.get("face_id") else None
        if face:
            facts = person_facts(face)
            half = (len(facts) + 1) // 2
            left, right = st.columns(2, gap="medium")
            left.markdown(tiles.facts_html(facts[:half]), unsafe_allow_html=True)
            right.markdown(tiles.facts_html(facts[half:]), unsafe_allow_html=True)
        elif who.get("face_id"):
            st.caption(t("dash.person_deleted"))
        else:
            st.caption(t("dash.person_unregistered"))
    c3.page_link("pages/search.py", label=t("dash.new_search"), icon=":material/person_search:")
    units = sorted({u for u in rep_all["unit_id"] if u})
    dates = sorted({d for d in rep_all["date"] if d})
    f1, f2, f3 = st.columns([2, 2, 3], vertical_alignment="bottom")
    sel_units = f1.multiselect(t("dash.filter_unit"), units, default=units, key="dash_units") if units else []
    date_range = None
    if dates:
        d0, d1 = date.fromisoformat(dates[0]), date.fromisoformat(dates[-1])
        date_range = f2.date_input(t("dash.filter_date"), value=(d0, d1), min_value=d0, max_value=d1,
                                   format="DD/MM/YYYY", key="dash_dates")
    f3.caption(t("dash.thresholds", a=accept, p=possible))

rep = rep_all
if units and set(sel_units) != set(units):
    rep = rep[rep["unit_id"].isin(sel_units)]
if date_range and len(date_range) == 2:
    lo, hi = date_range[0].isoformat(), date_range[1].isoformat()
    rep = rep[(rep["date"] == "") | ((rep["date"] >= lo) & (rep["date"] <= hi))]
if rep.empty:
    st.warning(t("dash.no_match_filter"))
    st.stop()
rep = rep.reset_index(drop=True)
m_all, d_all = ss.matches, ss.detections
m_rep = m_all[m_all["video"].isin(rep["video"])] if not m_all.empty else m_all
d_rep = d_all[d_all["video"].isin(rep["video"])] if not d_all.empty else d_all


# ---------------------------------------------------------------- tab 1: overview
def overview_tab() -> None:
    k = rp.key_findings(rep)
    cards = [
        (str(k["videos"]), t("dash.card.videos")),
        (f"{k['found']} / {k['videos']}", t("dash.card.found")),
        (str(k["appearances"]), t("dash.card.appearances")),
        (str(int(rep["to_review"].sum())), t("dash.card.review")),
        (f"{int(rep['faces'].sum()):,}", t("dash.card.faces")),
        (f"{k['best_pct']:.1f}%" if k["best_pct"] is not None else "–", t("dash.card.best")),
    ]
    for col, (value, label) in zip(st.columns(len(cards)), cards):
        col.markdown(ui.card(value, label), unsafe_allow_html=True)
    st.write("")
    left, right = st.columns([3, 2], gap="large")
    with left.container(border=True, key="dash_findings"):
        st.markdown(f"##### :material/insights: {t('dash.findings')}")
        lines = []
        if k["found"]:
            lines.append(t("dash.f.found", found=k["found"], videos=k["videos"], appearances=k["appearances"]))
        else:
            lines.append(t("dash.f.none", videos=k["videos"]))
        if k["first_title"]:
            lines.append(t("dash.f.first", title=k["first_title"], date=fmt_date(k["first_date"]),
                           time=vs.format_timestamp(k["first_time_s"])))
        if k["best_title"] is not None:
            lines.append(t("dash.f.best", pct=f"{k['best_pct']:.1f}", title=k["best_title"]))
        if k["review"]:
            lines.append(t("dash.f.review", n=k["review"]))
        if k["units_found"]:
            lines.append(t("dash.f.units", units=", ".join(k["units_found"])))
        lines.append(t("dash.f.settings", a=accept, p=possible))
        st.markdown("\n".join(f"- {line}" for line in lines))
    with right.container(border=True, key="dash_where"):
        st.markdown(f"##### :material/location_on: {t('dash.where_found')}")
        rows = [t("dash.where_row", dot=STATUS_DOT[r.status], title=r.title, date=fmt_date(r.date),
                  unit=r.unit_id or "–", apps=int(r.appearances), best=f"{r.best_pct:.1f}")
                for r in rep.itertuples()]
        st.markdown("\n".join(f"- {row}" for row in rows))


# ---------------------------------------------------------------- tab 4: charts
def charts_tab() -> None:
    st.markdown(f"#### {t('dash.per_video')}")
    labels = [f"{ti} ({v})" if (rep["title"] == ti).sum() > 1 else ti for ti, v in zip(rep["title"], rep["video"])]
    measures = [t("col.appearances"), t("col.to_review")]
    long = pd.DataFrame({"video": labels * 2, "measure": [measures[0]] * len(rep) + [measures[1]] * len(rep),
                         "count": list(rep["appearances"]) + list(rep["to_review"])})
    st.vega_lite_chart(long, {
        "height": {"step": 26}, "mark": {"type": "bar", "cornerRadiusEnd": 2},
        "encoding": {
            "y": {"field": "video", "type": "nominal", "sort": labels, "title": None,
                  "axis": {"labelLimit": 220}},
            "yOffset": {"field": "measure", "sort": measures},
            "x": {"field": "count", "type": "quantitative", "title": t("chart.count"),
                  "axis": {"tickMinStep": 1, "format": "d"}},
            "color": {"field": "measure", "type": "nominal", "title": None,
                      "legend": {"orient": "top", "direction": "horizontal"},
                      "scale": {"domain": measures, "range": ["#1E8E5A", "#D9730D"]}},
        },
    }, width="stretch")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown(f"#### {t('dash.by_unit')}")
        u = rp.unit_summary(rep)
        u["unit_id"] = u["unit_id"].replace("", "–")
        st.bar_chart(u.set_index("unit_id")[["found", "review", "not_found"]].rename(columns={
            "found": t("dash.status.found"), "review": t("dash.status.review"),
            "not_found": t("dash.status.not_found")}),
            color=["#1E8E5A", "#D9730D", "#8A90A2"], height=280, x_label=t("col.unit"), y_label=t("chart.videos"))
    with c2:
        st.markdown(f"#### {t('dash.by_date')}")
        d = rp.date_summary(rep)
        d["date"] = [fmt_date(x) for x in d["date"]]
        st.bar_chart(d.set_index("date")[["videos", "appearances"]].rename(columns={
            "videos": t("chart.videos"), "appearances": t("col.appearances")}),
            stack=False, color=["#3B4FA8", "#1E8E5A"], height=280, x_label=t("col.date"), y_label=t("chart.count"))


# ---------------------------------------------------------------- tab 5: all videos
def videos_tab() -> None:
    table = pd.DataFrame({
        t("col.title"): rep["title"], t("col.file"): rep["video"], t("col.date"): [fmt_date(x) for x in rep["date"]],
        t("col.unit"): [u or "–" for u in rep["unit_id"]],
        t("col.location"): [f"{a:.5f}, {b:.5f}" if pd.notna(a) and pd.notna(b) else "–"
                            for a, b in zip(rep["lat"], rep["lng"])],
        t("col.duration"): [vs.format_timestamp(x) for x in rep["duration_s"]], t("col.faces"): rep["faces"],
        t("col.appearances"): rep["appearances"], t("col.to_review"): rep["to_review"], t("col.best"): rep["best_pct"],
        t("col.first_seen"): [vs.format_timestamp(x) if pd.notna(x) else "–" for x in rep["first_seen_s"]],
        t("col.result"): [status_label(s) for s in rep["status"]],
    })
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={t("col.best"): st.column_config.NumberColumn(format="%.1f%%")})
    b1, b2 = st.columns([1, 3], vertical_alignment="center")
    face = searched_face(who, reg.load_faces())     # every row starts with the searched person (Reference Face)
    b1.download_button(t("dash.export"), data=storage.to_csv_bytes(with_person_columns(table, export_columns(face))),
                       file_name=export_file_name("face_search_dashboard", (face or {}).get("face_id", "")),
                       mime="text/csv", icon=":material/download:", help=t("dash.export_help"))
    b2.page_link("pages/results.py", label=t("dash.go_results"), icon=":material/table_chart:")


tab, box = ui.page_tabs("dash", [
    ("overview", t("dash.tab.overview"), ":material/insights:"),
    ("map", t("dash.tab.map"), ":material/map:"),
    ("clips", t("dash.tab.clips"), ":material/movie:"),
    ("charts", t("dash.tab.charts"), ":material/bar_chart:"),
    ("videos", t("dash.tab.videos"), ":material/table_rows:"),
])
with box:
    if tab == "overview":
        overview_tab()
    elif tab == "map":
        tracking_section(m_all, rep, summary, accept, possible, title=False)
    elif tab == "clips":
        show_evidence(m_rep, d_rep, summary, accept, possible, key="ev_dash", title=False)
    elif tab == "charts":
        charts_tab()
    else:
        videos_tab()
