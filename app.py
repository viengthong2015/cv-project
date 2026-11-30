"""Multi-Video Face Search System - entry point and Home page.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import streamlit as st

from core import faces as fc
from core import video_search as vs
from i18n import t
from ui import common as ui
from ui.presentation import presentation_button

st.set_page_config(page_title="Face Search CV", page_icon="🔎", layout="wide",
                   initial_sidebar_state="expanded")
ui.init_state()
ui.inject_css()

# (topic number, page key, used in the real pipeline?)
COVERAGE = [
    (1, "nav.lab", False), (2, "nav.lab", True), (3, "nav.lab", True), (4, "nav.lab", False),
    (5, "nav.lab", True), (6, "nav.lab", True), (7, "nav.lab", False), (8, "nav.lab", False),
    (9, "nav.lab", True), (10, "nav.lab", False), (11, "nav.lab", True), (12, "nav.lab", False),
    (13, "nav.lab", False), (14, "nav.lab", False), (15, "nav.search", True), (16, "nav.search", True),
]


def home_page() -> None:
    """Project description, summary cards and 'How to use'."""
    st.markdown(f'<div class="fs-hero"><h1>{t("home.title")}</h1><p>{t("home.desc")}</p></div>',
                unsafe_allow_html=True)
    ui.topic_badges([15, 16], star=(15, 16))
    ui.require_models()

    ss = st.session_state
    summary, matches = ss.summary or {}, ss.matches
    n_accepted = 0
    if not matches.empty:
        n_accepted, _ = vs.count_by_status(matches["score_pct"].tolist(), ss.accept_pct, ss.possible_pct)
    cards = [
        (str(summary.get("videos", 0)), t("home.card.videos")),
        (str(summary.get("faces", 0)), t("home.card.faces")),
        (str(n_accepted), t("home.card.matches", pct=ss.accept_pct)),
        (t("home.seconds", s=f'{summary.get("seconds", 0):.1f}'), t("home.card.time")),
    ]
    for col, (value, label) in zip(st.columns(4), cards):
        col.markdown(ui.card(value, label), unsafe_allow_html=True)
    if not summary:
        st.caption(t("home.cards_empty"))

    st.write("")
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader(t("home.howto"))
        steps = "".join(f"<li><b>{t(f'home.step{i}.title')}</b><br>{t(f'home.step{i}.text')}</li>"
                        for i in range(1, 6))
        st.markdown(f'<ol class="fs-steps">{steps}</ol>', unsafe_allow_html=True)
    with right:
        st.subheader(t("home.about"))
        st.write(t("home.about.text"))
        st.markdown(f'<div class="fs-note">{t("home.privacy")}</div>', unsafe_allow_html=True)
        presentation_button("pres_home")
        with st.expander(t("home.coverage"), icon=":material/checklist:"):
            st.caption(t("home.coverage.note"))
            st.dataframe(
                [{t("cov.topic"): ui.topic_label(n), t("cov.page"): t(page), t("cov.pipeline"): "★" if star else ""}
                 for n, page, star in COVERAGE],
                hide_index=True, width="stretch")
    st.caption(t("home.models", det=fc.YUNET_FILE, rec=fc.SFACE_FILE))


PAGES = [
    st.Page(home_page, title=t("nav.home"), icon=":material/home:", default=True),
    st.Page("pages/reference.py", title=t("nav.reference"), icon=":material/face:", url_path="reference"),
    st.Page("pages/library.py", title=t("nav.library"), icon=":material/video_library:", url_path="library"),
    st.Page("pages/search.py", title=t("nav.search"), icon=":material/person_search:", url_path="search"),
    st.Page("pages/results.py", title=t("nav.results"), icon=":material/table_chart:", url_path="results"),
    st.Page("pages/dashboard.py", title=t("nav.dashboard"), icon=":material/dashboard:", url_path="dashboard"),
    st.Page("pages/lab.py", title=t("nav.lab"), icon=":material/science:", url_path="lab"),
]
# Opened by the 🎤 Presentation button when the app runs online; not listed in the sidebar menu.
SLIDES_PAGE = st.Page("pages/presentation.py", title=t("nav.presentation"), icon=":material/slideshow:",
                      url_path="presentation")
page = st.navigation(PAGES + [SLIDES_PAGE], position="hidden")
goto = st.session_state.pop("_goto", None)  # see ui.common.require_shell()
if goto:
    st.switch_page(goto)

with st.sidebar:
    ui.language_selector()
    st.markdown(f"### {t('app.short')}")
    for p in PAGES:
        st.page_link(p)
    presentation_button("pres_sidebar")
    st.divider()

page.run()
