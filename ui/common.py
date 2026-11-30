"""Shared UI helpers: state, CSS + Lao font, sidebar, thresholds, images.

Only display logic lives here; all image/video processing is in core/.
"""
from __future__ import annotations

import base64
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from core import faces as fc
from core import storage
from core import video_search as vs
from i18n import DEFAULT_LANG, LANGUAGES, t

ROOT = Path(__file__).resolve().parent.parent
FONT_FILE = ROOT / "assets" / "fonts" / "NotoSansLao-VariableFont.ttf"

STATUS_DOT = {"accepted": "🟢", "review": "🟠", "rejected": "⚪"}

APP_CSS = """
:root { --fs-ink:#23305E; --fs-indigo:#3B4FA8; --fs-gold:#B8892B; --fs-paper:#F6F7FB;
        --fs-ok:#1E8E5A; --fs-review:#D9730D; --fs-muted:#5B6275; --fs-line:#D5DAE8; }
.stMarkdown p, .stMarkdown li { line-height: 1.7; }
h1, h2, h3 { letter-spacing: -0.01em; }
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p { color: #C9D0EA; }
/* detector-bracket card: the signature motif (corners of a YuNet box) */
.fs-card { position: relative; background: #fff; padding: 16px 18px 14px; border-radius: 3px;
  --c: var(--fs-indigo);
  background:
    linear-gradient(var(--c),var(--c)) left top / 16px 2px no-repeat,
    linear-gradient(var(--c),var(--c)) left top / 2px 16px no-repeat,
    linear-gradient(var(--c),var(--c)) right top / 16px 2px no-repeat,
    linear-gradient(var(--c),var(--c)) right top / 2px 16px no-repeat,
    linear-gradient(var(--c),var(--c)) left bottom / 16px 2px no-repeat,
    linear-gradient(var(--c),var(--c)) left bottom / 2px 16px no-repeat,
    linear-gradient(var(--c),var(--c)) right bottom / 16px 2px no-repeat,
    linear-gradient(var(--c),var(--c)) right bottom / 2px 16px no-repeat, #fff; }
.fs-card .v { font-family: Bahnschrift, 'Source Sans', 'Noto Sans Lao', sans-serif; font-size: 2.1rem;
  font-weight: 600; color: var(--fs-ink); line-height: 1.1; font-variant-numeric: tabular-nums; }
.fs-card .l { color: var(--fs-muted); font-size: 0.92rem; margin-top: 4px; }
.fs-hero { padding: 6px 0 2px; }
.fs-hero h1 { font-size: 2.6rem; margin: 0 0 6px; padding: 0; color: var(--fs-ink); }
.fs-hero p { color: var(--fs-muted); font-size: 1.08rem; max-width: 62ch; }
.fs-steps { counter-reset: s; list-style: none; padding: 0; margin: 0; }
.fs-steps li { counter-increment: s; position: relative; padding: 2px 0 12px 46px; }
.fs-steps li::before { content: counter(s); position: absolute; left: 0; top: 0; width: 32px; height: 32px;
  border: 2px solid var(--fs-indigo); color: var(--fs-indigo); border-radius: 3px; text-align: center;
  font: 600 1rem/28px Bahnschrift, sans-serif; }
.fs-steps b { color: var(--fs-ink); }
.fs-topic { display: inline-block; border: 1px solid var(--fs-gold); color: #7A5A14; background: #FBF5E8;
  border-radius: 999px; padding: 1px 10px; font-size: 0.8rem; margin: 0 6px 6px 0; white-space: nowrap; }
.fs-topic.star { background: var(--fs-gold); color: #fff; }
.fs-chip { display: inline-block; border-radius: 3px; padding: 1px 8px; font-size: 0.85rem; color: #fff; }
.fs-chip.accepted { background: var(--fs-ok); } .fs-chip.review { background: var(--fs-review); }
.fs-stepper { display: flex; align-items: center; gap: 10px; margin: 4px 0 16px; flex-wrap: wrap; }
.fs-stepper i { flex: 0 0 40px; height: 2px; background: var(--fs-line); }
.fs-step { display: flex; align-items: center; gap: 8px; color: var(--fs-muted); font-size: 0.95rem; }
.fs-step span { display: inline-grid; place-items: center; width: 28px; height: 28px; border-radius: 3px;
  border: 2px solid var(--fs-line); font: 600 0.9rem/1 Bahnschrift, sans-serif; background: #fff; }
.fs-step.now { color: var(--fs-ink); font-weight: 600; }
.fs-step.now span { border-color: var(--fs-indigo); background: var(--fs-indigo); color: #fff; }
.fs-step.done span { border-color: var(--fs-ok); background: var(--fs-ok); color: #fff; }
/* page tabs of Results and Dashboard only (ui.page_tabs keys "res_tabs__xx" / "dash_tabs__xx"; other
   st.tabs keep Streamlit's look): quiet labels, the open tab in ink with an indigo underline */
:is([class*="st-key-res_tabs"], [class*="st-key-dash_tabs"]) [data-baseweb="tab-list"] { gap: 4px; }
:is([class*="st-key-res_tabs"], [class*="st-key-dash_tabs"]) [role="tab"] { height: auto; padding: 8px 14px 10px; }
:is([class*="st-key-res_tabs"], [class*="st-key-dash_tabs"]) [role="tab"] p { font-size: 1.02rem; font-weight: 500; color: var(--fs-muted); }
:is([class*="st-key-res_tabs"], [class*="st-key-dash_tabs"]) [role="tab"]:hover p { color: var(--fs-ink); }
:is([class*="st-key-res_tabs"], [class*="st-key-dash_tabs"]) [role="tab"][aria-selected="true"] p { color: var(--fs-ink); font-weight: 600; }
:is([class*="st-key-res_tabs"], [class*="st-key-dash_tabs"]) [data-baseweb="tab-highlight"] { background-color: var(--fs-indigo); height: 3px; }
:is([class*="st-key-res_tabs"], [class*="st-key-dash_tabs"]) [data-baseweb="tab-border"] { background-color: var(--fs-line); }
:is([class*="st-key-res_tabs"], [class*="st-key-dash_tabs"]) [data-baseweb="tab-panel"] { padding-top: 18px; }
/* page header panels above the tabs (Results, Dashboard) */
[class*="st-key-res_head"], [class*="st-key-dash_head"] { background: #fff; }
.fs-head-counts { display: flex; flex-wrap: wrap; align-items: center; justify-content: flex-end; gap: 6px 8px; }
.fs-head-counts .fs-chip { font-size: 0.95rem; padding: 3px 10px; font-weight: 600; }
.fs-head-counts .fs-muted { flex-basis: 100%; text-align: right; font-size: 0.88rem; }
.fs-note { border-left: 3px solid var(--fs-gold); padding: 6px 12px; background: #FBF7EE; color: #4A4030;
  font-size: 0.92rem; margin: 6px 0 10px; }
/* media tiles (Video library, Reference Face, ui/tiles.py): fixed-ratio thumbnail, one-line text, ⋮ menu */
[class*="st-key-tile_"] { padding: 8px 8px 8px !important; gap: 6px !important; background: #fff; }
/* ⋮ menu: icon only, no dropdown arrow */
[class*="st-key-tmenu_"] [data-testid="stMenuButtonButton"] div[aria-hidden="true"] { display: none; }
[class*="st-key-tmenu_"] [data-testid="stMenuButtonButton"] { padding: 2px 4px; border-radius: 6px; }
[class*="st-key-tmenu_"] [data-testid="stMenuButtonButton"]:hover { background: var(--fs-paper); }
/* videos in dialogs never grow taller than the screen (portrait phone videos) */
[role="dialog"] [data-testid="stVideo"] { max-height: 62vh; background: #1B2033; }
.st-key-refdlg_photo img { max-height: 58vh; object-fit: contain; }
.fs-thumb { position: relative; aspect-ratio: 16 / 9; border-radius: 5px; overflow: hidden; background: #1B2033; }
.fs-thumb.face { aspect-ratio: 1 / 1; background: #E9ECF5; }
.fs-thumb img { display: block; width: 100%; height: 100%; object-fit: contain; }
.fs-thumb.face img { object-fit: cover; object-position: 50% 40%; }
.fs-thumb-empty { display: grid; place-items: center; height: 100%; color: #9AA3C0; font-size: 0.85rem; }
/* face tiles: the detector-bracket corners frame the face; gold on the current search target */
.fs-thumb.face::after { content: ""; position: absolute; inset: 19% 18% 21%; pointer-events: none;
  --c: rgba(255,255,255,.9);
  background:
    linear-gradient(var(--c),var(--c)) left top / 14px 2px no-repeat,
    linear-gradient(var(--c),var(--c)) left top / 2px 14px no-repeat,
    linear-gradient(var(--c),var(--c)) right top / 14px 2px no-repeat,
    linear-gradient(var(--c),var(--c)) right top / 2px 14px no-repeat,
    linear-gradient(var(--c),var(--c)) left bottom / 14px 2px no-repeat,
    linear-gradient(var(--c),var(--c)) left bottom / 2px 14px no-repeat,
    linear-gradient(var(--c),var(--c)) right bottom / 14px 2px no-repeat,
    linear-gradient(var(--c),var(--c)) right bottom / 2px 14px no-repeat; }
.fs-thumb.face.target::after { --c: var(--fs-gold); }
.fs-badge { position: absolute; padding: 3px 7px; border-radius: 4px;
  font: 600 0.74rem/1.2 Bahnschrift, 'Noto Sans Lao', sans-serif; font-variant-numeric: tabular-nums; }
.fs-badge.dur { right: 6px; bottom: 6px; background: rgba(20,26,52,.82); color: #fff; }
.fs-badge.count { right: 6px; bottom: 6px; background: rgba(20,26,52,.82); color: #fff; }
.fs-badge.fid { left: 6px; bottom: 6px; background: rgba(255,255,255,.94); color: var(--fs-ink); }
.fs-badge.warn { left: 6px; top: 6px; background: var(--fs-review); color: #fff; }
.fs-badge.target { left: 6px; top: 6px; background: var(--fs-gold); color: #fff; }
/* evidence cards (ui/evidence.py): same tile system; status + match % on the picture, selected = indigo */
[class*="st-key-evcard"] { padding: 8px !important; gap: 8px !important; background: #fff; }
[class*="st-key-evcard_sel_"] { outline: 2px solid var(--fs-indigo); outline-offset: -1px; }
/* Streamlit pulls every markdown block up by 1rem (to absorb paragraph margins); the card picture and text
   have no paragraphs, so without this the text slides under the picture and the button.
   Never write HTML tags inside this CSS: it is injected as HTML and a tag here breaks every style. */
[class*="st-key-evcard"] [data-testid="stMarkdownContainer"] { margin-bottom: 0; }
.fs-thumb.ev { aspect-ratio: 1 / 1; }
.fs-thumb.ev img { object-fit: cover; }
.fs-badge[class*="ev-"] { left: 6px; top: 6px; color: #fff; font-size: 0.8rem; }
.fs-badge.ev-accepted { background: var(--fs-ok); }
.fs-badge.ev-review { background: var(--fs-review); }
.fs-badge.ev-rejected { background: rgba(20,26,52,.78); }
.fs-tile-text { min-width: 0; padding-left: 2px; }
.fs-tile-title { font-weight: 600; color: var(--fs-ink); line-height: 1.45; white-space: nowrap; overflow: hidden;
  text-overflow: ellipsis; }
.fs-tile-title.muted { color: var(--fs-muted); font-weight: 500; font-style: italic; }
.fs-tile-meta { display: flex; align-items: center; gap: 8px; color: var(--fs-muted); font-size: 0.82rem;
  line-height: 1.5; white-space: nowrap; overflow: hidden; }
.fs-unit { border: 1px solid var(--fs-line); border-radius: 4px; padding: 0 6px; font-size: 0.78rem;
  font-weight: 600; color: var(--fs-ink); }
.fs-pin { display: inline-flex; color: var(--fs-indigo); }
.fs-muted { color: var(--fs-muted); }
.fs-facts { display: grid; grid-template-columns: max-content 1fr; gap: 6px 18px; margin: 0 0 8px;
  font-size: 0.93rem; line-height: 1.5; }
.fs-facts dt { color: var(--fs-muted); }
.fs-facts dd { margin: 0; color: var(--fs-ink); overflow-wrap: anywhere; }
/* let the title shrink next to the ⋮ menu so long names end with … */
[class*="st-key-tile_"] [data-testid="stElementContainer"]:has(.fs-tile-text) { min-width: 0; flex: 1 1 0; }
/* phones: two tiles per row instead of one huge tile (Streamlit stacks columns below 640 px) */
@media (max-width: 640px) {
  [data-testid="stHorizontalBlock"]:has([class*="st-key-tile_"]) > [data-testid="stColumn"] {
    min-width: calc(50% - 0.5rem) !important; flex: 1 1 calc(50% - 0.5rem) !important; }
  [data-testid="stHorizontalBlock"]:has([class*="st-key-tile_"]) > [data-testid="stColumn"]:not(:has([class*="st-key-tile_"])) {
    display: none; }
  [data-testid="stHorizontalBlock"]:has([class*="st-key-evcard"]) > [data-testid="stColumn"] {
    min-width: calc(50% - 0.5rem) !important; flex: 1 1 calc(50% - 0.5rem) !important; }
  [data-testid="stHorizontalBlock"]:has([class*="st-key-evcard"]) > [data-testid="stColumn"]:not(:has([class*="st-key-evcard"])) {
    display: none; }
}
"""


# ------------------------------------------------------------------ state
def require_shell(page_path: str) -> None:
    """Make sure a page runs inside app.py (language, sidebar, state).

    With a pages/ folder, a freshly started Streamlit server can open a page file
    directly (legacy multipage mode) if the first URL is e.g. /lab. In that case we
    go through app.py once and app.py forwards to the requested page.
    """
    if "lang_p" not in st.session_state:
        st.session_state["_goto"] = page_path
        st.switch_page("app.py")


def init_state() -> None:
    """Default session values; results are reloaded from data/results after a browser refresh."""
    ss = st.session_state
    ss.setdefault("lang_p", ss.get("lang", DEFAULT_LANG))   # permanent language (survives page switches)
    ss.setdefault("accept_pct", fc.DEFAULT_ACCEPT_PCT)
    ss.setdefault("possible_pct", fc.DEFAULT_POSSIBLE_PCT)
    ss.setdefault("target", None)
    ss.setdefault("uploader_gen", 0)
    storage.ensure_dirs()
    if "matches" not in ss:
        m, d, s = storage.load_results()
        ss.matches, ss.detections, ss.summary = m, d, s


def lkey(key: str) -> str:
    """Widget key that includes the UI language.

    Streamlit stores radio / selectbox / multiselect values by their displayed label.
    A widget whose labels are translated therefore needs one key per language,
    otherwise switching language would leave it with a label that no longer exists.
    """
    return f"{key}__{st.session_state.get('lang_p', DEFAULT_LANG)}"


def persistent(widget, label: str, key: str, default, per_lang: bool = False, **kwargs):
    """A widget whose value survives page changes and language switches.

    The real value lives in st.session_state['p_<key>'] (language independent);
    the widget is re-seeded from it on every run.
    """
    ss = st.session_state
    pkey = f"p_{key}"
    wkey = lkey(f"w_{key}") if per_lang else f"w_{key}"
    ss.setdefault(pkey, default)
    ss[wkey] = ss[pkey]

    def _sync() -> None:
        ss[pkey] = ss[wkey]

    return widget(label, key=wkey, on_change=_sync, **kwargs)


def set_results(matches: pd.DataFrame, detections: pd.DataFrame, summary: dict) -> None:
    """Keep results in session state and save them to data/results (CSV + JSON)."""
    ss = st.session_state
    ss.matches, ss.detections, ss.summary = matches, detections, summary
    storage.save_results(matches, detections, summary)


def delete_everything() -> None:
    """Delete uploads, snapshots, results and the target embedding (privacy)."""
    storage.clear_data()
    ss = st.session_state
    ss.target = None
    ss.matches, ss.detections, ss.summary = pd.DataFrame(), pd.DataFrame(), {}
    for k in [k for k in ss.keys() if str(k).startswith(("ref_", "res_sel"))]:
        del ss[k]
    ss.uploader_gen += 1


# ------------------------------------------------------------------ CSS + sidebar
@st.cache_resource(show_spinner=False)
def _font_face_css() -> str:
    """@font-face for the bundled Noto Sans Lao (base64, so it works offline)."""
    if not FONT_FILE.is_file():
        return ""
    b64 = base64.b64encode(FONT_FILE.read_bytes()).decode("ascii")
    return ("@font-face{font-family:'Noto Sans Lao';"
            f"src:url(data:font/ttf;base64,{b64}) format('truetype');"
            "font-weight:100 900;font-stretch:62.5% 100%;font-display:swap;}")


def _uploader_css() -> str:
    """Translate the built-in English text of st.file_uploader (Streamlit has no API for it)."""
    upload = t("upload.button").replace('"', "")
    drop = t("upload.drop").replace('"', "")
    return (
        '[data-testid="stFileUploaderDropzone"] button [data-testid="stMarkdownContainer"] p'
        "{font-size:0 !important;line-height:0;}"
        '[data-testid="stFileUploaderDropzone"] button [data-testid="stMarkdownContainer"] p::after'
        f'{{content:"{upload}";font-size:0.875rem;line-height:1.6;}}'
        '[data-testid="stFileUploaderDropzoneInstructions"] > *{display:none;}'
        '[data-testid="stFileUploaderDropzoneInstructions"]::after'
        f'{{content:"{drop}";color:#5B6275;font-size:0.85rem;}}'
    )


def inject_css() -> None:
    """Load the Lao font, the app styles and the translated uploader text."""
    st.html(f"<style>{_font_face_css()}{APP_CSS}{_uploader_css()}</style>")


def _sync_lang() -> None:
    st.session_state["lang_p"] = st.session_state["lang"]


def language_selector() -> None:
    """ລາວ / English switch at the top of the sidebar.

    The choice is kept in st.session_state['lang_p']; the radio widget ('lang') is re-seeded from it on
    every run, because Streamlit can drop a widget's state when the page is switched from code.
    """
    st.session_state["lang"] = st.session_state.get("lang_p", DEFAULT_LANG)
    st.radio("ພາສາ / Language", options=list(LANGUAGES), format_func=LANGUAGES.get,
             key="lang", horizontal=True, on_change=_sync_lang)


def topic_label(n: int) -> str:
    """'Topic 4 – Thresholding' in the current language."""
    return t("topic.label", n=n, name=t(f"topic.{n}"))


def topic_badges(nums: list[int], star: tuple[int, ...] = ()) -> None:
    """Small gold topic badges; ★ marks topics used in the real face-search pipeline."""
    html = "".join(
        f'<span class="fs-topic{" star" if n in star else ""}">{"★ " if n in star else ""}'
        f'{t("topic.short", n=n)} · {t(f"topic.{n}")}</span>' for n in nums)
    st.markdown(html, unsafe_allow_html=True)


def stepper(labels: list[str], current: int) -> None:
    """Guided-workflow indicator: steps before `current` are done (✓), `current` is highlighted."""
    items = []
    for i, label in enumerate(labels):
        state = "done" if i < current else ("now" if i == current else "todo")
        items.append(f'<div class="fs-step {state}"><span>{"✓" if state == "done" else i + 1}</span>{label}</div>')
    st.markdown(f'<div class="fs-stepper">{"<i></i>".join(items)}</div>', unsafe_allow_html=True)


def tab_default(ids: list[str], stored: str | None, fallback: str) -> str:
    """The tab to open: the one used last time if it still exists, else `fallback`, else the first."""
    if stored in ids:
        return stored
    return fallback if fallback in ids else ids[0]


def shown_videos(all_videos: list[str], hidden: list[str]) -> list[str]:
    """Videos to show in a filter that remembers the videos the user REMOVED: a video of a new search is
    never hidden just because it was not there when the filter was last changed."""
    return [v for v in all_videos if v not in set(hidden)]


def hidden_videos(all_videos: list[str], shown: list[str]) -> list[str]:
    """The videos the user removed from a filter (to remember instead of the shown ones)."""
    return [v for v in all_videos if v not in set(shown)]


def tabs_default(ids: list[str], alive: bool, previous: str | None, stored: str | None) -> str:
    """Default tab for st.tabs. st.tabs counts `default` in its identity, so while the tabs are on screen
    (alive) the default must stay what it was, or Streamlit resets the tabs and the user's click is lost.
    New tabs (first visit, page switch, language change) open the tab used last time (stored)."""
    if alive and previous in ids:
        return previous
    return tab_default(ids, stored, ids[0])


def page_tabs(page: str, sections: list[tuple[str, str, str]]):
    """Tabs for one page: sections = [(id, label, icon), ...]. Returns (id of the open tab, its container).

    Only the open tab's code needs to run (on_change="rerun" makes st.tabs report which tab is open), which
    keeps the page fast and never draws a map inside a hidden tab. The open tab is remembered per page in
    st.session_state['p_<page>_tab'], so it survives reruns, page switches and language changes.
    """
    ss = st.session_state
    ids = [s[0] for s in sections]
    labels = [f"{icon} {label}" for _, label, icon in sections]
    wkey = lkey(f"{page}_tabs")
    dkey = f"_{wkey}_default"
    current = tabs_default(ids, alive=wkey in ss, previous=ss.get(dkey), stored=ss.get(f"p_{page}_tab"))
    ss[dkey] = current
    tabs = st.tabs(labels, key=wkey, default=labels[ids.index(current)], on_change="rerun")
    opened = next((i for i, tab in enumerate(tabs) if getattr(tab, "open", False)), ids.index(current))
    ss[f"p_{page}_tab"] = ids[opened]
    return ids[opened], tabs[opened]


def page_header(title_key: str, intro_key: str, topics: list[int], star: tuple[int, ...] = ()) -> None:
    """Page title + one-line intro + course topic badges."""
    st.title(t(title_key))
    st.caption(t(intro_key))
    topic_badges(topics, star)


# ------------------------------------------------------------------ models + images
def require_models() -> bool:
    """Download missing ONNX models once; show a clear error (with download links) if that fails."""
    missing = fc.missing_models()
    if missing:
        with st.spinner(t("models.downloading")):
            missing = fc.download_models()
    if not missing:
        return True
    st.error(t("err.models_missing", files=", ".join(missing)))
    st.markdown(f"- [{fc.YUNET_FILE}]({fc.YUNET_URL})\n- [{fc.SFACE_FILE}]({fc.SFACE_URL})")
    st.caption(t("err.models_where"))
    return False


def rgb(img: np.ndarray) -> np.ndarray:
    """BGR (OpenCV) -> RGB (Streamlit). Gray images are returned unchanged."""
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def decode_image(data: bytes) -> np.ndarray | None:
    """Decode uploaded bytes into a BGR image, or None if it is not a valid image."""
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR) if arr.size else None
    return img


def read_uploaded_image(uploaded, max_mb: int = storage.MAX_IMAGE_MB) -> np.ndarray | None:
    """Validate type + size of an st.file_uploader image and decode it (shows errors itself)."""
    if uploaded is None:
        return None
    name = storage.safe_filename(uploaded.name)
    if not name.lower().endswith(storage.IMAGE_EXTS):
        st.error(t("err.bad_type"))
        return None
    if uploaded.size > max_mb * 1024 * 1024:
        st.error(t("err.too_big", mb=max_mb))
        return None
    img = decode_image(uploaded.getvalue())
    if img is None:
        st.error(t("err.bad_image"))
    return img


@st.cache_data(show_spinner=False, max_entries=2000)
def thumb_data_uri(rel_path: str) -> str | None:
    """Small JPEG thumbnail as a data: URI (for the image column of the results table)."""
    p = storage.from_rel(rel_path)
    img = cv2.imread(str(p)) if p.is_file() else None
    if img is None:
        return None
    h = 64
    img = cv2.resize(img, (max(1, round(img.shape[1] * h / img.shape[0])), h), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii") if ok else None


def card(value: str, label: str) -> str:
    """HTML for one summary card with detector-bracket corners."""
    return f'<div class="fs-card"><div class="v">{value}</div><div class="l">{label}</div></div>'


def how_it_works(entries: list[tuple[str, list[str]]], title_key: str = "how.title") -> None:
    """'How it works' expander. entries = [(how_id, [latex formulas...]), ...].

    Text comes from i18n keys how.<id>.name / .def / .params / .use (params/use are optional).
    """
    with st.expander(t(title_key), icon=":material/school:"):
        for i, (hid, formulas) in enumerate(entries):
            if i:
                st.divider()
            st.markdown(f"**{t(f'how.{hid}.name')}**")
            st.write(t(f"how.{hid}.def"))
            for f in formulas:
                st.latex(f)
            for part in ("params", "use"):
                key = f"how.{hid}.{part}"
                if t(key) != key:
                    st.markdown(f"**{t('how.' + part)}:** {t(key)}")


# ------------------------------------------------------------------ thresholds
def _on_accept(wkey: str) -> None:
    ss = st.session_state
    ss.accept_pct = int(ss[wkey])
    if ss.possible_pct > ss.accept_pct:
        ss.possible_pct = ss.accept_pct


def _on_possible(wkey: str) -> None:
    ss = st.session_state
    acc, pos = fc.enforce_order(ss.accept_pct, int(ss[wkey]))
    if pos != int(ss[wkey]):
        ss["_thr_clamped"] = True
    ss.possible_pct = int(pos)


def _apply_preset(name: str) -> None:
    st.session_state.accept_pct, st.session_state.possible_pct = fc.PRESETS[name]


def threshold_controls(prefix: str, scores: list[float] | None) -> tuple[int, int]:
    """Presets + 'Accepted match %' and 'Possible match %' sliders (shared by Search and Results).

    The values live in st.session_state.accept_pct / possible_pct so both pages stay in sync.
    """
    ss = st.session_state
    st.markdown(f"#### {t('thr.title')}")
    current = (ss.accept_pct, ss.possible_pct)
    cols = st.columns(3)
    for col, name in zip(cols, fc.PRESETS):
        col.button(t(f"thr.preset.{name}"), key=f"{prefix}_preset_{name}", on_click=_apply_preset,
                   args=(name,), help=t(f"thr.preset.{name}.help", a=fc.PRESETS[name][0], p=fc.PRESETS[name][1]),
                   type="primary" if fc.PRESETS[name] == current else "secondary", width="stretch")
    st.caption(t("thr.tradeoff"))
    akey, pkey = f"{prefix}_accept_w", f"{prefix}_possible_w"
    ss[akey], ss[pkey] = ss.accept_pct, ss.possible_pct
    st.slider(t("thr.accept"), 0, 100, step=1, key=akey, on_change=_on_accept, args=(akey,),
              format="%d%%", help=t("thr.accept_help"))
    st.slider(t("thr.possible"), 0, 100, step=1, key=pkey, on_change=_on_possible, args=(pkey,),
              format="%d%%", help=t("thr.possible_help"))
    if ss.pop("_thr_clamped", False):
        st.warning(t("thr.clamped"))
    if scores:
        n_acc, n_rev = vs.count_by_status(scores, ss.accept_pct, ss.possible_pct)
        st.markdown(f'<div class="fs-note">{t("thr.preview", acc=n_acc, rev=n_rev)}</div>', unsafe_allow_html=True)
    else:
        st.caption(t("thr.preview_none"))
    st.caption(t("thr.not_probability"))
    return ss.accept_pct, ss.possible_pct


def score_histogram(detections: pd.DataFrame, accept_pct: float, possible_pct: float, height: int = 220) -> None:
    """Histogram of the match % of every detected face, with the two thresholds as dashed lines."""
    lines = pd.DataFrame({"v": [accept_pct, possible_pct], "label": [t("thr.accept"), t("thr.possible")]})
    spec = {
        "height": height,
        "layer": [
            {"mark": {"type": "bar", "color": "#3B4FA8", "opacity": 0.85},
             "encoding": {
                 "x": {"field": "score_pct", "type": "quantitative", "bin": {"step": 2, "extent": [0, 100]},
                       "title": t("chart.match_pct"), "scale": {"domain": [0, 100]}},
                 "y": {"aggregate": "count", "type": "quantitative", "title": t("chart.faces")}}},
            {"data": {"values": lines.to_dict("records")},
             "mark": {"type": "rule", "strokeWidth": 3, "strokeDash": [6, 3]},
             "encoding": {
                 "x": {"field": "v", "type": "quantitative"},
                 "color": {"field": "label", "type": "nominal", "title": None,
                           "scale": {"domain": lines["label"].tolist(), "range": ["#1E8E5A", "#D9730D"]},
                           "legend": {"orient": "top"}}}},
        ],
    }
    st.vega_lite_chart(detections[["score_pct"]], spec, width="stretch")


def status_text(status: str) -> str:
    """'🟢 Accepted' / '🟠 Needs review' in the current language."""
    return f"{STATUS_DOT.get(status, '')} {t('status.' + status)}"
