"""Page 5 - CV Laboratory: try every course technique on your own image (and on video frames)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from core import features as feat
from core import image_ops as ops
from core import storage
from core import video_search as vs
from i18n import t
from ui import common as ui
from ui.lab_techniques import F_ORB, F_RATIO, F_SIFT, TECH_BY_ID, TECHNIQUES, LabOutput, Technique

ui.require_shell("pages/lab.py")  # run inside app.py (language, sidebar, state)


ss = st.session_state
MAX_SIDE = 800  # Lab images are shrunk to this size so every slider reacts quickly

ui.page_header("lab.title", "lab.intro", list(range(1, 16)), star=(2, 3, 5, 6, 9, 11, 15))


# ---------------------------------------------------------------- display helpers
def show_images(items: list[tuple[str, np.ndarray]], max_cols: int = 3) -> None:
    """Show images side by side (wrapping after max_cols)."""
    n_cols = max(1, min(len(items), max_cols))
    for start in range(0, len(items), n_cols):
        chunk = items[start:start + n_cols]
        for col, (cap, im) in zip(st.columns(n_cols), chunk):
            col.image(ui.rgb(im), caption=cap, width="stretch")


def show_output(original: np.ndarray, out: LabOutput) -> None:
    """Original + results side by side, then metrics and an optional chart."""
    show_images([(t("lab.original"), original)] + out.images)
    if out.metrics:
        for col, (label, value) in zip(st.columns(max(len(out.metrics), 3)), out.metrics):
            col.metric(label, value)
    if out.chart is not None:
        x_label, y_label = out.chart_axes or (None, None)
        st.line_chart(out.chart, height=230, x_label=x_label, y_label=y_label)


def run_technique(tech: Technique, img: np.ndarray, prefix: str) -> None:
    """Parameters on the left, original vs result on the right, 'How it works' below."""
    left, right = st.columns([1, 3], gap="large")
    with left:
        params = tech.params(prefix)
    with right:
        show_output(img, tech.apply(img, params))
    ui.how_it_works(tech.how)


def technique_picker(options: list[tuple[str, str]], key: str) -> str:
    """Horizontal radio with 'Topic N – Name' labels."""
    labels = dict(options)
    return st.radio(t("lab.pick_technique"), list(labels), format_func=labels.get, horizontal=True, key=ui.lkey(key))


# ---------------------------------------------------------------- special techniques
def render_template(img: np.ndarray, prefix: str) -> None:
    """Topic 9: cv2.matchTemplate with a method selector."""
    left, right = st.columns([1, 3], gap="large")
    with left:
        method = st.selectbox(t("lab.method"), list(feat.TEMPLATE_METHODS), key=prefix + "m")
        own = st.file_uploader(t("lab.tpl.upload"), type=["jpg", "jpeg", "png"], key=prefix + "up")
        tpl = None
        if own is not None:
            tpl = ui.read_uploaded_image(own)
            if tpl is not None:
                tpl = ops.resize_max_side(tpl, int(min(img.shape[:2]) * 0.9))
        if tpl is None:
            st.caption(t("lab.tpl.region"))
            x = st.slider(t("lab.tpl.x"), 0, 95, 40, key=prefix + "x")
            y = st.slider(t("lab.tpl.y"), 0, 95, 35, key=prefix + "y")
            w = st.slider(t("lab.tpl.w"), 3, 60, 18, key=prefix + "w")
            h = st.slider(t("lab.tpl.h"), 3, 60, 18, key=prefix + "h")
            H, W = img.shape[:2]
            tw, th = max(4, W * w // 100), max(4, H * h // 100)
            x0, y0 = min(W * x // 100, W - tw), min(H * y // 100, H - th)
            tpl = img[y0:y0 + th, x0:x0 + tw]
    with right:
        res = feat.template_match(ops.to_gray(img), ops.to_gray(tpl), method)
        found = feat.draw_rect(img, res.top_left, res.size, (60, 200, 60), max(2, img.shape[1] // 300))
        show_images([(t("lab.original"), img), (t("lab.tpl.template"), tpl),
                     (t("lab.tpl.map"), ops.colorize_map(res.result_map)), (t("lab.tpl.found"), found)], 4)
        c1, c2, c3 = st.columns(3)
        c1.metric(t("lab.tpl.score"), f"{res.score:.3f}" if abs(res.score) < 1e4 else f"{res.score:.3g}")
        c2.metric(t("lab.tpl.location"), f"({res.top_left[0]}, {res.top_left[1]})")
        c3.metric(t("lab.tpl.best_is"), t("lab.tpl.min") if "SQDIFF" in method else t("lab.tpl.max"))
    ui.how_it_works([("template", [
        r"R_{\text{CCOEFF\_NORMED}}(x,y)=\frac{\sum_{x',y'}T'(x',y')\,I'(x+x',y+y')}"
        r"{\sqrt{\sum_{x',y'}T'(x',y')^{2}\,\sum_{x',y'}I'(x+x',y+y')^{2}}}",
        r"R_{\text{SQDIFF}}(x,y)=\sum_{x',y'}\big(T(x',y')-I(x+x',y+y')\big)^{2}"])])


@st.cache_data(show_spinner=False, max_entries=24)
def match_both(img1: np.ndarray, img2: np.ndarray, method: str, ratio: float, n: int) -> dict:
    """ORB or SIFT matching between two BGR images (cached: slider changes elsewhere stay fast)."""
    res = feat.match_features(ops.to_gray(img1), ops.to_gray(img2), method, ratio, n)
    drawn = feat.draw_matches(img1, res.kp1, img2, res.kp2, res.good, max_draw=60)
    return {"drawn": drawn, "kp1": res.n_kp1, "kp2": res.n_kp2, "good": len(res.good),
            "ms": res.seconds * 1000.0}


@st.cache_data(show_spinner=False, max_entries=8)
def invariance_table(img: np.ndarray, ratio: float, n: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Topic 13: good matches vs rotation angle and vs scale, for ORB and SIFT."""
    gray = ops.to_gray(ops.resize_max_side(img, 480))
    angles = list(range(0, 181, 30))
    scales = [0.5, 0.75, 1.0, 1.5, 2.0]
    rot = pd.DataFrame({m: feat.invariance_curve(gray, m, angles, 1.0, ratio, n) for m in feat.FEATURE_METHODS},
                       index=pd.Index(angles, name="angle"))
    sca = pd.DataFrame({m: feat.scale_curve(gray, m, scales, 0.0, ratio, n) for m in feat.FEATURE_METHODS},
                       index=pd.Index(scales, name="scale"))
    return rot, sca


def render_matching(img: np.ndarray, prefix: str) -> None:
    """Topics 10 + 13 + 14: ORB vs SIFT, BFMatcher + Lowe's ratio test, rotate/scale invariance."""
    ui.topic_badges([10, 13, 14])
    left, right = st.columns([1, 3], gap="large")
    with left:
        second = st.file_uploader(t("lab.match.second"), type=["jpg", "jpeg", "png"], key=prefix + "up",
                                  help=t("lab.match.second_help"))
        angle = st.slider(t("lab.match.rotate"), -180, 180, 30, step=5, key=prefix + "a")
        scale = st.slider(t("lab.match.scale"), 0.5, 2.0, 0.8, step=0.05, key=prefix + "s")
        ratio = st.slider(t("lab.match.ratio"), 0.5, 0.95, 0.75, step=0.05, key=prefix + "r")
        n = st.slider(t("lab.kp.n"), 200, 3000, 1000, step=100, key=prefix + "n")
    base2 = ui.read_uploaded_image(second) if second is not None else None
    base2 = ops.resize_max_side(base2, MAX_SIDE) if base2 is not None else img
    img2 = ops.resize_max_side(ops.rotate_scale(base2, angle, scale), MAX_SIDE)
    with right:
        rows = []
        for method in feat.FEATURE_METHODS:
            r = match_both(img, img2, method, ratio, n)
            st.image(ui.rgb(r["drawn"]), width="stretch",
                     caption=t("lab.match.caption", m=method, g=r["good"]))
            rows.append({t("lab.match.method"): method, t("lab.match.kp1"): r["kp1"], t("lab.match.kp2"): r["kp2"],
                         t("lab.match.good"): r["good"], t("lab.time_ms"): round(r["ms"], 1)})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.markdown(f"**{t('lab.match.inv_title')}**")
        st.caption(t("lab.match.inv_note"))
        if st.button(t("lab.match.inv_button"), icon=":material/show_chart:", key=prefix + "inv"):
            with st.spinner(t("lab.match.inv_running")):
                ss[prefix + "inv_data"] = invariance_table(img, ratio, n)
        if prefix + "inv_data" in ss:
            rot, sca = ss[prefix + "inv_data"]
            c1, c2 = st.columns(2)
            c1.line_chart(rot, height=220, x_label=t("lab.match.angle"), y_label=t("lab.match.good"))
            c2.line_chart(sca, height=220, x_label=t("lab.match.scale_axis"), y_label=t("lab.match.good"))
    ui.how_it_works([("orb", F_ORB), ("sift", F_SIFT), ("bfmatcher", F_RATIO), ("invariance", [])])


# ---------------------------------------------------------------- video tab
@st.cache_data(show_spinner=False)
def _video_info(rel: str, mtime: float) -> dict | None:
    try:
        info = vs.probe_video(storage.from_rel(rel))
    except ValueError:
        return None
    return {"fps": info.fps, "frames": info.frame_count, "w": info.width, "h": info.height, "dur": info.duration}


def render_video_tab() -> None:
    """Topic 15: pick a video, move the time slider, process that frame with any Lab technique."""
    ui.topic_badges([15], star=(15,))
    videos = storage.list_videos()
    if not videos:
        st.info(t("lab.video.none"))
        st.page_link("pages/search.py", label=t("res.go_search"), icon=":material/person_search:")
        return
    left, right = st.columns([1, 3], gap="large")
    with left:
        meta = storage.load_video_meta()
        name = st.selectbox(t("lab.video.pick"), [v.name for v in videos], key="lab_v_name",
                            format_func=lambda n: meta.get(n, {}).get("title") or n)
        path = storage.UPLOAD_VIDEO_DIR / name
        info = _video_info(storage.to_rel(path), path.stat().st_mtime)
        if info is None:
            st.error(t("err.bad_video", name=name))
            return
        last = max(0.0, info["dur"] - 1.0 / info["fps"])
        ts = st.slider(t("lab.video.time"), 0.0, round(last, 1), 0.0, step=0.1, format="%.1f s",
                       key=f"lab_v_t_{name}")
        tech_id = st.selectbox(t("lab.video.technique"), [x.id for x in TECHNIQUES],
                               format_func=lambda i: TECH_BY_ID[i].label, key=ui.lkey("lab_v_tech"))
        tech = TECH_BY_ID[tech_id]
        params = tech.params(f"lab_v_{tech_id}_")
    frame = vs.read_frame_at(path, ts)
    with right:
        if frame is None:
            st.warning(t("lab.video.no_frame"))
            return
        frame = ops.resize_max_side(frame, MAX_SIDE)
        idx = int(round(ts * info["fps"]))
        c = st.columns(4)
        c[0].metric(t("lab.video.frame"), f"{idx:,} / {info['frames']:,}")
        c[1].metric(t("col.timestamp"), vs.format_timestamp(ts))
        c[2].metric(t("col.fps"), f"{info['fps']:.2f}")
        c[3].metric(t("col.resolution"), f"{info['w']}×{info['h']}")
        show_output(frame, tech.apply(frame, params))
    ui.how_it_works([("video", [r"t\,[\mathrm{s}]=\frac{n}{\text{FPS}},\qquad n=\operatorname{round}(t\cdot\text{FPS})"])]
                    + tech.how)


# ---------------------------------------------------------------- page
uploaded = st.file_uploader(t("lab.upload"), type=["jpg", "jpeg", "png"], key=f"lab_upload_{ss.uploader_gen}",
                            help=t("lab.upload_help"))
image = ui.read_uploaded_image(uploaded)
if image is not None:
    image = ops.resize_max_side(image, MAX_SIDE)

TABS = [("basics", "lab.tab.basics"), ("enhance", "lab.tab.enhance"), ("morph", "lab.tab.morph"),
        ("features", "lab.tab.features"), ("video", "lab.tab.video")]
tabs = st.tabs([t(k) for _, k in TABS], key=f"lab_tabs_{ss.lang_p}", on_change="rerun")
for (tab_id, _), tab in zip(TABS, tabs):
    with tab:
        if not tab.open:
            continue
        if tab_id == "video":
            render_video_tab()
            continue
        if image is None:
            st.info(t("lab.need_image"))
            continue
        if tab_id == "features":
            options = [("corners", TECH_BY_ID["corners"].label),
                       ("template", t("topic.label", n=9, name=t("lab.tech.template"))),
                       ("keypoints", TECH_BY_ID["keypoints"].label),
                       ("matching", t("topic.label", n=14, name=t("lab.tech.matching")))]
            pick = technique_picker(options, "lab_pick_features")
            if pick == "template":
                render_template(image, "lab_tpl_")
            elif pick == "matching":
                render_matching(image, "lab_match_")
            else:
                run_technique(TECH_BY_ID[pick], image, f"lab_features_{pick}_")
            continue
        techs = [x for x in TECHNIQUES if x.tab == tab_id]
        pick = technique_picker([(x.id, x.label) for x in techs], f"lab_pick_{tab_id}")
        run_technique(TECH_BY_ID[pick], image, f"lab_{tab_id}_{pick}_")
