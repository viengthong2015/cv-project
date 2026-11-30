"""CV Lab technique registry.

Each technique = parameter widgets + a function that calls core/ + its 'How it works' entries.
The same registry is used by the technique tabs and by the Video tab, so nothing is duplicated.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
import streamlit as st

from core import features as feat
from core import image_ops as ops
from i18n import t
from ui.common import lkey


@dataclass
class LabOutput:
    """What a technique produces: result images, an optional line chart and small metrics."""
    images: list[tuple[str, np.ndarray]]
    chart: pd.DataFrame | None = None
    chart_axes: tuple[str, str] | None = None
    metrics: list[tuple[str, str]] = field(default_factory=list)


@dataclass(frozen=True)
class Technique:
    id: str
    topic: int
    tab: str
    params: Callable[[str], dict]
    apply: Callable[[np.ndarray, dict], LabOutput]
    how: list[tuple[str, list[str]]]

    @property
    def label(self) -> str:
        """'Topic 4 – Thresholding' (course topic number + technique name)."""
        return t("topic.label", n=self.topic, name=t(f"lab.tech.{self.id}"))


def _hist_df(series: dict[str, np.ndarray]) -> pd.DataFrame:
    df = pd.DataFrame(series)
    df.index.name = "intensity"
    return df


# ---------------------------------------------------------------- Basics & Color
def _p_gray(k: str) -> dict:
    return {"method": st.radio(t("lab.gray.method"), ["weighted", "average"], key=lkey(k + "m"),
                               format_func=lambda m: t(f"lab.gray.{m}"), horizontal=True)}


def _a_gray(img: np.ndarray, p: dict) -> LabOutput:
    return LabOutput([(t("lab.result"), ops.to_gray(img, p["method"]))])


def _p_bw(k: str) -> dict:
    return {"thresh": st.slider(t("lab.threshold_T"), 0, 255, 127, key=k + "t")}


def _a_bw(img: np.ndarray, p: dict) -> LabOutput:
    bw = ops.to_black_white(img, p["thresh"])
    white = 100.0 * float((bw > 0).mean())
    return LabOutput([(t("lab.result"), bw)], metrics=[(t("lab.white_pct"), f"{white:.1f}%")])


def _p_channels(k: str) -> dict:
    return {"model": st.radio(t("lab.color_model"), list(ops.COLOR_MODELS), key=k + "m", horizontal=True)}


def _a_channels(img: np.ndarray, p: dict) -> LabOutput:
    return LabOutput([(t("lab.channel", c=name), ch) for name, ch in ops.split_channels(img, p["model"])])


def _p_none(k: str) -> dict:
    st.caption(t("lab.no_params"))
    return {}


def _a_hist(img: np.ndarray, p: dict) -> LabOutput:
    gray = ops.to_gray(img)
    series = {t("lab.gray_short"): ops.gray_histogram(gray), **ops.color_histograms(img)}
    return LabOutput([(t("lab.gray_short"), gray)], chart=_hist_df(series),
                     chart_axes=(t("chart.intensity"), t("chart.pixels")))


# ---------------------------------------------------------------- Enhancement
def _p_equalize(k: str) -> dict:
    return {"clip": st.slider(t("lab.clahe_clip"), 1.0, 10.0, 2.0, 0.5, key=k + "c"),
            "tile": st.slider(t("lab.clahe_tile"), 2, 16, 8, key=k + "t")}


def _a_equalize(img: np.ndarray, p: dict) -> LabOutput:
    gray = ops.to_gray(img)
    eq, cl = ops.equalize_hist(gray), ops.apply_clahe(gray, p["clip"], p["tile"])
    chart = _hist_df({t("lab.gray_short"): ops.gray_histogram(gray), t("lab.global_eq"): ops.gray_histogram(eq),
                      "CLAHE": ops.gray_histogram(cl)})
    return LabOutput([(t("lab.global_eq"), eq), ("CLAHE", cl)], chart=chart,
                     chart_axes=(t("chart.intensity"), t("chart.pixels")))


def _p_threshold(k: str) -> dict:
    method = st.selectbox(t("lab.method"), list(ops.THRESHOLD_METHODS), key=lkey(k + "m"),
                          format_func=lambda m: t(f"lab.thr.{m}"))
    p = {"method": method, "thresh": 127, "block": 11, "c": 2}
    if method in ("binary", "binary_inv"):
        p["thresh"] = st.slider(t("lab.threshold_T"), 0, 255, 127, key=k + "t")
    elif method.startswith("adaptive"):
        p["block"] = st.slider(t("lab.block_size"), 3, 51, 11, step=2, key=k + "b")
        p["c"] = st.slider(t("lab.constant_c"), -10, 20, 2, key=k + "c")
    else:
        st.caption(t("lab.otsu_auto"))
    return p


def _a_threshold(img: np.ndarray, p: dict) -> LabOutput:
    out, used = ops.threshold(ops.to_gray(img), p["method"], p["thresh"], p["block"], p["c"])
    metrics = [(t("lab.threshold_used"), f"{used:.0f}")] if used is not None else []
    return LabOutput([(t("lab.result"), out)], metrics=metrics)


def _p_filter(k: str) -> dict:
    method = st.selectbox(t("lab.method"), list(ops.BLUR_METHODS), key=lkey(k + "m"),
                          format_func=lambda m: t(f"lab.filter.{m}"), index=1)
    p = {"method": method, "ksize": st.slider(t("lab.kernel"), 1, 31, 5, step=2, key=k + "k"), "sigma": 0.0}
    if method == "gaussian":
        p["sigma"] = st.slider(t("lab.sigma"), 0.0, 10.0, 0.0, 0.5, key=k + "s", help=t("lab.sigma_help"))
    p["noise"] = st.selectbox(t("lab.noise"), list(ops.NOISE_KINDS), key=lkey(k + "n"),
                              format_func=lambda n: t(f"lab.noise.{n}"))
    p["amount"] = st.slider(t("lab.noise_amount"), 0.0, 0.3, 0.05, 0.01, key=k + "a") if p["noise"] != "none" else 0.0
    return p


def _a_filter(img: np.ndarray, p: dict) -> LabOutput:
    src = ops.add_noise(img, p["noise"], p["amount"], seed=0)
    out = ops.blur(src, p["method"], p["ksize"], p["sigma"])
    imgs = [(t("lab.noisy_input"), src)] if p["noise"] != "none" else []
    return LabOutput(imgs + [(t("lab.result"), out)])


# ---------------------------------------------------------------- Morphology & Edges
def _p_morph(k: str) -> dict:
    return {
        "op": st.selectbox(t("lab.morph.op"), list(ops.MORPH_OPS), key=lkey(k + "o"),
                           format_func=lambda o: t(f"lab.morph.{o}")),
        "ksize": st.slider(t("lab.kernel"), 1, 21, 5, step=2, key=k + "k"),
        "shape": st.radio(t("lab.morph.shape"), ["rect", "ellipse", "cross"], key=lkey(k + "s"), horizontal=True,
                          format_func=lambda s: t(f"lab.morph.shape.{s}")),
        "iter": st.slider(t("lab.morph.iter"), 1, 10, 1, key=k + "i"),
        "invert": st.toggle(t("lab.morph.invert"), key=k + "inv", help=t("lab.morph.invert_help")),
    }


def _a_morph(img: np.ndarray, p: dict) -> LabOutput:
    binary, _ = ops.threshold(ops.to_gray(img), "otsu")
    if p["invert"]:
        binary = 255 - binary
    out = ops.morphology(binary, p["op"], p["ksize"], p["shape"], p["iter"])
    return LabOutput([(t("lab.binary_otsu"), binary), (t("lab.result"), out)])


def _p_edges(k: str) -> dict:
    method = st.selectbox(t("lab.method"), ["sobel_x", "sobel_y", "sobel_mag", "laplacian", "canny"],
                          index=4, key=lkey(k + "m"), format_func=lambda m: t(f"lab.edge.{m}"))
    p = {"method": method, "ksize": 3, "low": 100, "high": 200,
         "blur": st.toggle(t("lab.edge.preblur"), value=True, key=k + "b")}
    if method == "canny":
        p["low"] = st.slider(t("lab.edge.low"), 0, 500, 100, key=k + "l")
        p["high"] = st.slider(t("lab.edge.high"), 0, 500, 200, key=k + "h")
    else:
        p["ksize"] = st.select_slider(t("lab.kernel"), [1, 3, 5, 7], value=3, key=k + "k")
    return p


def _a_edges(img: np.ndarray, p: dict) -> LabOutput:
    gray = ops.to_gray(img)
    if p["blur"]:
        gray = ops.blur(gray, "gaussian", 5)
    m = p["method"]
    if m == "canny":
        out = ops.canny(gray, p["low"], min(max(p["high"], p["low"]), 1000))
    elif m == "laplacian":
        out = ops.laplacian(gray, p["ksize"])
    else:
        out = ops.sobel(gray, {"sobel_x": "x", "sobel_y": "y"}.get(m, "magnitude"), p["ksize"])
    edge_pct = 100.0 * float((out > 50).mean())
    return LabOutput([(t("lab.result"), out)], metrics=[(t("lab.edge_pct"), f"{edge_pct:.1f}%")])


# ---------------------------------------------------------------- Features
def _p_corners(k: str) -> dict:
    method = st.radio(t("lab.method"), ["harris", "shitomasi"], key=lkey(k + "m"), horizontal=True,
                      format_func=lambda m: t(f"lab.corner.{m}"))
    if method == "harris":
        return {"method": method,
                "block": st.slider(t("lab.corner.block"), 2, 10, 2, key=k + "b"),
                "k": st.slider("k", 0.02, 0.15, 0.04, 0.01, key=k + "k"),
                "thresh": st.slider(t("lab.corner.thresh"), 0.001, 0.2, 0.01, 0.001, format="%.3f", key=k + "t")}
    return {"method": method,
            "max": st.slider(t("lab.corner.max"), 10, 1000, 200, step=10, key=k + "x"),
            "quality": st.slider(t("lab.corner.quality"), 0.001, 0.2, 0.01, 0.001, format="%.3f", key=k + "q"),
            "dist": st.slider(t("lab.corner.dist"), 1, 50, 10, key=k + "d")}


def _a_corners(img: np.ndarray, p: dict) -> LabOutput:
    gray = ops.to_gray(img)
    if p["method"] == "harris":
        pts = feat.harris_corners(gray, p["block"], 3, p["k"], p["thresh"])
    else:
        pts = feat.shi_tomasi_corners(gray, p["max"], p["quality"], p["dist"])
    radius = max(3, max(img.shape[:2]) // 180)
    return LabOutput([(t("lab.result"), feat.draw_points(img, pts, (0, 0, 255), radius))],
                     metrics=[(t("lab.corner.count"), f"{len(pts):,}")])


def _p_keypoints(k: str) -> dict:
    return {"method": st.radio(t("lab.method"), list(feat.FEATURE_METHODS), key=k + "m", horizontal=True),
            "n": st.slider(t("lab.kp.n"), 100, 3000, 500, step=100, key=k + "n")}


def _a_keypoints(img: np.ndarray, p: dict) -> LabOutput:
    kps, _, secs = feat.detect_keypoints(ops.to_gray(img), p["method"], p["n"])
    return LabOutput([(t("lab.result"), feat.draw_keypoints(img, kps))],
                     metrics=[(t("lab.kp.count"), f"{len(kps):,}"), (t("lab.time_ms"), f"{secs * 1000:.0f}")])


# ---------------------------------------------------------------- formulas + registry
F_GAUSS = r"G(x,y)=\frac{1}{2\pi\sigma^{2}}\,e^{-\frac{x^{2}+y^{2}}{2\sigma^{2}}}"
F_ORB = [r"\text{FAST: } p \text{ is a corner if } N \text{ contiguous circle pixels are all } > I_p+t \text{ or all } < I_p-t",
         r"\theta=\operatorname{atan2}(m_{01},\,m_{10}),\qquad \tau(p;\mathbf{x},\mathbf{y})=\begin{cases}1 & p(\mathbf{x})<p(\mathbf{y})\\ 0 & \text{otherwise}\end{cases}"]
F_SIFT = [r"D(x,y,\sigma)=\big(G(x,y,k\sigma)-G(x,y,\sigma)\big)*I(x,y)",
          r"\text{descriptor}=4\times4 \text{ cells}\times 8 \text{ orientation bins}=128 \text{ numbers}"]
F_RATIO = [r"\text{keep match if } d_{1} < r\cdot d_{2}\quad(r\approx0.75)",
           r"d_{\text{Hamming}}(a,b)=\sum_i a_i\oplus b_i\ (\text{ORB}),\qquad d_{L2}(a,b)=\lVert a-b\rVert_2\ (\text{SIFT})"]

TECHNIQUES: list[Technique] = [
    Technique("bw", 1, "basics", _p_bw, _a_bw,
              [("bw", [r"g(x,y)=\begin{cases}255 & f(x,y)>T\\ 0 & \text{otherwise}\end{cases}"])]),
    Technique("grayscale", 2, "basics", _p_gray, _a_gray,
              [("grayscale", [r"Y=0.299\,R+0.587\,G+0.114\,B"])]),
    Technique("histogram", 3, "basics", _p_none, _a_hist,
              [("histogram", [r"h(k)=\#\{(x,y)\,:\,f(x,y)=k\},\quad k=0,\dots,255"])]),
    Technique("channels", 11, "basics", _p_channels, _a_channels,
              [("channels", [r"Y=0.299R+0.587G+0.114B,\quad C_r=(R-Y)\cdot0.713+128,\quad C_b=(B-Y)\cdot0.564+128",
                             r"V=\max(R,G,B),\quad S=\frac{V-\min(R,G,B)}{V}"])]),
    Technique("threshold", 4, "enhance", _p_threshold, _a_threshold,
              [("otsu", [r"\sigma_b^{2}(t)=\omega_0(t)\,\omega_1(t)\,\big[\mu_0(t)-\mu_1(t)\big]^{2}",
                         r"t^{*}=\arg\max_{t}\ \sigma_b^{2}(t)"]),
               ("binary", []), ("adaptive", [r"T(x,y)=\operatorname{mean}_{B\times B}(x,y)-C"])]),
    Technique("equalize", 5, "enhance", _p_equalize, _a_equalize,
              [("hist_eq", [r"s_k=(L-1)\sum_{j=0}^{k}p_r(r_j)=\frac{L-1}{MN}\sum_{j=0}^{k}n_j"]), ("clahe", [])]),
    Technique("filter", 6, "enhance", _p_filter, _a_filter,
              [("gaussian", [F_GAUSS, r"g=f*G"]), ("mean", [r"g(x,y)=\frac{1}{k^{2}}\sum_{(i,j)\in W}f(i,j)"]),
               ("median", [])]),
    Technique("morphology", 7, "morph", _p_morph, _a_morph,
              [("morphology", [r"A\ominus B,\quad A\oplus B,\quad A\circ B=(A\ominus B)\oplus B,\quad A\bullet B=(A\oplus B)\ominus B"])]),
    Technique("edges", 8, "morph", _p_edges, _a_edges,
              [("canny", [r"G=\sqrt{G_x^{2}+G_y^{2}},\qquad \theta=\operatorname{atan2}(G_y,\,G_x)"]),
               ("sobel", [r"G_x=\begin{bmatrix}-1&0&1\\-2&0&2\\-1&0&1\end{bmatrix}*f"]),
               ("laplacian", [r"\nabla^{2}f=\frac{\partial^{2}f}{\partial x^{2}}+\frac{\partial^{2}f}{\partial y^{2}}"])]),
    Technique("corners", 12, "features", _p_corners, _a_corners,
              [("harris", [r"M=\sum_{x,y}w(x,y)\begin{bmatrix}I_x^{2}&I_xI_y\\ I_xI_y&I_y^{2}\end{bmatrix}",
                           r"R=\det(M)-k\,\big(\operatorname{trace}M\big)^{2}=\lambda_1\lambda_2-k(\lambda_1+\lambda_2)^{2}"]),
               ("shitomasi", [r"R=\min(\lambda_1,\lambda_2)"])]),
    Technique("keypoints", 10, "features", _p_keypoints, _a_keypoints,
              [("orb", F_ORB), ("sift", F_SIFT)]),
]
TECH_BY_ID = {tech.id: tech for tech in TECHNIQUES}
