"""Corners, template matching, ORB/SIFT keypoints and feature matching (CV Lab).

These classic techniques are only used for teaching and for locating a crop
inside the reference photo. They are NOT used for face recognition: that is
done by SFace in core/faces.py.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from core.image_ops import rotate_scale, to_gray

# Topic 9: OpenCV template matching methods. For SQDIFF methods the best match is the minimum.
TEMPLATE_METHODS: dict[str, int] = {
    "TM_CCOEFF_NORMED": cv2.TM_CCOEFF_NORMED,
    "TM_CCORR_NORMED": cv2.TM_CCORR_NORMED,
    "TM_SQDIFF_NORMED": cv2.TM_SQDIFF_NORMED,
    "TM_CCOEFF": cv2.TM_CCOEFF,
    "TM_SQDIFF": cv2.TM_SQDIFF,
}
FEATURE_METHODS = ("ORB", "SIFT")


# ---------------------------------------------------------------- Topic 12
def harris_corners(gray: np.ndarray, block_size: int = 2, ksize: int = 3,
                   k: float = 0.04, thresh_ratio: float = 0.01) -> np.ndarray:
    """Topic 12: Harris corners. Returns an (N, 2) array of (x, y).

    A pixel is a corner if R > thresh_ratio * max(R) and R is the maximum of its
    7x7 neighbourhood (non-maximum suppression), so each corner gives one point.
    """
    g = np.float32(to_gray(gray))
    ksize = max(3, min(31, ksize if ksize % 2 else ksize + 1))
    response = cv2.cornerHarris(g, max(int(block_size), 2), ksize, float(k))
    if response.max() <= 0:
        return np.zeros((0, 2), np.int32)
    local_max = response >= cv2.dilate(response, np.ones((7, 7), np.uint8))
    ys, xs = np.nonzero(local_max & (response > thresh_ratio * response.max()))
    return np.stack([xs, ys], axis=1).astype(np.int32)


def shi_tomasi_corners(gray: np.ndarray, max_corners: int = 100, quality: float = 0.01,
                       min_distance: int = 10) -> np.ndarray:
    """Topic 12: Shi-Tomasi 'good features to track'. Returns an (N, 2) array of (x, y)."""
    pts = cv2.goodFeaturesToTrack(to_gray(gray), int(max_corners), float(quality), float(min_distance))
    if pts is None:
        return np.zeros((0, 2), np.int32)
    return pts.reshape(-1, 2).astype(np.int32)


def draw_points(img: np.ndarray, pts: np.ndarray, color=(0, 0, 255), radius: int = 3) -> np.ndarray:
    """Draw small filled circles at (x, y) points on a copy of the image."""
    out = img.copy() if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    for x, y in pts:
        cv2.circle(out, (int(x), int(y)), radius, color, -1, cv2.LINE_AA)
    return out


def draw_rect(img: np.ndarray, top_left: tuple[int, int], size: tuple[int, int],
              color=(0, 200, 0), thickness: int = 2) -> np.ndarray:
    """Draw a rectangle (top-left corner + (w, h)) on a copy of the image."""
    out = img.copy() if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    x, y = int(top_left[0]), int(top_left[1])
    cv2.rectangle(out, (x, y), (x + int(size[0]) - 1, y + int(size[1]) - 1), color, int(thickness))
    return out


# ---------------------------------------------------------------- Topic 9
@dataclass
class TemplateResult:
    """Result of cv2.matchTemplate: best top-left corner, its score and the full score map."""
    top_left: tuple[int, int]
    score: float
    result_map: np.ndarray
    size: tuple[int, int]  # (w, h) of the template


def template_match(image_gray: np.ndarray, template_gray: np.ndarray,
                   method: str = "TM_CCOEFF_NORMED") -> TemplateResult:
    """Topic 9: slide the template over the image and return the best location."""
    img, tpl = to_gray(image_gray), to_gray(template_gray)
    if tpl.shape[0] > img.shape[0] or tpl.shape[1] > img.shape[1]:
        raise ValueError("template must be smaller than the image")
    m = TEMPLATE_METHODS[method]
    res = cv2.matchTemplate(img, tpl, m)
    min_v, max_v, min_loc, max_loc = cv2.minMaxLoc(res)
    if m in (cv2.TM_SQDIFF, cv2.TM_SQDIFF_NORMED):
        loc, score = min_loc, min_v
    else:
        loc, score = max_loc, max_v
    return TemplateResult((int(loc[0]), int(loc[1])), float(score), res, (tpl.shape[1], tpl.shape[0]))


# ---------------------------------------------------------------- Topics 10, 13, 14
def _create(method: str, n_features: int):
    if method == "SIFT":
        return cv2.SIFT_create(nfeatures=int(n_features))
    return cv2.ORB_create(nfeatures=int(n_features))


def detect_keypoints(gray: np.ndarray, method: str = "ORB", n_features: int = 500):
    """Topic 10: detect ORB or SIFT keypoints + descriptors. Returns (keypoints, descriptors, seconds)."""
    det = _create(method, n_features)
    t0 = time.perf_counter()
    kps, desc = det.detectAndCompute(to_gray(gray), None)
    return list(kps), desc, time.perf_counter() - t0


@dataclass
class MatchResult:
    """Keypoints of both images, matches kept by Lowe's ratio test, and timing."""
    kp1: list
    kp2: list
    good: list = field(default_factory=list)
    n_kp1: int = 0
    n_kp2: int = 0
    seconds: float = 0.0


def match_features(gray1: np.ndarray, gray2: np.ndarray, method: str = "ORB",
                   ratio: float = 0.75, n_features: int = 1000) -> MatchResult:
    """Topics 10 + 14: BFMatcher kNN (k=2) + Lowe's ratio test (d1 < ratio * d2).

    ORB uses binary descriptors -> Hamming distance; SIFT uses float descriptors -> L2.
    """
    t0 = time.perf_counter()
    det = _create(method, n_features)
    kp1, d1 = det.detectAndCompute(to_gray(gray1), None)
    kp2, d2 = det.detectAndCompute(to_gray(gray2), None)
    good: list = []
    if d1 is not None and d2 is not None and len(kp1) >= 2 and len(kp2) >= 2:
        norm = cv2.NORM_L2 if method == "SIFT" else cv2.NORM_HAMMING
        matcher = cv2.BFMatcher(norm)
        for pair in matcher.knnMatch(d1, d2, k=2):
            if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
                good.append(pair[0])
    good.sort(key=lambda m: m.distance)
    return MatchResult(list(kp1), list(kp2), good, len(kp1), len(kp2), time.perf_counter() - t0)


def draw_keypoints(img: np.ndarray, kps: list, color=(0, 200, 255)) -> np.ndarray:
    """Draw keypoints with their size and orientation (rich keypoints)."""
    return cv2.drawKeypoints(img, kps, None, color, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)


def draw_matches(img1: np.ndarray, kp1: list, img2: np.ndarray, kp2: list, good: list,
                 max_draw: int = 60) -> np.ndarray:
    """Draw the best `max_draw` matches between two images placed side by side."""
    h = max(img1.shape[0], img2.shape[0])

    def pad(im: np.ndarray) -> np.ndarray:
        im = im if im.ndim == 3 else cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        return cv2.copyMakeBorder(im, 0, h - im.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=0)

    return cv2.drawMatches(pad(img1), kp1, pad(img2), kp2, good[:max_draw], None,
                           matchColor=(80, 220, 80), singlePointColor=(200, 200, 200),
                           flags=cv2.DRAW_MATCHES_FLAGS_NOT_DRAW_SINGLE_POINTS)


def invariance_curve(gray: np.ndarray, method: str = "ORB", angles=(0, 30, 60, 90, 120, 150, 180),
                     scale: float = 1.0, ratio: float = 0.75, n_features: int = 1000) -> list[int]:
    """Topic 13: number of good matches between an image and its rotated/scaled copy, per angle."""
    counts = []
    for a in angles:
        res = match_features(gray, rotate_scale(gray, a, scale), method, ratio, n_features)
        counts.append(int(len(res.good)))
    return counts


def scale_curve(gray: np.ndarray, method: str = "ORB", scales=(0.5, 0.75, 1.0, 1.5, 2.0),
                angle: float = 0.0, ratio: float = 0.75, n_features: int = 1000) -> list[int]:
    """Topic 13: number of good matches between an image and its scaled copy, per scale factor."""
    return [int(len(match_features(gray, rotate_scale(gray, angle, s), method, ratio, n_features).good))
            for s in scales]
