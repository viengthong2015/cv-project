"""Image processing functions used by the CV Lab and the face-search pipeline.

Every function takes and returns NumPy images in OpenCV's BGR (or single-channel
grayscale) uint8 format and never modifies its input. Course topic numbers are
given in each docstring.
"""
from __future__ import annotations

import cv2
import numpy as np

# Topic 2: ITU-R BT.601 luma weights used by cv2.cvtColor(..., COLOR_BGR2GRAY)
GRAY_WEIGHTS = {"R": 0.299, "G": 0.587, "B": 0.114}

THRESHOLD_METHODS = ("binary", "binary_inv", "otsu", "adaptive_mean", "adaptive_gaussian")
BLUR_METHODS = ("mean", "gaussian", "median")
MORPH_OPS = ("erode", "dilate", "open", "close")
COLOR_MODELS = ("RGB", "HSV", "YCrCb")
NOISE_KINDS = ("none", "gaussian", "salt_pepper")


def _odd(k: int, minimum: int = 1) -> int:
    """Return k rounded up to the next odd number (kernel sizes must be odd)."""
    k = max(int(k), minimum)
    return k if k % 2 == 1 else k + 1


def ensure_bgr(img: np.ndarray) -> np.ndarray:
    """Convert a grayscale image to 3-channel BGR (copy if already BGR)."""
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img.copy()


# ---------------------------------------------------------------- Topics 1, 2, 3, 11
def to_gray(img: np.ndarray, method: str = "weighted") -> np.ndarray:
    """Topic 2: grayscale. 'weighted' = 0.299R + 0.587G + 0.114B, 'average' = (R+G+B)/3."""
    if img.ndim == 2:
        return img.copy()
    if method == "average":
        return np.round(img.astype(np.float32).mean(axis=2)).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def to_black_white(img: np.ndarray, thresh: int = 127) -> np.ndarray:
    """Topic 1: black-and-white (binary) image: pixel > thresh -> 255 else 0."""
    _, bw = cv2.threshold(to_gray(img), int(thresh), 255, cv2.THRESH_BINARY)
    return bw


def split_channels(img: np.ndarray, model: str = "RGB") -> list[tuple[str, np.ndarray]]:
    """Topic 11: split a BGR image into the channels of a color model (RGB, HSV or YCrCb)."""
    bgr = ensure_bgr(img)
    if model == "HSV":
        h, s, v = cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV))
        # Hue is 0..179 in OpenCV; stretch to 0..255 so it is visible
        h = cv2.convertScaleAbs(h, alpha=255.0 / 179.0)
        return [("H", h), ("S", s), ("V", v)]
    if model == "YCrCb":
        y, cr, cb = cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb))
        return [("Y", y), ("Cr", cr), ("Cb", cb)]
    b, g, r = cv2.split(bgr)
    return [("R", r), ("G", g), ("B", b)]


def gray_histogram(gray: np.ndarray) -> np.ndarray:
    """Topic 3: 256-bin histogram of a grayscale image (counts per intensity)."""
    return cv2.calcHist([to_gray(gray)], [0], None, [256], [0, 256]).ravel()


def color_histograms(img: np.ndarray) -> dict[str, np.ndarray]:
    """Topic 3: one 256-bin histogram per R, G, B channel."""
    return {name: cv2.calcHist([ch], [0], None, [256], [0, 256]).ravel()
            for name, ch in split_channels(img, "RGB")}


# ---------------------------------------------------------------- Topics 4, 5, 6
def equalize_hist(gray: np.ndarray) -> np.ndarray:
    """Topic 5: global histogram equalization (cv2.equalizeHist)."""
    return cv2.equalizeHist(to_gray(gray))


def apply_clahe(gray: np.ndarray, clip_limit: float = 2.0, tile: int = 8) -> np.ndarray:
    """Topic 5: CLAHE (Contrast Limited Adaptive Histogram Equalization) on a gray image."""
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tile), int(tile)))
    return clahe.apply(to_gray(gray))


def clahe_on_y(img: np.ndarray, clip_limit: float = 2.0, tile: int = 8) -> np.ndarray:
    """Topics 5 + 11: CLAHE on the Y (brightness) channel of YCrCb, colors stay unchanged."""
    ycrcb = cv2.cvtColor(ensure_bgr(img), cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    y = apply_clahe(y, clip_limit, tile)
    return cv2.cvtColor(cv2.merge([y, cr, cb]), cv2.COLOR_YCrCb2BGR)


def threshold(gray: np.ndarray, method: str = "binary", thresh: int = 127,
              block_size: int = 11, c: int = 2) -> tuple[np.ndarray, float | None]:
    """Topic 4: thresholding. Returns (binary image, threshold used or None for adaptive)."""
    g = to_gray(gray)
    if method == "binary":
        t, out = cv2.threshold(g, int(thresh), 255, cv2.THRESH_BINARY)
    elif method == "binary_inv":
        t, out = cv2.threshold(g, int(thresh), 255, cv2.THRESH_BINARY_INV)
    elif method == "otsu":
        t, out = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    elif method in ("adaptive_mean", "adaptive_gaussian"):
        kind = cv2.ADAPTIVE_THRESH_MEAN_C if method == "adaptive_mean" else cv2.ADAPTIVE_THRESH_GAUSSIAN_C
        out = cv2.adaptiveThreshold(g, 255, kind, cv2.THRESH_BINARY, _odd(block_size, 3), int(c))
        return out, None
    else:
        raise ValueError(f"unknown threshold method: {method}")
    return out, float(t)


def blur(img: np.ndarray, method: str = "gaussian", ksize: int = 5, sigma: float = 0.0) -> np.ndarray:
    """Topic 6: smoothing filters: mean (box), Gaussian or median. Kernel size is made odd."""
    k = _odd(ksize)
    if method == "mean":
        return cv2.blur(img, (k, k))
    if method == "gaussian":
        return cv2.GaussianBlur(img, (k, k), float(sigma))
    if method == "median":
        return cv2.medianBlur(img, k)
    raise ValueError(f"unknown blur method: {method}")


def add_noise(img: np.ndarray, kind: str = "gaussian", amount: float = 0.05, seed: int | None = 0) -> np.ndarray:
    """Add Gaussian or salt-and-pepper noise so the effect of the filters (Topic 6) is visible."""
    if kind == "none" or amount <= 0:
        return img.copy()
    rng = np.random.default_rng(seed)
    if kind == "gaussian":
        noise = rng.normal(0, 255 * amount, img.shape)
        return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if kind == "salt_pepper":
        out = img.copy()
        mask = rng.random(img.shape[:2])
        out[mask < amount / 2] = 0
        out[mask > 1 - amount / 2] = 255
        return out
    raise ValueError(f"unknown noise kind: {kind}")


# ---------------------------------------------------------------- Topics 7, 8
def morphology(binary: np.ndarray, op: str = "erode", ksize: int = 3,
               shape: str = "rect", iterations: int = 1) -> np.ndarray:
    """Topic 7: erosion, dilation, opening or closing with a rect/ellipse/cross kernel."""
    shapes = {"rect": cv2.MORPH_RECT, "ellipse": cv2.MORPH_ELLIPSE, "cross": cv2.MORPH_CROSS}
    kernel = cv2.getStructuringElement(shapes.get(shape, cv2.MORPH_RECT), (_odd(ksize), _odd(ksize)))
    it = max(int(iterations), 1)
    if op == "erode":
        return cv2.erode(binary, kernel, iterations=it)
    if op == "dilate":
        return cv2.dilate(binary, kernel, iterations=it)
    if op == "open":
        return cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=it)
    if op == "close":
        return cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=it)
    raise ValueError(f"unknown morphology op: {op}")


def sobel(gray: np.ndarray, direction: str = "magnitude", ksize: int = 3) -> np.ndarray:
    """Topic 8: Sobel gradient in x, y, or the magnitude sqrt(Gx^2 + Gy^2), scaled to uint8."""
    g = to_gray(gray).astype(np.float32)
    k = min(_odd(ksize), 31)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=k)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=k)
    if direction == "x":
        out = np.abs(gx)
    elif direction == "y":
        out = np.abs(gy)
    else:
        out = cv2.magnitude(gx, gy)
    return cv2.convertScaleAbs(out, alpha=255.0 / out.max()) if out.max() > 255 else cv2.convertScaleAbs(out)


def laplacian(gray: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Topic 8: Laplacian (second derivative) edge response, absolute value as uint8."""
    return cv2.convertScaleAbs(cv2.Laplacian(to_gray(gray), cv2.CV_16S, ksize=min(_odd(ksize), 31)))


def canny(gray: np.ndarray, low: int = 100, high: int = 200, aperture: int = 3) -> np.ndarray:
    """Topic 8: Canny edge detector with hysteresis thresholds (low, high)."""
    return cv2.Canny(to_gray(gray), int(low), int(high), apertureSize=min(max(_odd(aperture), 3), 7))


# ---------------------------------------------------------------- geometry helpers
def resize_to_width(img: np.ndarray, width: int) -> np.ndarray:
    """Resize so the width is at most `width` pixels (never upscale)."""
    h, w = img.shape[:2]
    if width <= 0 or w <= width:
        return img.copy()
    return cv2.resize(img, (int(width), int(round(h * width / w))), interpolation=cv2.INTER_AREA)


def resize_max_side(img: np.ndarray, max_side: int) -> np.ndarray:
    """Resize so the longest side is at most `max_side` pixels (never upscale)."""
    h, w = img.shape[:2]
    if max(h, w) <= max_side:
        return img.copy()
    s = max_side / max(h, w)
    return cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)


def rotate_scale(img: np.ndarray, angle: float = 0.0, scale: float = 1.0) -> np.ndarray:
    """Rotate (degrees, counter-clockwise) and scale an image; the canvas grows so nothing is cut off."""
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), float(angle), float(scale))
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    new_w, new_h = int(round(h * sin + w * cos)), int(round(h * cos + w * sin))
    m[0, 2] += new_w / 2 - w / 2
    m[1, 2] += new_h / 2 - h / 2
    return cv2.warpAffine(img, m, (new_w, new_h), flags=cv2.INTER_LINEAR, borderValue=0)


def colorize_map(values: np.ndarray) -> np.ndarray:
    """Normalize any float map to 0..255 and apply a color map (for heatmaps)."""
    norm = cv2.normalize(values.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.applyColorMap(norm, cv2.COLORMAP_VIRIDIS)
