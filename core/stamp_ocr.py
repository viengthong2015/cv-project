"""Read the date-time stamp burned into a video frame, e.g. "2026-11-23 19-09-10" (OCR with plain OpenCV).

The cameras print the recording time in yellow, monospaced digits on a dark box:  YYYY-MM-DD HH-MM-SS
(19 characters; ':' between the time parts also works). Steps (course topics: colour spaces, thresholding,
morphology, connected components, template matching):

1. Find the text line: yellow pixels (HSV range), joined into one line with a morphological closing.
2. Binarize the line on a "yellowness" channel (R+G)/2 - B with Otsu, at 3x size.
3. Lay out the 19 character cells: the 4 separators (small blobs at mid-height, positions 4, 7, 13, 16)
   give the character pitch of the monospaced font, so touching digits are still separated.
4. Each of the 14 digit cells is compared with the 10 digit templates (assets/ocr/digits.npz) by
   normalized correlation; the best one wins if it is clearly better than the second best.
5. The result must be a real date and time and every digit must match clearly, otherwise "" is returned
   (an unreadable stamp gives no time rather than a wrong one).
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

TEMPLATES_FILE = Path(__file__).resolve().parent.parent / "assets" / "ocr" / "digits.npz"
CELL_W, CELL_H = 16, 24                    # size every digit is normalized to
DIGIT_POS = (0, 1, 2, 3, 5, 6, 8, 9, 11, 12, 14, 15, 17, 18)
SEP_POS = (4, 7, 13, 16)
MIN_SCORE = 0.55                           # weakest accepted correlation of one digit
MIN_MARGIN = 0.05                          # the best digit must beat the second best by this much
SCALE = 3

_templates: np.ndarray | None = None


def yellow_mask(img: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (18, 90, 110), (42, 255, 255))


def line_candidates(img: np.ndarray, max_n: int = 4) -> list[tuple[int, int, int, int]]:
    """Boxes (x, y, w, h) that may hold a line of yellow text, widest first."""
    m = yellow_mask(img)
    h, w = m.shape
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, w // 60), max(3, h // 150)))
    closed = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    n, _, st, _ = cv2.connectedComponentsWithStats(closed)
    boxes = sorted([list(map(int, st[i][:4])) for i in range(1, n) if st[i][3] >= 6], key=lambda b: b[0])
    merged: list[list[int]] = []          # join pieces of one line (e.g. date and time split at the space)
    for b in boxes:
        for a in merged:
            overlap = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
            gap = b[0] - (a[0] + a[2])
            if overlap >= 0.5 * min(a[3], b[3]) and gap <= 2.5 * max(a[3], b[3]):
                x1, y1 = min(a[0], b[0]), min(a[1], b[1])
                x2, y2 = max(a[0] + a[2], b[0] + b[2]), max(a[1] + a[3], b[1] + b[3])
                a[:] = [x1, y1, x2 - x1, y2 - y1]
                break
        else:
            merged.append(b)
    out = []
    for x, y, bw, bh in merged:
        if 5 * bh <= bw <= 30 * bh:
            fill = cv2.countNonZero(m[y:y + bh, x:x + bw]) / float(bw * bh)
            if 0.08 < fill < 0.75:
                out.append((int(x), int(y), int(bw), int(bh)))
    return sorted(out, key=lambda b: -b[2])[:max_n]


def binarize(crop: np.ndarray) -> np.ndarray:
    """Text = 255 on a 3x enlarged crop (Otsu on the yellowness channel)."""
    big = cv2.resize(crop, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC).astype(np.int16)
    b, g, r = big[..., 0], big[..., 1], big[..., 2]
    yel = np.clip((r + g) // 2 - b, 0, 255).astype(np.uint8)
    _, bw = cv2.threshold(yel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return bw


def normalize_cell(cell: np.ndarray) -> np.ndarray:
    """A binary digit cell -> CELL_H x CELL_W float32 with zero mean and unit length (for correlation)."""
    v = cv2.resize(cell, (CELL_W, CELL_H), interpolation=cv2.INTER_AREA).astype(np.float32)
    v -= v.mean()
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def digit_cells(img: np.ndarray, box: tuple[int, int, int, int]) -> list[np.ndarray] | None:
    """The 14 normalized digit cells of the stamp in `box`, or None if the layout does not fit."""
    x, y, w, h = box
    pad = max(2, h // 3)
    y0, x0 = max(0, y - pad), max(0, x - pad)
    bw = binarize(img[y0:y + h + pad, x0:x + w + pad])
    n, _, st, cen = cv2.connectedComponentsWithStats(bw)
    comps = [(st[i], cen[i]) for i in range(1, n) if st[i][4] >= 6 * SCALE]
    if not comps:
        return None
    text_h = max(s[3] for s, _ in comps)
    tall = [(s, c) for s, c in comps if s[3] >= 0.6 * text_h]
    if not tall:
        return None
    top = min(s[1] for s, _ in tall)
    bottom = max(s[1] + s[3] for s, _ in tall)
    mid = (top + bottom) / 2
    seps = sorted(c[0] for s, c in comps
                  if s[3] <= 0.45 * text_h and abs(c[1] - mid) <= 0.3 * text_h and s[2] <= text_h)
    if len(seps) < 4:
        return None
    # choose 4 separators whose spacing fits positions 4, 7, 13, 16 of a monospaced line
    best = None
    for i in range(len(seps) - 3):
        for j in range(i + 1, len(seps) - 2):
            for k in range(j + 1, len(seps) - 1):
                for m in range(k + 1, len(seps)):
                    s = np.array([seps[i], seps[j], seps[k], seps[m]])
                    pitch = (s[3] - s[0]) / 12.0
                    err = np.abs(s - (s[0] + (np.array(SEP_POS) - 4) * pitch)).max()
                    if pitch > 0 and (best is None or err < best[0]):
                        best = (err, s[0], pitch)
    if best is None or best[0] > 0.25 * best[2]:
        return None
    _, c4, pitch = best
    if not 0.35 * text_h <= pitch <= 1.1 * text_h:
        return None
    cells = []
    for pos in DIGIT_POS:
        cx = c4 + (pos - 4) * pitch
        a, b = int(round(cx - pitch / 2)), int(round(cx + pitch / 2))
        if a < 0 or b > bw.shape[1]:
            return None
        cells.append(normalize_cell(bw[top:bottom, a:b]))
    return cells


def load_templates(path: Path = TEMPLATES_FILE) -> np.ndarray | None:
    """(10, CELL_H, CELL_W) digit templates 0-9, or None if the file is missing."""
    global _templates
    if _templates is None and Path(path).is_file():
        _templates = np.load(path)["digits"].astype(np.float32)
    return _templates


def classify(cells: list[np.ndarray], templates: np.ndarray) -> tuple[str, float, float]:
    """Digits of the cells, the weakest best score and the smallest margin to the second-best digit."""
    t = templates.reshape(10, -1)
    digits, worst, margin = [], 1.0, 1.0
    for c in cells:
        scores = t @ c.ravel()
        order = np.argsort(scores)[::-1]
        digits.append(str(int(order[0])))
        worst = min(worst, float(scores[order[0]]))
        margin = min(margin, float(scores[order[0]] - scores[order[1]]))
    return "".join(digits), worst, margin


def parse_digits(digits: str) -> str:
    """'20261123190910' -> '2026-11-23 19:09:10' ('' if it is not a real date and time)."""
    try:
        dt = datetime.strptime(digits, "%Y%m%d%H%M%S")
    except ValueError:
        return ""
    return dt.strftime("%Y-%m-%d %H:%M:%S") if 2000 <= dt.year <= 2100 else ""


def read_stamp(img: np.ndarray, templates: np.ndarray | None = None) -> str:
    """The date-time printed on the frame as 'YYYY-MM-DD HH:MM:SS', or '' if none can be read."""
    templates = load_templates() if templates is None else templates
    if img is None or templates is None:
        return ""
    for box in line_candidates(img):
        cells = digit_cells(img, box)
        if cells is None:
            continue
        digits, worst, margin = classify(cells, templates)
        text = parse_digits(digits)
        if text and worst >= MIN_SCORE and margin >= MIN_MARGIN:
            return text
    return ""
