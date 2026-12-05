"""Build the digit templates assets/ocr/digits.npz for core/stamp_ocr.py from one stamped video.

Usage (from the project folder):
    python tools/build_stamp_templates.py <video.mp4> <first frame's stamp as 14 digits, e.g. 20261123190900>

The video must be at least ~10 s long without a minute change, so the seconds digit shows 0-9.
Each time the last digit changes, the seconds count up by one; this labels every digit cell, and the
template of a digit is the mean of all its cells. The script then reads every frame again and prints
how many reads agree with the labels.
"""
import sys, cv2, numpy as np
from collections import Counter
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from core import stamp_ocr as so
VIDEO, FIRST = sys.argv[1], sys.argv[2]          # e.g. "20261123190900"
def frames():
    cap = cv2.VideoCapture(VIDEO)
    while True:
        ok, img = cap.read()
        if not ok: return
        yield img
cells_all = []
for img in frames():
    cells = None
    for box in so.line_candidates(img):
        cells = so.digit_cells(img, box)
        if cells: break
    cells_all.append(cells)
print("frames", len(cells_all), "with layout", sum(c is not None for c in cells_all))
start_s = int(FIRST[12:])
labels, run, prev = [], 0, None
for c in cells_all:
    if c is None:
        labels.append(None); continue
    if prev is not None and float(c[13].ravel() @ prev.ravel()) < 0.8:
        run += 1
    prev = c[13]
    s = start_s + run
    labels.append(FIRST[:12] + f"{s // 10}{s % 10}")
print("seconds counted:", run)
acc = {d: [] for d in range(10)}
for c, lab in zip(cells_all, labels):
    if c is not None:
        for cell, ch in zip(c, lab):
            acc[int(ch)].append(cell)
print({d: len(v) for d, v in acc.items()})
tm = np.stack([so.normalize_cell(np.mean(acc[d], axis=0)) for d in range(10)])
so.TEMPLATES_FILE.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(so.TEMPLATES_FILE, digits=tm)
so._templates = None
reads = [so.read_stamp(img) for img in frames()]
fmt = lambda l: f"{l[:4]}-{l[4:6]}-{l[6:8]} {l[8:10]}:{l[10:12]}:{l[12:]}"
print("read", sum(bool(r) for r in reads), "of", len(reads),
      "| agree with labels", sum(r == fmt(l) for r, l in zip(reads, labels) if l))
seq = [r for r in reads if r]
print("monotonic:", all(a <= b for a, b in zip(seq, seq[1:])), "| first", seq[0], "last", seq[-1])
t = so.load_templates().reshape(10, -1); sim = t @ t.T; np.fill_diagonal(sim, -1)
print("closest pair of templates: corr", round(float(sim.max()), 3), np.unravel_index(sim.argmax(), sim.shape))
