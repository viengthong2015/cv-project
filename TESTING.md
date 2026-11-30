# Testing and evaluation

This file has three parts:

1. **Automated unit tests** (pytest) for `core/`, the translations and the slides server.
2. **Developer smoke test**: speed measured while building the app. It contains no accuracy numbers.
3. **Manual evaluation** with your own videos: five test cases, Precision / Recall / F1 and speed. The tables are **empty templates**. Fill them in only with results you actually measured.

---

## 1. Automated tests

```powershell
.venv\Scripts\activate
python -m pytest            # runs everything in tests/
```

| File | What it checks |
|---|---|
| `tests/test_image_ops.py` | grayscale formula, B/W, every threshold method (output shape + only 0/255), Otsu value, color channels, histograms, equalization, CLAHE (also on Y of YCrCb), filters, morphology, Sobel / Laplacian / Canny, resize, rotate/scale, noise |
| `tests/test_features.py` | Harris (corner positions + non-maximum suppression), Shi-Tomasi, template matching with every method, ORB/SIFT keypoints, BFMatcher + ratio test, drawing, rotation and scale invariance curves |
| `tests/test_faces.py` | cosine similarity (identical vectors = 1, orthogonal = 0, opposite = −1, zero vector), match % clipping, Accepted / Needs review / Rejected boundaries, Possible ≤ Accepted, presets, missing-model check, YuNet on a blank image, SFace embedding = 128 numbers with norm 1 |
| `tests/test_video_search.py` | video metadata, codec detection and "can the browser play it", bad video rejected, every-N-th-frame sampling, reading one frame by index, frame → timestamp, time formatting, grouping matches into appearances (gap < 2 s), threshold filtering, per-video summary (best % from all faces), choosing evidence from different moments, face box logged for every detected face, a full search on a small video |
| `tests/test_storage.py` | safe file names (also Lao names), file type and size limits, CSV/JSON save + load, UTF-8 BOM in CSV, delete-all, video details: save/load (Lao text), required-field check (name, date, Unit ID, valid location), removed with the video, list of Unit IDs, video library (only existing files, details merged, newest first, file time when the upload time is unknown) |
| `tests/test_face_registry.py` | automatic Face IDs (F-0001 …), register + load (Lao names, location, embedding), unique / non-empty Face ID, each photo stored once, deleting a face keeps a photo still used by another face, edit, newest first |
| `tests/test_report.py` | dashboard: status per video (found / review / not found), appearances, first seen, best % from all faces, videos without details, summary by Unit ID and by date, key findings (also when nothing is found); tracking map: sightings grouped and ordered in time (with and without recording start time), status filter, distance (haversine), markers at the same place spread apart, movement summary |
| `tests/test_i18n.py` | **lo.json and en.json have the same keys**, no empty texts, same `{placeholders}`, Lao file really contains Lao, English fallback in `t()` |
| `tests/test_presentation_server.py` | slides server serves HTML as HTML on 127.0.0.1 and tries the next port when one is busy |

**Last run (2026-11-29, Python 3.13, OpenCV-contrib 5.1, Streamlit 1.67, pandas 3.1):** `153 passed`.

---

## 2. Developer smoke test (speed only)

These runs were made while building the app, on this laptop (CPU only, no GPU). The three inputs were:

- `12.mp4`: your sample video, 9.1 s, 464 × 832, 30 FPS.
- `12_dark.avi`: the same clip at 30% brightness.
- `12_small.mp4`: the same clip at half size, 232 × 416.

The reference photo was `me.png` (face 1). Settings were the defaults at that time: frame interval 5, minimum face 30 px, processing width 640 (since 2026-11-30 the defaults are 20 px and 1280), denoise off, CLAHE off, Possible match 28%.

| Run | Software | Frames processed | Faces checked | Faces ≥ 28% saved | Total time | Speed |
|---|---|---|---|---|---|---|
| A | OpenCV 5.1, Streamlit 1.67 | 165 | 58 | 2 | 2.7 s | **5.9 s per minute of video** |
| B | OpenCV 4.13, Streamlit 1.57 | 165 | 60 | 3 | 4.1 s | **9.1 s per minute of video** |

Per video in run B: `12.mp4` took 2.11 s and checked 43 faces (3 saved). `12_dark.avi` took 1.64 s and checked 17 faces (0 saved). `12_small.mp4` took 0.33 s and found 0 faces, because they are smaller than 30 px.

**What this does and does not show:**

- The speed is measured.
- Whether the saved faces really are the target person was **not** checked, so **no Precision/Recall** comes from this run.
- The best score on `12.mp4` was 35.7% in run A and 37.0% in run B, on either side of the 36% default. Different OpenCV versions give slightly different scores near the threshold. That is exactly why "Needs review" exists.

---

## 3. Manual evaluation with your own videos

### 3.1 Preparation

1. Use only videos you are allowed to use, of people who agreed.
2. For every video, write down the **ground truth** before you search: when does the target person really appear? Use start and end times. If the person is not in the video, write "none".
3. Use the same reference photo for all tests. Use the default settings unless a test case says otherwise.
4. Start a search on **Person Search**. Results are saved for every face ≥ Possible match %, so you can compare 30 / 36 / 45% on **Results** **without searching again**. The presets set exactly these values: **Loose = 30%**, **Balanced = 36%**, **Strict = 45%**.

### 3.2 How to count

Count at the **appearance** level. The Results page groups accepted matches that are less than 2 s apart into one appearance.

- **TP (true positive):** an accepted appearance that overlaps a real appearance of the target.
- **FP (false positive):** an accepted appearance where the target is not there (wrong person, or no real appearance). Use the frame view and the video player to check, and the ✓ / ✗ buttons to mark "Needs review" rows. The **Evidence from the videos** section on Person Search shows the best matches, or the closest faces when nothing matched, which is useful for test case 4.
- **FN (false negative):** a real appearance of the target with no accepted appearance.

### 3.3 Formulas

- **Precision** = TP / (TP + FP). Of everything the app accepted, how much was correct.
- **Recall** = TP / (TP + FN). Of all real appearances, how many the app found.
- **F1-score** = 2 · Precision · Recall / (Precision + Recall). One number that balances both; it is high only when both are high.
- **Processing speed** = processing time (s) / (video length (s) / 60), in seconds per minute of video. The app shows it under **Person Search › Last search**.

A higher Accepted match % usually raises Precision (fewer false matches) and lowers Recall (more misses). Section 3.5 checks this on your own data.

### 3.4 Test cases (fill in after testing)

| # | Test case | Videos used | Ground truth (appearances) | TP | FP | FN | Precision | Recall | F1 | Time (s) | s / min video | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Target appears in one video | | | | | | | | | | | |
| 2 | Target in several videos, or several times in one video | | | | | | | | | | | |
| 3 | Several people, only one is the target | | | | | | | | | | | |
| 4 | Target is **not** in the video (expected: no accepted matches) | | none | – | | – | – | – | – | | | FP should be 0 |
| 5 | Different lighting or low resolution (try CLAHE on/off, Gaussian on/off) | | | | | | | | | | | |
| | **Total** | | | | | | | | | | | |

Use Accepted match % = 36% (Balanced) for this table.

### 3.5 Effect of the Accepted match % (all test cases together)

| Accepted match % | Preset | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| 30% | Loose | | | | | | |
| 36% | Balanced (default, SFace 0.363) | | | | | | |
| 45% | Strict | | | | | | |

**Conclusion (write after testing):** Explain which value gave the best F1 on your data, and whether that supports keeping 36% as the default.

### 3.6 Copy into the slides

When the tables are filled in, put the totals and the 30/36/45% table on **slide 10**. In `presentation/index.html`, replace the box that says "Results will be added after testing".
