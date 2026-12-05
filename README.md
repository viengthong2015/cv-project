# Multi-Video Face Search System (Computer Vision mini-project)

Upload a photo, pick one face, then upload a few short videos. The app finds that person in every video and shows for each match **which video, at what time, a snapshot and a similarity score**. Faces are detected with **YuNet** and compared with **SFace** embeddings (cosine similarity).

The app also contains a **CV Laboratory** that demonstrates all **16 course topics** on your own images and video frames. The whole interface is in **Lao and English**. Everything runs locally on an ordinary Windows laptop without a GPU.

![Home page](presentation/images/app_home_en.jpg)

---

## Features

- **Guided workflow (automatic next steps):** register a face → *Person Search* opens with that person → tick the videos and press *Search* → the *Dashboard* opens with the results. A step bar (① Person → ② Videos → ③ Results) shows where you are.
- **Reference Face (face registry):**
  - Upload a photo with one or more people, choose the face, and optionally give a person name and a location (map).
  - The Face ID is created automatically (F-0001, F-0002, …) or typed by you.
  - Registered faces and their photos are stored permanently in `data/faces/` and shown as a grid of face cards (photo, name, Face ID, date).
  - Each card has a **⋮ menu**: *View photo* (the original photo with the face box), *View details* (with edit name / location), *Search this person*, *Add new reference photo* and *Delete* (asks first). *Add new reference photo* is also the button above the grid.
- **Person Search:** choose a registered face or upload a photo (and pick the face if there are several; it can be saved to Reference Face), tick several stored videos, and search. The Dashboard shows the matching **clips**: each appearance plays from its start to its end, repeating.
- **Reference Face analysis:**
  - YuNet finds every face; numbered boxes and thumbnails let you pick the target.
  - SFace computes its 128-number embedding, which is stored with the registered face.
  - Shows the face histogram before and after CLAHE, and template matching that finds the face crop again.
- **How the search works:**
  - Upload several MP4/AVI files and see their duration, resolution, FPS and frame count; remove any of them.
  - Reads every N-th frame, with optional resize, Gaussian denoise and CLAHE on Y (YCrCb), then YuNet + SFace and cosine similarity, with a progress bar per video.
  - **Evidence from the videos** right after the search: the best matches (one card per moment) with the face box, the whole frame, and the video playing from that time. If nothing matched, it shows the 3 closest faces the search checked (Rejected), so you can see what was compared.
- **Adjustable match %:**
  - Two sliders: *Accepted* (default 36% ≈ SFace's 0.363) and *Possible* (default 28%). Possible can never be higher than Accepted.
  - Presets: Strict, Balanced, Loose.
  - Live preview: "X accepted, Y to review".
- **Results:**
  - The sliders re-filter the saved results instantly; no new search is needed.
  - Filter by video and status, and sort by match %. Mark "Needs review" rows as correct or wrong.
  - Per-video summary and bar chart, plus a histogram of every match % with both thresholds.
  - Click a row to see the full frame and play the video from that time.
  - Appearances: matches less than 2 s apart are grouped.
  - Export to CSV (UTF-8 with BOM, so Lao opens in Excel). One button deletes all data.
- **CV Laboratory:**
  - 5 tabs: Basics & Color, Enhancement, Morphology & Edges, Features & Matching, and Video.
  - Every technique is labelled with its course topic number and has a "How it works" panel with a LaTeX formula.
- **Video library (permanent storage):**
  - Every uploaded video is stored on this computer and stays available after the app is closed or restarted.
  - The files are in `data/uploads/videos/`; their details (name, date, Unit ID, location, original file name, size, upload time) are in the JSON database `data/uploads/videos/videos.json`.
  - The **Video library** page shows every stored video as a grid of cards (preview picture, length, name, date, Unit ID) with filters.
  - Browsers play MP4 with H.264, VP9 or AV1. For other files (e.g. AVI), a time slider shows the frames instead.
  - Each card has a **⋮ menu**: *Play*, *View details* (details, location map, edit), *Search this video*, *Add new videos* and *Delete* (asks first). *Add new videos* is also the button above the grid.
- **Search by photo (who is this?):** on Person Search, the tab *Search by photo* takes a photo, lets you choose a face and compares it with every registered person (1:N identification, best match over all of a person's reference photos). Up to 3 people at or above *Possible match %* are shown with their match % and all their registered details; one click searches the videos for that person. If nobody matches, the face itself can be searched without registering it.
- **Choose the videos to search:** Person Search lists the stored videos with checkboxes (*Select all* / *Clear*). Only the ticked videos are searched; new uploads are ticked automatically.
- **Video details (required for every upload):** video name, recording date (date picker), optional recording start time (then the dashboard shows the real clock time of every detection), Unit ID (pick one used before or type a new one) and the location, chosen by clicking on an interactive map. The map is Google Maps when an API key is set, otherwise OpenStreetMap (see *Google Maps* below). Details can be edited later; videos uploaded earlier without details show a warning.
- **Dashboard:** summary of the last search:
  - **tracking map**:
    - every sighting of the person is a numbered marker in time order, joined by a dashed line that shows the movement;
    - green markers are accepted sightings, orange ones need review, and grey dots are searched places without a sighting;
    - a label under each marker shows the video's Unit ID and the date and time of the sighting;
    - **time printed in the video:** when a video has a date-time stamp burned into the picture (yellow digits on a dark box, `YYYY-MM-DD HH-MM-SS`), the search reads it with OpenCV (`core/stamp_ocr.py`: yellow thresholding, Otsu, connected components, digit template matching) and uses it as the sighting time. This takes priority over the recording start time. The reads of one video are combined into one clock offset, so a frame with an unreadable or misread stamp still gets the right time. A stamp that cannot be read clearly gives no time rather than a wrong one. The digit templates (`assets/ocr/digits.npz`) can be rebuilt from another stamped video with `tools/build_stamp_templates.py`;
    - clicking a marker opens a popup (reference photo + detected face, person name, Face ID, date & time, video name, Unit ID, location) and an information panel with the clip;
    - a replay slider, *Previous / Next* and a timeline follow the movement step by step, with a summary (sightings, places, km, first/last time);
  - statistic cards and key findings written as sentences;
  - a map of the video locations (green = target found, orange = only results to review, grey = not found);
  - charts per video, per Unit ID and per recording date, plus the match % histogram;
  - a table of every video with its details and results, exportable as CSV;
  - filters by Unit ID and date.
- **Two languages:** ລາວ / English selector at the top of the sidebar (default Lao). All text lives in `i18n/lo.json` and `i18n/en.json`. Noto Sans Lao is bundled, so it works offline.
- **Presentation:** 12 HTML/CSS slides. The 🎤 button opens them in a new tab through a small local server (127.0.0.1 only); online it shows them on an in-app Presentation page. They also open offline by double-clicking `presentation/index.html`.

## Checklist

- [x] Setup: folder structure, `requirements.txt`, `t()` language helper, bundled Lao font, model loading with a clear "missing model" message
- [x] Reference Face page (YuNet + SFace, numbered boxes, target selection, ★ histogram before/after CLAHE, ★ template matching)
- [x] Person Search page (frame sampling, preprocessing, matching, progress bars, sidebar settings, presets, live preview)
- [x] Full workflow tested on a real short video (see TESTING.md › smoke test)
- [x] Results page (re-filter without searching again, review marks, summary, bar chart, histogram with thresholds, frame + video, CSV export, delete all)
- [x] CV Laboratory: Basics & Color, Enhancement, Morphology & Edges, Features & Matching, Video tab, with "How it works" panels
- [x] All 16 course topics visible in the app (table below)
- [x] Every page checked in Lao and English (also after switching language in the middle of a page)
- [x] Unit tests (pytest) for `core/`, i18n key check, slides server: 115 passed
- [x] Evidence after the search: best matches with box + frame + video, or the closest faces when nothing matched
- [x] README.md, TESTING.md (evaluation template; only measured numbers)
- [x] Presentation: 12 slides with real screenshots, topic badges, coverage map, print-to-PDF, speaker notes, 🎤 button
- [x] Video details on upload (name, date picker, Unit ID, map location) + edit form
- [x] Dashboard page (statistics, key findings, map, charts, table, CSV export)
- [x] Video library: permanent storage (files + videos.json), play any stored video, edit, delete
- [x] Reference Face as a permanent face registry (photo, face choice, optional name + map location, auto Face ID)
- [x] Dashboard tracking map: numbered sightings in time order, movement path, popups with person / date & time / video / location, info panel with clip, replay, timeline
- [x] Person Search (renamed): registered face or uploaded photo, several videos, automatic next steps, results dashboard with clips
- [x] Person Search: choose which stored video(s) to search; checked after a full server restart
- [ ] **You (optional):** add a Google Maps API key to use Google Maps instead of OpenStreetMap
- [ ] **You:** run the five manual test cases and fill in TESTING.md and slide 10
- [ ] **You:** put your name, your teacher and the date on slide 1 (`presentation/index.html`, search for `EDIT ME`)
- [ ] **You:** review the Lao text in `i18n/lo.json` and `presentation/index.html`

---

## Installation

Requirements: **Python 3.10 or newer** on Windows 10/11, macOS or Linux. No GPU is needed.

```powershell
cd cv-project
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` installs `opencv-contrib-python-headless`, `numpy`, `streamlit`, `pandas` and `pytest`. "Headless" means OpenCV without GUI windows (`cv2.imshow`), which this app never uses; it is required on Streamlit Community Cloud (see below).

> **Note:** install only **one** OpenCV package per environment (`opencv-python`, `opencv-contrib-python` or their `-headless` versions); they all share the `cv2` package. Every function this app uses (YuNet, SFace, SIFT, ORB, …) is in all of them for OpenCV ≥ 4.8, so an existing OpenCV install works too. Tested with OpenCV 4.13 and 5.1, Streamlit 1.57 and 1.67.

## Model download

The app needs two ONNX models from the **OpenCV Zoo**. Put them in the **`models/`** folder next to `app.py`:

| File | Size | Download |
|---|---|---|
| `face_detection_yunet_2023mar.onnx` | 0.23 MB | https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx |
| `face_recognition_sface_2021dec.onnx` | 38.7 MB | https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx |

```powershell
curl.exe -L -o models/face_detection_yunet_2023mar.onnx https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
curl.exe -L -o models/face_recognition_sface_2021dec.onnx https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx
```

If a file is missing, the app downloads it from these links the first time a page needs it (about 39 MB, once). If the download fails (no internet), the page shows a red message with the missing file name and the links. The model files are not committed to git (`.gitignore`).

## Deploy to Streamlit Community Cloud

1. Push the project to GitHub (the `.gitignore` already leaves out `data/`, `models/*.onnx` and `.streamlit/secrets.toml`).
2. On share.streamlit.io create an app with main file `app.py`.
3. Optional Google Maps key: *App settings › Secrets*, paste the same lines as in `.streamlit/secrets.toml`. Without a key the maps use OpenStreetMap.

Things that differ from running on your own computer:

- **OpenCV must be the headless package.** The normal `opencv-python` / `opencv-contrib-python` needs the Linux library `libGL.so.1`, which the cloud does not have, so `import cv2` fails with an `ImportError`. `requirements.txt` already uses `opencv-contrib-python-headless`.
- **Models** are downloaded automatically on the first visit (see Model download).
- **Presentation:** the 🎤 button opens the slides on the in-app Presentation page (the local slide server on `127.0.0.1` is only used on your own computer).
- **Storage is temporary.** Uploaded videos, registered faces and search results are deleted when the app restarts or goes to sleep.
- **Privacy:** on the cloud, uploaded photos and videos are processed on Streamlit's servers, not on your computer. Use only test videos you are allowed to share.

## How to run

```powershell
.venv\Scripts\activate
streamlit run app.py
```

The browser opens at http://localhost:8501. Use it in this order:

1. **Video library:** click *Add new videos*, fill in each video's name, date, Unit ID and location (click on the map) and click *Save videos*. Stored videos stay there; play them at any time.
2. **Reference Face:** click *Add new reference photo*, upload a photo, choose the face, optionally add a name and location, and click *Register*. *Person Search* opens automatically with this person.
3. **Person Search:** the stored videos are ticked; untick the ones you do not need and click *Search N video(s)*. You can also choose another registered face or upload a photo here.
4. **Dashboard** (opens automatically) and **Results:** see the matching clips, summary, map and charts; adjust the sliders, review results and export the CSV.
5. **CV Laboratory:** upload any image and try the techniques.

The **🎤 Presentation** button in the sidebar and on Home opens the slides at `http://127.0.0.1:8600/index.html`, or the next free port if 8600 is busy. When the app runs online (Streamlit Cloud), the button opens the **Presentation** page inside the app instead, because `127.0.0.1` would be the visitor's own computer. Click the slides, then use ← → to change slides, F for full screen and L for Lao ↔ English.

### Google Maps (optional)

The location picker and the dashboard map use **OpenStreetMap** by default (free, no key). To use **Google Maps** instead:

1. In the Google Cloud Console, create an API key and enable the **Maps JavaScript API** (Google requires a billing account).
2. Restrict the key to HTTP referrers `http://localhost:8501/*`.
3. Create `.streamlit/secrets.toml` next to `config.toml`:

   ```toml
   GOOGLE_MAPS_API_KEY = "your-key-here"
   ```

4. Restart the app. The caption under the map then says *Map: Google Maps*. If the key is wrong or blocked, the map switches back to OpenStreetMap by itself.

Both maps need internet for the map tiles. Without internet, type the coordinates under *Type the coordinates instead*. `secrets.toml` is in `.gitignore`, so the key is never committed.

### DHIS2 lists: nationality and address (optional)

Two parts of **Reference Face › Register a new person** come from DHIS2:

- **Nationality** comes from the option set *Countries* (`Zd0Zy8VfMls`). The person record stores the option name and code, e.g. `Laos` / `LA`.
- **Current address** comes from the organisation unit groups *Provinces* (`jblbYwuvO33`), *Districts* (`Zh1inFu0Z2O`) and *Villages* (`dGSmKUusVZG`). Each list shows only the units inside the one chosen above it. The record stores the Lao name and the organisation unit ID of each level. The person's **location** is set automatically from the village's DHIS2 coordinates and cannot be picked on the map by hand. The map is read-only, and a village without coordinates in DHIS2 gives no location.

To load the lists live from the server, add this to `.streamlit/secrets.toml`:

```toml
[dhis2]
url = "https://dhis2.asia/chilao"
username = "your-user"
password = "your-password"
nationality_option_set = "Zd0Zy8VfMls"
province_group = "jblbYwuvO33"
district_group = "Zh1inFu0Z2O"
village_group = "dGSmKUusVZG"
```

The app reloads the nationality list at most once an hour and the address lists at most once a day; the address download takes about 5–10 seconds. Without these settings, or when the server cannot be reached, it uses the saved copies in `assets/dhis2/`.

Settings are in `.streamlit/config.toml`:

- The app listens on `localhost` only.
- Usage statistics are off.
- The upload limit is 200 MB per video and 20 MB per image.

## Project structure

```
cv-project/
├── app.py                  # entry point: page config, language selector, navigation, Home page
├── pages/                  # one file per page
│   ├── reference.py        #   Reference Face
│   ├── search.py           #   Person Search
│   ├── results.py          #   Results
│   ├── library.py          #   Video library (grid of stored videos; ⋮ menu: play, details, edit, delete)
│   ├── dashboard.py        #   Dashboard (statistics, findings, map, charts)
│   ├── lab.py              #   CV Laboratory (5 tabs)
│   └── presentation.py     #   the slides inside the app (used online; not in the menu)
├── core/                   # processing only (no UI code)
│   ├── faces.py            #   YuNet + SFace loading (cached), detect, align, embed, cosine, thresholds
│   ├── video_search.py     #   probe, frame sampling, preprocessing, search, appearance grouping, summaries
│   ├── image_ops.py        #   all Lab image processing (also used by the pipeline: Gaussian, CLAHE on Y)
│   ├── features.py         #   corners, template matching, ORB, SIFT, BFMatcher, invariance curves
│   ├── face_registry.py    #   registered faces: Face IDs, photos, crops, embeddings (data/faces)
│   ├── report.py           #   dashboard numbers: per video, per unit, per date, key findings
│   └── storage.py          #   safe uploads, video details (videos.json), CSV/JSON results, delete-all
├── ui/                     # shared Streamlit helpers (keeps pages short, no duplicated code)
│   ├── common.py           #   state, CSS + Lao font, sidebar, threshold sliders, "How it works"
│   ├── lab_techniques.py   #   Lab technique registry (used by the technique tabs and the Video tab)
│   ├── faces_ui.py         #   pick a face in a photo, register it, face analysis, search target
│   ├── tiles.py            #   card grid with ⋮ menu + dialogs (Video library, Reference Face)
│   ├── tracking.py         #   dashboard tracking map: sightings, popups, info panel, replay, timeline
│   ├── videos.py           #   stored videos: upload with details, edit, remove, thumbnails, player / clips
│   ├── evidence.py         #   evidence after a search (best matches / closest faces + video)
│   ├── video_form.py       #   video details form (name, date, Unit ID, location)
│   ├── map_picker/         #   map component (Google Maps or OpenStreetMap via bundled Leaflet, BSD-2)
│   └── presentation.py     #   local http.server for the slides + 🎤 button
├── i18n/                   # lo.json, en.json and the t() helper
├── assets/fonts/           # Noto Sans Lao (SIL Open Font License, OFL.txt)
├── models/                 # the two .onnx files (download, not committed)
├── data/                   # uploads/videos (+ videos.json), snapshots/, results/ (created by the app)
├── presentation/           # index.html, style.css, script.js, images/, fonts/, notes.md
├── tests/                  # pytest tests for core/, i18n and the slides server
├── .streamlit/config.toml
├── requirements.txt
├── README.md
└── TESTING.md
```

## Data storage

Everything is stored in files under `data/`, so it survives closing and restarting the app:

| What | Where | Format |
|---|---|---|
| Videos | `data/uploads/videos/<file>` | the uploaded MP4/AVI file (safe file name) |
| Video database | `data/uploads/videos/videos.json` | JSON: name, recording date, optional start time, Unit ID, latitude/longitude, original file name, size, upload time |
| Registered faces | `data/faces/faces.json`, `data/faces/photos/`, `data/faces/crops/` | JSON (Face ID, name, location, box, 128-number embedding, date) + JPG/PNG/WEBP/BMP |
| Last search | `data/results/matches.csv/.json`, `detections.csv`, `summary.json` | CSV (UTF-8 with BOM) / JSON |
| Snapshots of matches | `data/snapshots/<video>/` | JPG |

Registered faces (including their 128-number embeddings) are stored so they can be searched again later; a face picked from an uploaded photo is stored too unless you untick *Also save this face in Reference Face*. Delete a face on *Reference Face* or everything with *Results › Delete all data*. **Results › Delete all data** removes everything in `data/`.

## Workflow

```mermaid
flowchart LR
    A[Photo] --> B[YuNet: detect faces<br/>box + 5 landmarks]
    B --> C[Pick target face]
    C --> D[SFace: align 112×112<br/>→ 128-number embedding]
    V[Videos MP4 / AVI] --> F[Read every N-th frame<br/>t = n / FPS]
    F --> G[Resize · Gaussian denoise · CLAHE on Y]
    G --> H[YuNet + SFace on every face]
    D --> I[Cosine similarity → match %]
    H --> I
    I --> J{match %}
    J -- "≥ Accepted (36%)" --> K[Accepted]
    J -- "≥ Possible (28%)" --> L[Needs review]
    J -- "lower" --> M[Rejected]
    K --> N[Results: video, time, snapshot, score<br/>appearances, CSV]
    L --> N
```

## Course topic coverage

★ = also used in the real face-search pipeline, not only in the Lab.

| Course topic | Where it appears in the app |
|---|---|
| 1. Black-and-white images | Lab › Basics & Color: convert to a binary (B/W) image with a threshold slider |
| 2. Grayscale images | Lab › Basics & Color: weighted formula 0.299R + 0.587G + 0.114B (vs average). ★ Grayscale input for ORB/SIFT and template matching (Reference Face) |
| 3. Image histograms | Lab › Basics & Color: grayscale and per-channel RGB histograms. ★ Reference Face shows the face histogram before and after CLAHE |
| 4. Thresholding | Lab › Enhancement: binary, inverse, Otsu (shows the chosen T) and adaptive (mean / Gaussian) |
| 5. Histogram equalization | Lab › Enhancement: global equalization vs CLAHE with histograms. ★ Optional CLAHE preprocessing in Person Search |
| 6. Image filtering | Lab › Enhancement: mean, Gaussian and median with kernel-size slider (optional added noise). ★ Optional Gaussian denoise in Person Search |
| 7. Morphological operations | Lab › Morphology & Edges: erosion, dilation, opening, closing on the Otsu image (kernel shape, size, iterations) |
| 8. Edge detection | Lab › Morphology & Edges: Sobel x / y / magnitude, Laplacian, Canny (low/high thresholds) |
| 9. Template matching | Lab › Features & Matching: `cv2.matchTemplate` with a method selector and score map. ★ Locates the selected face crop inside the reference photo |
| 10. ORB and SIFT matching | Lab › Features & Matching: ORB and SIFT keypoints; ORB vs SIFT on two images with number of keypoints, good matches and time |
| 11. Color models | Lab › Basics & Color: RGB / HSV / YCrCb channel views. ★ CLAHE is applied to the Y channel of YCrCb |
| 12. Corner interest points | Lab › Features & Matching: Harris (with non-maximum suppression) and Shi-Tomasi with quality / threshold sliders |
| 13. Invariant feature detection | Lab › Features & Matching: rotate / scale sliders on the second image + chart of good matches vs angle and vs scale for ORB and SIFT |
| 14. Feature matching | Lab › Features & Matching: BFMatcher (Hamming for ORB, L2 for SIFT) with Lowe's ratio test, matches drawn between the images |
| 15. Video processing | ★ Person Search: `cv2.VideoCapture`, metadata, every-N-th-frame sampling, frame → timestamp, grouping into appearances. Lab › Video tab |
| 16. Object detection & recognition | ★ YuNet face detection + SFace face recognition (the core feature) |

Every technique in the Lab is labelled like "Topic 4 – Thresholding", and the slides map each topic to a slide (slide 5).

## Algorithm summary

| Step | Method | Details |
|---|---|---|
| Face detection | YuNet (`cv2.FaceDetectorYN`) | Score threshold 0.7, NMS 0.3. Large photos are shrunk to 1280 px for detection and the boxes are scaled back. Faces are numbered left to right. |
| Alignment + embedding | SFace (`cv2.FaceRecognizerSF`) | `alignCrop` uses the 5 landmarks to make a 112×112 face; `feature` gives 128 numbers, L2-normalised. |
| Comparison | Cosine similarity | cos θ = a·b / (‖a‖‖b‖); match % = clip(100·cos θ, 0, 100). This is a **similarity score, not a probability**. |
| Decision | Two thresholds | ≥ Accepted % (36) → Accepted; ≥ Possible % (28) → Needs review; lower → Rejected. Presets: Strict 45/36, Balanced 36/28, Loose 30/22. |
| Video reading | Frame sampling | `grab()` every frame, `retrieve()` only every N-th; the video is never loaded into memory and the capture is always released. Time = frame / FPS. |
| Preprocessing | Resize, Gaussian, CLAHE | Shrink to processing width (never enlarge); optional 5×5 Gaussian; optional CLAHE (clip 2, 8×8) on Y of YCrCb. |
| Storage | CSV / JSON + JPG | Every face ≥ Possible % is saved with a full-frame snapshot and a face crop. Every detected face's score and box are logged (no image) for the histogram, the live preview and the "closest faces" evidence (the frame is read again from the video). |
| Appearances | Time grouping | Accepted matches less than 2 s apart form one appearance (start, end, best %, count). |
| Classic CV (Lab only) | ORB, SIFT, BFMatcher, Harris, template matching | Teaching only. **Never used for face recognition.** |

## Testing

```powershell
python -m pytest
```

See **[TESTING.md](TESTING.md)** for what the tests cover, the measured speed, and the template for the five manual test cases (Precision, Recall, F1, speed, and the 30/36/45% comparison).

## Privacy

- **Maps:** the map downloads only map tiles from OpenStreetMap or Google, which can see the map area being viewed. No image, video, face or embedding is ever sent. The video details stay in `data/uploads/videos/videos.json`.

- All processing happens on this computer; nothing is sent anywhere. Streamlit usage statistics are switched off, and the app and the slides server listen on localhost only.
- Registered faces (photo, face crop, 128-number embedding) are stored only in `data/faces/` on this computer. Delete one face on *Reference Face*; **Results › Delete all data** removes every upload, registered face, snapshot and result.
- Use only videos you are allowed to use, of people who agreed.

## Languages

- The ລາວ / English selector sits at the top of the sidebar; the choice is kept when you change page.
- All UI text is in `i18n/lo.json` and `i18n/en.json`. Edit the Lao text there; the keys must stay the same, and `tests/test_i18n.py` checks this. A missing Lao text falls back to English.
- Formulas, code names (`cv2.Canny`) and algorithm names (ORB, SIFT) stay in English.
- Lao is never drawn on images (OpenCV cannot render it); images only carry numbers.
- Streamlit's own file-upload button text is translated with CSS, because Streamlit has no setting for it.

## Limitations and future work

- **Lighting:** dark scenes give fewer detections; CLAHE on Y helps only partly.
- **Angles:** side views and turned heads lower the similarity.
- **Low resolution:** faces smaller than about 30 px give unreliable scores; the *Minimum face size* setting skips them.
- **Speed:** CPU only. A 1-minute video takes roughly 6–9 s with the default settings on this laptop (TESTING.md); smaller frame intervals and larger widths are slower.
- **Browser playback:** browsers cannot play AVI, and only H.264 MP4 plays inline; the snapshot is always shown.
- **Future work:** several reference photos per person (average embedding); tracking faces between frames; GPU or batched inference; exporting short clips around each appearance.

## Troubleshooting

| Problem | Fix |
|---|---|
| Red "Model file(s) missing" message | The automatic download failed (no internet). Download both `.onnx` files into `models/` (see above) and reload. |
| `ImportError` for `cv2` on Streamlit Cloud | `requirements.txt` must list `opencv-contrib-python-headless`, not `opencv-contrib-python`. Push the change and reboot the app (*Manage app › Reboot*). |
| `ImportError` for `cv2` after installing several OpenCV packages | `pip uninstall opencv-python opencv-contrib-python opencv-python-headless opencv-contrib-python-headless`, then `pip install -r requirements.txt`. |
| Port 8501 busy | `streamlit run app.py --server.port 8502` |
| Presentation button is greyed out | `presentation/index.html` is missing. |
| No matches although the person is visible | Lower *Minimum face size*, use a larger *Processing width*, turn on CLAHE, or try the *Loose* preset. |
