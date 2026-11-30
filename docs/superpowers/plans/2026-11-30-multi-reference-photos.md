# Several Reference Photos per Face ID — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One Face ID holds several reference photos; Person Search scores every video face against all of them (best match) and records which photo matched.

**Architecture:** `core/face_registry.py` stores `photos: [...]` per person and migrates old one-photo records on read. `core/faces.best_match` is the single best-of-K cosine function, used by `core/video_search.search_video` and by the add-photo warning. The session target carries a (K,128) matrix plus the K aligned faces; at search time the K faces are copied to `data/results/ref_<n>.jpg`, and every match/detection row gets `ref_no`.

**Tech Stack:** Python, OpenCV (YuNet + SFace), NumPy, pandas, Streamlit ≥ 1.57, pytest (run with `.venv/Scripts/python.exe -m pytest`).

**Spec:** `docs/superpowers/specs/2026-11-30-multi-reference-photos-design.md`

## Global Constraints

- Matching rule: **best match** — `score = max over reference photos of cosine(ref, face)`; `ref_no = argmax + 1` (1-based).
- Thresholds unchanged: Accepted 36 %, Possible 28 % (`fc.DEFAULT_ACCEPT_PCT`, `fc.DEFAULT_POSSIBLE_PCT`).
- Add-photo warning when the new face's best similarity to the person's photos is **below Accepted %** (`ss.accept_pct`); adding then needs a confirm tick box.
- The last photo of a person cannot be removed (`ValueError("last_photo")`).
- Same `photo` file + same face box (every coordinate within 2 px) on the same person → `ValueError("photo_already_added")`.
- Copy fixed by the spec: ⋮ menu item **"Add photo to this person"**; top button **"Register new person"**.
- Every new/changed UI string exists in both `i18n/en.json` and `i18n/lo.json` with identical keys and placeholders (`tests/test_i18n.py`). The user reviews the Lao.
- Old data keeps working: one-photo records in `faces.json`, saved results without a `ref_no` column.
- Never invent accuracy numbers; slides and TESTING.md are not touched.
- Manual testing only on a copy of the project in the scratchpad — never write to the user's `data/`.
- Commits only when the user asks (project rule) — no commit steps below.

## Review Focus

1. A browser session that still holds an old target dict (`"embedding"`, no `"embeddings"`) after the code reloads → search must still run (Task 3 test `test_target_vectors_accepts_old_target`).
2. `data/results/matches.csv` saved before this change has no `ref_no` → Results, evidence, Dashboard map show "–" and do not crash (Task 2 test `test_ref_number_handles_missing_values`, Task 4 test `test_sightings_without_ref_no_column`).
3. Removing or adding a photo of the person who is the current search target → the target is rebuilt, so the next search uses the current photos (Task 5 manual check 4).
4. One group photo used by two photo entries (two people, or two faces of the same file) → removing one entry keeps the file (Task 1 test `test_delete_photo_keeps_file_used_elsewhere`).
5. A crop/aligned file missing on disk → tiles, target and search still work, the missing face is just not shown (Task 3 test `test_target_from_face_skips_missing_aligned`).

---

### Task 1: Registry stores several photos per person

**Files:**
- Modify: `core/face_registry.py` (whole module; docstring describes the new record)
- Test: `tests/test_face_registry.py`

**Interfaces:**
- Produces:
  - Record shape: `{face_id, name, lat, lng, created_at, origin, photos: [{photo, crop, aligned, box, embedding, source_name, added_at}]}` — no photo keys on the top level any more.
  - `load_faces(folder) -> dict[str, dict]` — every record normalized (old top-level `photo/crop/aligned/box/embedding/source_name` moved into `photos[0]`, `added_at = created_at`).
  - `register_face(...)` — same signature as today; creates the record with one photo.
  - `add_photo(face_id, embedding, crop_bgr, aligned_bgr, photo, box, source_name="", folder=FACES_DIR) -> dict` (the new photo entry). Raises `ValueError("face_not_found")` / `ValueError("photo_already_added")`.
  - `delete_photo(face_id, index: int, folder=FACES_DIR) -> None` (0-based index). Raises `ValueError("last_photo")`; unknown face/index → no-op.
  - `photos_of(face) -> list[dict]`, `cover(face) -> dict` (= `photos_of(face)[0]`), `face_vectors(face) -> np.ndarray` shape (K,128), rows L2-normalized.
  - `face_vector` is removed (only caller is `ui/faces_ui.py`, changed in Task 3).

- [ ] **Step 1: Write the failing tests** (reuse `_emb`, `_register`; add `_add(tmp_path, fid, seed, photo="", box=(5,6,30,32))` calling `reg.add_photo`)

```python
def test_register_creates_one_photo(tmp_path):
    rec = _register(tmp_path, "F-0001", source_name="a.jpg")
    assert len(rec["photos"]) == 1 and "embedding" not in rec
    assert reg.cover(rec)["source_name"] == "a.jpg"
    assert reg.face_vectors(rec).shape == (1, 128)

def test_add_photo_appends_and_vectors_follow_order(tmp_path):
    _register(tmp_path, "F-0001")
    _add(tmp_path, "F-0001", seed=5, box=(50, 6, 30, 32))
    f = reg.load_faces(tmp_path)["F-0001"]
    v = reg.face_vectors(f)
    assert v.shape == (2, 128) and np.allclose(np.linalg.norm(v, axis=1), 1)
    assert np.allclose(v[1], _emb(5), atol=1e-5)
    assert all(reg.abs_path(p["crop"]).is_file() for p in f["photos"])
    assert len({p["crop"] for p in f["photos"]}) == 2          # no file name clash

def test_add_photo_refuses_duplicate_and_unknown_face(tmp_path):
    photo = reg.save_photo(b"x", "a.jpg", tmp_path)
    _register(tmp_path, "F-0001", photo=photo)
    with pytest.raises(ValueError, match="photo_already_added"):
        _add(tmp_path, "F-0001", seed=9, photo=photo, box=(6, 7, 30, 31))   # within 2 px
    _add(tmp_path, "F-0001", seed=9, photo=photo, box=(60, 7, 30, 31))      # other face, same file: ok
    with pytest.raises(ValueError, match="face_not_found"):
        _add(tmp_path, "F-0099", seed=1)

def test_old_single_photo_record_is_migrated(tmp_path):
    # write the pre-change shape by hand, then load and save again
    old = {"F-0001": {"face_id": "F-0001", "name": "VT1", "lat": None, "lng": None, "photo": "p.png",
                      "crop": "c.jpg", "aligned": "a.jpg", "box": [1, 2, 3, 4],
                      "embedding": list(_emb(3)), "created_at": "2026-11-29T10:00:00",
                      "source_name": "me.png", "origin": "register"}}
    (tmp_path / reg.FACES_FILE).write_text(json.dumps(old), encoding="utf-8")
    f = reg.load_faces(tmp_path)["F-0001"]
    assert [p["crop"] for p in f["photos"]] == ["c.jpg"] and "crop" not in f
    assert f["photos"][0]["added_at"] == "2026-11-29T10:00:00" and f["name"] == "VT1"
    reg.update_face("F-0001", tmp_path, name="VT")
    raw = json.loads((tmp_path / reg.FACES_FILE).read_text(encoding="utf-8"))["F-0001"]
    assert "photos" in raw and "embedding" not in raw

def test_delete_photo_and_last_photo_is_protected(tmp_path):
    _register(tmp_path, "F-0001")
    p2 = _add(tmp_path, "F-0001", seed=5, box=(50, 6, 30, 32))
    reg.delete_photo("F-0001", 1, tmp_path)
    assert len(reg.load_faces(tmp_path)["F-0001"]["photos"]) == 1
    assert not reg.abs_path(p2["crop"]).exists()
    with pytest.raises(ValueError, match="last_photo"):
        reg.delete_photo("F-0001", 0, tmp_path)

def test_delete_photo_keeps_file_used_elsewhere(tmp_path):        # Review Focus 4
    photo = reg.save_photo(b"group", "g.jpg", tmp_path)
    _register(tmp_path, "F-0001", photo=photo)
    _add(tmp_path, "F-0001", seed=5, photo=photo, box=(50, 6, 30, 32))
    _register(tmp_path, "F-0002", photo=photo)
    reg.delete_photo("F-0001", 1, tmp_path)
    assert reg.abs_path(photo).exists()
    reg.delete_face("F-0001", tmp_path); reg.delete_face("F-0002", tmp_path)
    assert not reg.abs_path(photo).exists()
```

Also update the existing tests that read top-level keys: `test_register_and_load_roundtrip_keeps_lao_name` (read `source_name`/`crop`/`aligned` via `reg.cover(f)`, vector via `reg.face_vectors(f)[0]`) and `test_delete_face_keeps_photo_while_another_face_uses_it` (`reg.cover(r1)["crop"]`).

- [ ] **Step 2: Run and see them fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_face_registry.py -q`
Expected: FAIL (`AttributeError: ... 'cover'`, `'add_photo'`, …)

- [ ] **Step 3: Implement in `core/face_registry.py`**

- Normalize in `load_faces` via a private `_normalize(rec) -> dict`; `_write` always writes normalized records.
- Crop file names: `crops/<safe_id>_<sha1(photo + box)[:8]>.jpg` and `..._aligned.jpg` (unique per person because duplicates are refused; old names such as `F-0001.jpg` stay as stored).
- Duplicate test: same `photo` string and `max(abs(a - b)) <= 2.0` over the 4 box numbers.
- `delete_photo` / `delete_face` unlink crop + aligned of the removed entries, and the photo file only if no photo entry of any person still uses it.
- `face_vectors`: stack embeddings, divide each row by its norm (skip zero rows).

- [ ] **Step 4: Run and see them pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_face_registry.py -q`
Expected: all PASS

---

### Task 2: Best-of-K matching in the search

**Files:**
- Modify: `core/faces.py` (add `best_match`), `core/video_search.py:182-224` (`search_video`), module docstring step 4
- Test: `tests/test_faces.py`, `tests/test_video_search.py`

**Interfaces:**
- Produces:
  - `fc.best_match(refs: np.ndarray, emb: np.ndarray) -> tuple[float, int]` — `refs` shape (K,128) or (128,); returns (highest cosine, 0-based index). Zero vectors give cosine 0.0.
  - `vs.search_video(info, targets: np.ndarray, detector, recognizer, settings, snapshot_dir, progress_cb=None)` — `targets` (K,128) or (128,). Every detection and match dict gets `"ref_no": int` (1-based).
  - `vs.ref_number(value) -> int | None` — `None` for `None`, `""`, NaN, ≤ 0; otherwise `int(value)` (accepts `2`, `2.0`, `"2"`).

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_faces.py
def test_best_match_picks_the_closest_reference():
    a, b = np.eye(128, dtype=np.float32)[0], np.eye(128, dtype=np.float32)[1]
    emb = b * 0.9 + a * 0.1
    cos, idx = faces.best_match(np.stack([a, b]), emb)
    assert idx == 1 and cos == pytest.approx(faces.cosine_similarity(b, emb))
    assert faces.best_match(a, emb)[1] == 0                      # one 1-D reference still works
    assert faces.best_match(np.zeros((2, 128)), emb) == (0.0, 0)

# tests/test_video_search.py
def test_search_video_scores_best_of_all_references(tiny_video, tmp_path, monkeypatch):
    # same monkeypatching as test_search_video_logs_box_for_every_detected_face, but
    # face_embedding returns `b`, targets = np.stack([a, b]) with a ⟂ b
    ...
    assert {d["ref_no"] for d in res.detections} == {2}
    assert res.matches and res.matches[0]["score_pct"] == pytest.approx(100.0) and res.matches[0]["ref_no"] == 2

@pytest.mark.parametrize("v,expected", [(None, None), ("", None), (float("nan"), None), (0, None),
                                        (2, 2), (2.0, 2), ("3", 3)])
def test_ref_number_handles_missing_values(v, expected):        # Review Focus 2
    assert vs.ref_number(v) == expected
```

Existing tests that pass a 1-D `target` to `search_video` stay unchanged (they prove the 1-D path).

- [ ] **Step 2: Run and see them fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_faces.py tests/test_video_search.py -q`
Expected: FAIL (`best_match` / `ref_number` not defined, `KeyError: 'ref_no'`)

- [ ] **Step 3: Implement** `best_match` in `core/faces.py` (normalize rows, `refs @ emb`, argmax), use it in `search_video` instead of `cosine_similarity`, add `ref_no`, and `ref_number` in `core/video_search.py`.

- [ ] **Step 4: Run and see them pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_faces.py tests/test_video_search.py -q`
Expected: all PASS

---

### Task 3: Search target with all photos + Reference Face page

**Files:**
- Modify: `ui/faces_ui.py` (target functions, `face_cards`, new `add_selected_photo`), `pages/reference.py` (actions, dialogs, tile), `ui/tiles.py:18-21` (`MENU_ICONS["add_photo"] = ":material/add_a_photo:"`), `ui/common.py:97-102` (badge `.fs-badge.count`, top-right, same look as `.dur`), `i18n/en.json`, `i18n/lo.json`
- Test: create `tests/test_faces_ui.py`

**Interfaces:**
- Consumes: Task 1 (`photos_of`, `cover`, `face_vectors`, `add_photo`, `delete_photo`), Task 2 (`fc.best_match`).
- Produces (session target dict, read by Task 4):
  `{"embeddings": (K,128) float32, "refs": list[RGB 112×112] (missing files skipped), "aligned": refs[0] or None, "face_id", "name", "source", "face_no"}`
  - `fu.target_vectors(target) -> np.ndarray` (K,128): `"embeddings"`, else old `"embedding"` reshaped to (1,128).
  - `fu.set_target_from_face(face)`, `fu.set_target_from_selection(sel)` (K = 1).
  - `fu.add_selected_photo(sel, face_id) -> dict` (photo entry; same crop size 320 / margin 0.25 as `register_selected`).

- [ ] **Step 1: Write the failing tests** (`tests/test_faces_ui.py`; build faces with `core.face_registry` in `tmp_path`, set `st.session_state` keys directly)

```python
def test_target_vectors_accepts_old_target():                   # Review Focus 1
    v = np.ones(128, np.float32)
    assert fu.target_vectors({"embedding": v}).shape == (1, 128)
    assert fu.target_vectors({"embeddings": np.stack([v, v])}).shape == (2, 128)

def test_target_from_face_uses_every_photo(tmp_path): ...       # 2 photos -> embeddings (2,128), len(refs) == 2

def test_target_from_face_skips_missing_aligned(tmp_path):      # Review Focus 5
    # delete photo #2's aligned file -> refs has 1 image, embeddings still (2,128), aligned is refs[0]
```

- [ ] **Step 2: Run and see them fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_faces_ui.py -q`
Expected: FAIL (`target_vectors` not defined)

- [ ] **Step 3: Implement the target functions and `add_selected_photo` in `ui/faces_ui.py`; `face_cards` uses `reg.cover(f)["crop"]` and shows `t("ref.n_photos", n=K)`.**

- [ ] **Step 4: Run and see them pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_faces_ui.py -q`
Expected: all PASS

- [ ] **Step 5: Reference Face page (`pages/reference.py`)**

- `ACTIONS = ["view", "details", "search", "add_photo", "delete"]`; `crop_jpeg` and the tile use `reg.cover(f)`; tile badges add `("count", t("ref.n_photos", n=K))`.
- Top button (and empty-state button) keep action `"add"` = register dialog, label `ref.add` → "Register new person".
- **View dialog:** row of all photos (thumb + `t("ref.photo_no", k=…)`); the chosen one (session key `refdlg_pi_<face_id>`, default 0) shown large with its box (today's code, per photo entry); "Remove this photo" button (disabled with `help=t("ref.err.last_photo")` when K = 1) → `reg.delete_photo`, flash `ref.photo_removed`, then `reopen("view", face_id)`. Bottom: today's `action_buttons` plus an "Add photo to this person" button → `reopen("add_photo", face_id)`.
- **Add-photo dialog** `add_photo_dialog(face_id)`: `fu.photo_face_picker(f"addp_{…}")` (own `_gen` counter), `fu.embed(sel)`, one line per existing photo `t("ref.sim_item", k=k, s=pct)` with `fc.to_percent(fc.cosine_similarity(...))`; best via `fc.best_match`. If best % < `ss.accept_pct`: `st.warning(t("ref.sim_warn", who=…, s=…, a=…))` + `st.checkbox(t("ref.sim_confirm"))` required to enable the "Add this photo" button. On `ValueError` → `st.error(t(f"ref.err.{err}"))`. On success: flash `ref.photo_added`, bump gen, `reopen("view", face_id)`.
- **Details dialog:** add row `(t("ref.f.photos"), str(K))`; source row uses `reg.cover(f)["source_name"]`.
- **Target refresh:** after add/remove/edit, if `ss.target["face_id"] == face_id` → `fu.set_target_from_face(reg.load_faces()[face_id])`.
- i18n keys (en + lo): `ref.add` (new value), `ref.add_photo`, `ref.add_photo_title {who}`, `ref.add_photo_note`, `ref.add_photo_btn`, `ref.photo_added {who} {n}`, `ref.sim_title`, `ref.sim_item {k} {s}`, `ref.sim_warn {who} {s} {a}`, `ref.sim_confirm`, `ref.err.photo_already_added`, `ref.err.last_photo`, `ref.err.face_not_found`, `ref.err.face_id_taken {fid}` (new value: points to ⋮ › "Add photo to this person"), `ref.n_photos {n}`, `ref.f.photos`, `ref.photo_no {k}`, `ref.remove_photo`, `ref.photo_removed {k} {who}`.

- [ ] **Step 6: Run the i18n and full tests**

Run: `.venv/Scripts/python.exe -m pytest -q`
Expected: all PASS

---

### Task 4: Person Search uses all photos; results show the matched photo

**Files:**
- Modify: `core/storage.py` (ref photo helpers), `core/report.py:74,86-123` (`sightings` carries `ref_no`), `pages/search.py` (step 1, search loop, columns, summary), `pages/results.py` (column, detail, export), `ui/evidence.py:85-86` (caption), `ui/tracking.py:41-47,61-70,143-146` (matched reference image), `i18n/en.json`, `i18n/lo.json`
- Test: `tests/test_storage.py`, `tests/test_report.py`

**Interfaces:**
- Consumes: Task 2 (`search_video(..., targets, ...)`, `ref_number`), Task 3 (`fu.target_vectors`, `target["refs"]`, `reg.cover`).
- Produces:
  - `storage.ref_photo_path(n: int, results_dir=RESULTS_DIR) -> Path` = `results_dir / f"ref_{n}.jpg"`.
  - `storage.save_ref_photos(images_bgr: list[np.ndarray], results_dir=RESULTS_DIR) -> None` — deletes old `ref_*.jpg`, writes `ref_1.jpg …`.
  - `report.sightings(...)` rows include `"ref_no"` (from the best row; `None` if the column is missing).

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_storage.py
def test_save_ref_photos_replaces_old_set(tmp_path):
    img = np.zeros((112, 112, 3), np.uint8)
    storage.save_ref_photos([img, img, img], tmp_path)
    storage.save_ref_photos([img], tmp_path)
    assert sorted(p.name for p in tmp_path.glob("ref_*.jpg")) == ["ref_1.jpg"]
    assert storage.ref_photo_path(1, tmp_path).is_file()

# tests/test_report.py
def test_sightings_carry_ref_no_of_best_row(): ...              # best row has ref_no 2 -> sighting ref_no == 2
def test_sightings_without_ref_no_column(): ...                 # Review Focus 2: old matches -> ref_no is None, no error
```

- [ ] **Step 2: Run and see them fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_storage.py tests/test_report.py -q`
Expected: FAIL

- [ ] **Step 3: Implement the storage helpers and `sightings` change.**

- [ ] **Step 4: Run and see them pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_storage.py tests/test_report.py -q`
Expected: all PASS

- [ ] **Step 5: Wire the pages**

- `pages/search.py`: `MATCH_COLS` and `DET_COLS` add `"ref_no"`; step 1 shows all `target["refs"]` (width 64) and `t("ps.n_refs", n=K)`; search passes `fu.target_vectors(target)`; before the loop `storage.save_ref_photos([cv2.cvtColor(r, cv2.COLOR_RGB2BGR) for r in target["refs"]])`; `summary["target"]["n_refs"] = K`.
- `pages/results.py`: table column `"ref"` = `f"#{n}"` or `"–"` via `vs.ref_number` (`t("col.ref_photo")`); selected result shows `storage.ref_photo_path(n)` (if file exists) with `t("res.matched_ref", n=n)`; export adds the same column. Use `r.get("ref_no")` — old frames lack the column.
- `ui/evidence.py`: caption adds `· t("ev.ref", n=n)` when `ref_number` is not None.
- `ui/tracking.py`: `person_info` uses `reg.cover(face)["crop"]`; popup and panel use `ref_photo_path(r["ref_no"])` when it exists, caption `t("track.reference_n", n=…)`, else today's person photo and `track.reference`.
- i18n keys (en + lo): `ps.n_refs {n}`, `col.ref_photo`, `res.matched_ref {n}`, `ev.ref {n}`, `track.reference_n {n}`.

- [ ] **Step 6: Run the full tests**

Run: `.venv/Scripts/python.exe -m pytest -q`
Expected: all PASS

---

### Task 5: Check it in the real app (scratchpad copy)

**Files:** none in the project (copy to the scratchpad, run there).

- [ ] **Step 1:** Copy the project (with `data/` and `models/`) to the scratchpad; start Streamlit there on a free port.
- [ ] **Step 2 — migration:** Reference Face shows F-0001 "VT1" with "1 photo"; details show "Reference photos: 1"; `faces.json` in the copy is rewritten with `photos` after an edit.
- [ ] **Step 3 — add photo:** ⋮ › "Add photo to this person" with a different photo of a face; similarity lines show; a photo of another person shows the warning and needs the tick box; adding the same face twice shows the "already added" error; tile shows "2 photos".
- [ ] **Step 4 — target refresh (Review Focus 3):** select F-0001 in Person Search, go back, add/remove a photo, return: step 1 shows the new number of photos.
- [ ] **Step 5 — search:** search the stored videos; Results table shows "Ref. photo #n"; the selected result, evidence cards and Dashboard map popup show the matched reference photo. Old results (before the search) display "–" without errors.
- [ ] **Step 6:** Switch to Lao and back — no missing-key text. Stop the server; the user's own `data/` is unchanged (`git status` clean apart from code).
