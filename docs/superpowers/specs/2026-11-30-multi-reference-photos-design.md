# Several reference photos per Face ID — design (short)

Date: 2026-11-30 · Size: small change (short design)

## Intent
One Face ID (F-0001 …) can hold **several reference photos** of the same person (other angles, light,
glasses, older/newer photo). Person Search uses **all** of them, so the person is still found when they
look different in different videos.

## Approaches (how the photos become one match %)
- **A. Best match — chosen by the user.** Compare each video face with every reference photo and keep the
  highest cosine similarity; remember which photo gave it. Best when looks vary; each extra photo slightly
  raises the chance of a false match.
- B. Average embedding — one mean vector. Fast, smooths noise, but two very different looks can average
  into a vector that matches neither. Rejected.
- C. Both (best match + average shown for comparison). Rejected: more UI for the report than needed now.

## Design
**Data (core/face_registry.py)** — each face record gets `photos: [{photo, crop, aligned, box, embedding,
source_name, added_at}, …]`; `face_id, name, lat, lng, created_at, origin` stay on the person.
- Old one-photo records (today: F-0001) are read as a one-item `photos` list and written back in the new
  form on the next save — nothing is lost, no manual step.
- New functions: `add_photo`, `delete_photo` (the last photo cannot be removed — delete the person instead),
  `face_vectors(face) -> (K,128)`, `cover(face)` (= first photo, used for tiles/thumbnails).
- Same face from the same photo twice → refused (`photo_already_added`).

**Search (core/video_search.py)** — `search_video` takes a (K,128) matrix (a single vector still works).
Per detected face: `sims = refs · emb`, `score = max(sims)`, `ref_no = argmax + 1`. `ref_no` is stored in
matches and detections. At search time the reference crops are copied to `data/results/ref_<n>.jpg`, so
the results still show the right photo if the person's photos change later.

**Reference Face page**
- Tile: cover photo + badge with the number of photos.
- ⋮ menu: "Add new reference photo" (which today creates a NEW ID) becomes **"Add photo to this person"**.
  The top button becomes **"Register new person"**.
- Add-photo dialog: same photo/face picker as today, then the similarity of the new face to each existing
  photo of that person. If the best one is below Accepted % (default 36 %), a warning
  ("looks different from this person's other photos — is it the same person?") and a confirm tick box.
- View dialog: all photos of the person as a strip; click one to see it large with its box; remove button
  per photo.
- Details: shows "Reference photos: N". Register dialog with an ID that already exists: the error tells
  the user to use "Add photo to this person" (my call).

**Person Search** — step 1 shows the chosen person with all reference thumbnails and
"uses N reference photos". Upload-a-photo (not registered) stays one photo.

**Results / Dashboard** — results table: new column "Ref. photo #"; selected result shows the matched
reference photo next to the frame; evidence cards say which photo matched; the tracking-map popup shows
the matched reference photo. Older saved results without `ref_no` show "–".

**Text** — all new strings in en.json and lo.json (same keys); the user reviews the Lao.

**Tests** — registry: add/delete photo, old-record migration, last photo protected, duplicate refused,
`face_vectors` shape. Search: best-of-K picks the max and the right `ref_no`; 1-D target still works.

## Non-goals
- No average/centroid matching (approach B).
- No automatic adding of faces found in videos as new references (possible later step).
- Thresholds (36 / 28 %) unchanged. No new accuracy numbers — the user measures them (TESTING.md).
- Slides not changed in this step.

## Left to the builder
Exact layout of the photo strip and badges, file names of crops (`<id>_<n>.jpg`), wording of messages.
