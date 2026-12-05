"""Registered reference faces, stored permanently in data/faces/.

One person (Face ID) can have several reference photos - other angles, light, glasses, an older or newer
photo. Person Search compares every face in the videos with all of them and keeps the best match.

data/faces/faces.json   {face_id: {face_id, name, first_name, last_name, birth_date, gender, province,
                                    district, village, nationality, nationality_code, lat, lng, created_at, origin,
                                    photos: [{photo, crop, aligned, box, embedding, source_name, added_at}, ...]}}
data/faces/photos/      the uploaded photos (each photo stored once, named by its content hash)
data/faces/crops/       face crop (thumbnail) and aligned 112x112 face of every reference photo

The 128-number SFace embedding is stored with each photo so a search can start immediately.
Records from the older one-photo format are read as a person with one photo (and saved in the new format).
Everything is deleted with the face (or with Results › Delete all data).
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from core import storage

FACES_DIR = storage.DATA_DIR / "faces"
FACES_FILE = "faces.json"
ID_PATTERN = re.compile(r"^F-(\d+)$")
PHOTO_KEYS = ("photo", "crop", "aligned", "box", "embedding", "source_name")
# personal details of a registered person (all optional text; birth_date is ISO "YYYY-MM-DD", gender "male"/"female",
# nationality = option name and nationality_code = option code of the DHIS2 "Countries" option set, e.g. "Laos" / "LA")
# province/district/village = Lao name and *_id = organisation unit ID of the DHIS2 address lists.
PERSON_FIELDS = ("first_name", "last_name", "birth_date", "gender", "province", "province_id", "district",
                 "district_id", "village", "village_id", "nationality", "nationality_code")
SAME_BOX_PX = 2.0        # the same face in the same photo: every box number within 2 pixels


def abs_path(rel: str) -> Path:
    """Stored paths are relative to the project (or absolute in tests)."""
    return storage.from_rel(rel)


def _normalize(rec: dict) -> dict:
    """Old one-photo record -> person with photos[0] (the photo fields move into the list)."""
    if isinstance(rec.get("photos"), list):
        return rec
    rec = dict(rec)
    first = {k: rec.pop(k, None) for k in PHOTO_KEYS}
    first["added_at"] = rec.get("created_at", "")
    rec["photos"] = [first] if first.get("embedding") is not None else []
    return rec


def load_faces(folder: Path = FACES_DIR) -> dict[str, dict]:
    p = Path(folder) / FACES_FILE
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    if not isinstance(data, dict):
        return {}
    return {fid: _normalize(rec) for fid, rec in data.items() if isinstance(rec, dict)}


def _write(data: dict, folder: Path) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / FACES_FILE).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def faces_list(folder: Path = FACES_DIR) -> list[dict]:
    """All registered faces, newest first."""
    return sorted(load_faces(folder).values(), key=lambda f: f.get("created_at", ""), reverse=True)


def next_face_id(folder: Path = FACES_DIR) -> str:
    """Next free automatic Face ID: F-0001, F-0002, ..."""
    nums = [int(m.group(1)) for fid in load_faces(folder) if (m := ID_PATTERN.match(fid))]
    return f"F-{(max(nums) + 1 if nums else 1):04d}"


def display_name(face: dict) -> str:
    """'Name (F-0003)' or just 'F-0003' when no name was given."""
    name = str(face.get("name") or "").strip()
    return f"{name} ({face['face_id']})" if name else face["face_id"]


def full_name(first: str, last: str) -> str:
    """'First Last' (either part may be empty)."""
    return " ".join(p for p in (str(first or "").strip(), str(last or "").strip()) if p)


def person_details(face: dict) -> dict[str, str]:
    """The personal details of a face, every field present ('' when not set).

    An older record that only has 'name' shows that name as the first name.
    """
    d = {k: str(face.get(k) or "").strip() for k in PERSON_FIELDS}
    if not d["first_name"] and not d["last_name"]:
        d["first_name"] = str(face.get("name") or "").strip()
    return d


def photos_of(face: dict) -> list[dict]:
    """The reference photos of a person (works for old one-photo records too)."""
    return _normalize(face)["photos"]


def cover(face: dict) -> dict:
    """The first reference photo: used for tiles and thumbnails ({} if the person has none)."""
    photos = photos_of(face)
    return photos[0] if photos else {}


def face_vectors(face: dict) -> np.ndarray:
    """All stored embeddings of a person as a (K, 128) float32 matrix with L2-normalized rows."""
    rows = [np.asarray(p["embedding"], np.float32).ravel() for p in photos_of(face) if p.get("embedding") is not None]
    if not rows:
        return np.zeros((0, 128), np.float32)
    m = np.stack(rows)
    n = np.linalg.norm(m, axis=1, keepdims=True)
    return np.divide(m, n, out=m.copy(), where=n > 0)


def save_photo(data: bytes, name: str, folder: Path = FACES_DIR) -> str:
    """Store an uploaded photo once (file name = content hash). Returns its stored path."""
    ext = Path(storage.safe_filename(name)).suffix.lower() or ".jpg"
    photos = Path(folder) / "photos"
    photos.mkdir(parents=True, exist_ok=True)
    path = photos / f"{hashlib.sha1(data).hexdigest()[:16]}{ext}"
    if not path.exists():
        path.write_bytes(data)
    return storage.to_rel(path)


def _photo_entry(face_id: str, embedding: np.ndarray, crop_bgr: np.ndarray, aligned_bgr: np.ndarray,
                 photo: str, box: list[float], source_name: str, folder: Path) -> dict:
    """Write the crop + aligned face of one reference photo and return its record."""
    box = [float(v) for v in box[:4]]
    crops = Path(folder) / "crops"
    crops.mkdir(parents=True, exist_ok=True)
    tag = hashlib.sha1(f"{photo}|{box}".encode("utf-8")).hexdigest()[:8]
    stem = f"{storage.safe_filename(face_id)}_{tag}"
    crop_path, aligned_path = crops / f"{stem}.jpg", crops / f"{stem}_aligned.jpg"
    cv2.imwrite(str(crop_path), crop_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(str(aligned_path), aligned_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return {
        "photo": photo, "crop": storage.to_rel(crop_path), "aligned": storage.to_rel(aligned_path), "box": box,
        "embedding": [round(float(v), 7) for v in np.asarray(embedding, np.float32).ravel()],
        "source_name": source_name, "added_at": datetime.now().isoformat(timespec="seconds"),
    }


def register_face(face_id: str, embedding: np.ndarray, crop_bgr: np.ndarray, aligned_bgr: np.ndarray,
                  photo: str, box: list[float], name: str = "", lat: float | None = None,
                  lng: float | None = None, source_name: str = "", origin: str = "register",
                  details: dict | None = None, folder: Path = FACES_DIR) -> dict:
    """Save a new person with one reference photo. Raises ValueError('face_id_empty' / 'face_id_taken').

    `details` holds the optional PERSON_FIELDS; when it has a first/last name, `name` becomes 'First Last'.
    """
    face_id = str(face_id).strip()
    if not face_id:
        raise ValueError("face_id_empty")
    data = load_faces(folder)
    if face_id in data:
        raise ValueError("face_id_taken")
    entry = _photo_entry(face_id, embedding, crop_bgr, aligned_bgr, photo, box, source_name, folder)
    info = {k: str((details or {}).get(k) or "").strip() for k in PERSON_FIELDS}
    rec = {
        "face_id": face_id, "name": full_name(info["first_name"], info["last_name"]) or str(name or "").strip(),
        **info,
        "lat": None if lat is None else float(lat), "lng": None if lng is None else float(lng),
        "created_at": entry["added_at"], "origin": origin, "photos": [entry],
    }
    data[face_id] = rec
    _write(data, folder)
    return rec


def add_photo(face_id: str, embedding: np.ndarray, crop_bgr: np.ndarray, aligned_bgr: np.ndarray,
              photo: str, box: list[float], source_name: str = "", folder: Path = FACES_DIR) -> dict:
    """Add one more reference photo to a person. Returns the new photo record.

    Raises ValueError('face_not_found') or ValueError('photo_already_added') (the same face of the same photo).
    """
    data = load_faces(folder)
    if face_id not in data:
        raise ValueError("face_not_found")
    new_box = np.asarray([float(v) for v in box[:4]])
    for p in data[face_id]["photos"]:
        if p.get("photo") == photo and np.max(np.abs(np.asarray(p.get("box", [0] * 4), float) - new_box)) <= SAME_BOX_PX:
            raise ValueError("photo_already_added")
    entry = _photo_entry(face_id, embedding, crop_bgr, aligned_bgr, photo, box, source_name, folder)
    data[face_id]["photos"].append(entry)
    _write(data, folder)
    return entry


def update_face(face_id: str, folder: Path = FACES_DIR, **fields) -> None:
    """Change stored fields of a face (e.g. name, lat, lng)."""
    data = load_faces(folder)
    if face_id in data:
        data[face_id].update(fields)
        _write(data, folder)


def _remove_files(entries: list[dict], data: dict) -> None:
    """Delete the crops of removed photo entries, and each photo file no remaining entry still uses."""
    in_use = {p.get("photo") for f in data.values() for p in f.get("photos", [])}
    for e in entries:
        for key in ("crop", "aligned"):
            if e.get(key):
                abs_path(e[key]).unlink(missing_ok=True)
        if e.get("photo") and e["photo"] not in in_use:
            abs_path(e["photo"]).unlink(missing_ok=True)


def delete_photo(face_id: str, index: int, folder: Path = FACES_DIR) -> None:
    """Remove reference photo number `index` (0-based) of a person.

    Raises ValueError('last_photo') - a person keeps at least one photo (delete the person instead).
    """
    data = load_faces(folder)
    photos = data.get(face_id, {}).get("photos", [])
    if not 0 <= index < len(photos):
        return
    if len(photos) == 1:
        raise ValueError("last_photo")
    removed = photos.pop(index)
    _write(data, folder)
    _remove_files([removed], data)


def delete_face(face_id: str, folder: Path = FACES_DIR) -> None:
    """Delete a face with all its photos' crops, and each photo file no other face uses."""
    data = load_faces(folder)
    rec = data.pop(face_id, None)
    if rec is None:
        return
    _write(data, folder)
    _remove_files(rec.get("photos", []), data)


def identify(embedding: np.ndarray, faces: list[dict] | None = None, folder: Path = FACES_DIR) -> list[dict]:
    """Compare one face with every registered person (1:N identification), most similar first.

    Each person's score is the best cosine similarity over all their reference photos.
    Returns [{face, similarity, ref_no (1-based photo that matched)}, ...] for people that have photos.
    """
    e = np.asarray(embedding, np.float32).ravel()
    n = float(np.linalg.norm(e))
    if n == 0:
        return []
    e = e / n
    out = []
    for f in faces_list(folder) if faces is None else faces:
        vecs = face_vectors(f)
        if len(vecs) == 0:
            continue
        sims = vecs @ e
        k = int(np.argmax(sims))
        out.append({"face": f, "similarity": float(sims[k]), "ref_no": k + 1})
    return sorted(out, key=lambda r: -r["similarity"])
