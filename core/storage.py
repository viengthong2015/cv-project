"""Local file storage: safe uploads, CSV/JSON results, snapshots, delete-all.

Everything stays in the data/ folder on this computer. Nothing is uploaded anywhere.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
UPLOAD_IMAGE_DIR = DATA_DIR / "uploads" / "images"
UPLOAD_VIDEO_DIR = DATA_DIR / "uploads" / "videos"
SNAPSHOT_DIR = DATA_DIR / "snapshots"
RESULTS_DIR = DATA_DIR / "results"

# Image files OpenCV can decode (.jfif is a JPEG with another name). IMAGE_TYPES is the same list for
# st.file_uploader(type=...), so the upload widget and the server-side check always agree.
IMAGE_EXTS = (".jpg", ".jpeg", ".jfif", ".png", ".webp", ".bmp")
IMAGE_TYPES = [e.lstrip(".") for e in IMAGE_EXTS]
VIDEO_EXTS = (".mp4", ".avi")
MAX_IMAGE_MB = 20
MAX_VIDEO_MB = 200

_SUBDIRS = ("uploads/images", "uploads/videos", "snapshots", "results", "faces/photos", "faces/crops")


class UploadError(ValueError):
    """Upload rejected. `code` is 'bad_type' or 'too_big' (translated by the UI)."""

    def __init__(self, code: str, detail: str = ""):
        super().__init__(f"{code}: {detail}")
        self.code = code


def ensure_dirs(data_dir: Path = DATA_DIR) -> None:
    """Create the data/ sub-folders if they do not exist."""
    for sub in _SUBDIRS:
        (Path(data_dir) / sub).mkdir(parents=True, exist_ok=True)


def safe_filename(name: str) -> str:
    """Make an uploaded file name safe: no folders, only [A-Za-z0-9._-], lower-case extension.

    Non-ASCII names (for example Lao) get a short hash so different files keep different names.
    """
    base = re.split(r"[\\/]", str(name))[-1]
    stem, dot, ext = base.rpartition(".")
    if not dot:
        stem, ext = base, ""
    ext = re.sub(r"[^A-Za-z0-9]", "", ext).lower()
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
    if not stem.isascii() or not clean:
        digest = hashlib.sha1(stem.encode("utf-8")).hexdigest()[:6]
        clean = f"{clean}_{digest}" if clean else f"file_{digest}"
    return f"{clean}.{ext}" if ext else clean


def save_upload(data: bytes, name: str, folder: Path, allowed: tuple[str, ...], max_mb: int) -> Path:
    """Check type and size, then write the bytes to folder/safe_name. Returns the path."""
    fname = safe_filename(name)
    if not fname.lower().endswith(tuple(a.lower() for a in allowed)):
        raise UploadError("bad_type", fname)
    if len(data) > max_mb * 1024 * 1024:
        raise UploadError("too_big", fname)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / fname
    path.write_bytes(data)
    return path


def list_videos(folder: Path = UPLOAD_VIDEO_DIR) -> list[Path]:
    """All uploaded videos, sorted by name."""
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in VIDEO_EXTS)


def snapshot_dir_for(video_name: str) -> Path:
    """Folder that holds the snapshots of one video."""
    return SNAPSHOT_DIR / Path(video_name).stem


def to_rel(path: Path) -> str:
    """Store paths relative to the project folder (POSIX style) so data/ can be moved."""
    path = Path(path).resolve()
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def from_rel(rel: str) -> Path:
    """Inverse of to_rel()."""
    p = Path(rel)
    return p if p.is_absolute() else ROOT / p


def remove_video(video_name: str, folder: Path = UPLOAD_VIDEO_DIR) -> None:
    """Delete one uploaded video, its details (metadata) and its snapshots."""
    (Path(folder) / video_name).unlink(missing_ok=True)
    delete_video_meta(video_name, folder)
    shutil.rmtree(snapshot_dir_for(video_name), ignore_errors=True)


# ---------------------------------------------------------------- video details (metadata)
VIDEO_META_FILE = "videos.json"   # {safe file name: {title, date, unit_id, lat, lng, original_name}}
META_FIELDS = ("title", "date", "unit_id", "location")


def load_video_meta(folder: Path = UPLOAD_VIDEO_DIR) -> dict[str, dict]:
    """Details entered for every uploaded video ({} if none)."""
    p = Path(folder) / VIDEO_META_FILE
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def _write_meta(data: dict, folder: Path) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / VIDEO_META_FILE).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def save_video_meta(video_name: str, meta: dict, folder: Path = UPLOAD_VIDEO_DIR) -> None:
    """Store (or replace) the details of one video."""
    data = load_video_meta(folder)
    data[video_name] = dict(meta)
    _write_meta(data, folder)


def delete_video_meta(video_name: str, folder: Path = UPLOAD_VIDEO_DIR) -> None:
    """Forget the details of one video."""
    data = load_video_meta(folder)
    if data.pop(video_name, None) is not None:
        _write_meta(data, folder)


def validate_video_meta(meta: dict) -> list[str]:
    """Names of the required fields that are missing or invalid: title, date, unit_id, location."""
    missing = []
    if not str(meta.get("title") or "").strip():
        missing.append("title")
    if not meta.get("date"):
        missing.append("date")
    if not str(meta.get("unit_id") or "").strip():
        missing.append("unit_id")
    lat, lng = meta.get("lat"), meta.get("lng")
    if lat is None or lng is None or not (-90 <= float(lat) <= 90) or not (-180 <= float(lng) <= 180):
        missing.append("location")
    return missing


def video_library(folder: Path = UPLOAD_VIDEO_DIR) -> list[dict]:
    """Every stored video (newest upload first) with its details from videos.json.

    Each item: name, size_bytes, mtime, meta (dict, {} if none), has_details (all required fields valid).
    Entries in videos.json whose file no longer exists are ignored.
    """
    meta = load_video_meta(folder)
    items = []
    for p in list_videos(folder):
        m = meta.get(p.name, {})
        st_ = p.stat()
        items.append({"name": p.name, "size_bytes": st_.st_size, "mtime": st_.st_mtime, "meta": m,
                      "has_details": bool(m) and not validate_video_meta(m)})
    # newest first: upload time if known, otherwise the file time
    items.sort(key=lambda v: v["meta"].get("uploaded_at") or _iso(v["mtime"]), reverse=True)
    return items


def _iso(ts: float) -> str:
    from datetime import datetime
    return datetime.fromtimestamp(ts).isoformat(timespec="seconds")


def known_unit_ids(folder: Path = UPLOAD_VIDEO_DIR) -> list[str]:
    """All Unit IDs used so far (for the 'select or type' box)."""
    return sorted({str(m.get("unit_id")).strip() for m in load_video_meta(folder).values()
                   if str(m.get("unit_id") or "").strip()})


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    """CSV in UTF-8 with BOM (utf-8-sig) so Excel shows Lao text correctly."""
    return df.to_csv(index=False).encode("utf-8-sig")


def save_results(matches: pd.DataFrame, detections: pd.DataFrame, summary: dict,
                 results_dir: Path = RESULTS_DIR) -> None:
    """Write matches (CSV + JSON), all detection scores (CSV) and the run summary (JSON)."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "matches.csv").write_bytes(to_csv_bytes(matches))
    matches.to_json(results_dir / "matches.json", orient="records", force_ascii=False, indent=1)
    (results_dir / "detections.csv").write_bytes(to_csv_bytes(detections))
    (results_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                                              encoding="utf-8")


def ref_photo_path(n: int, results_dir: Path = RESULTS_DIR) -> Path:
    """Copy of reference photo number n (1, 2, ...) used by the last search."""
    return Path(results_dir) / f"ref_{int(n)}.jpg"


def save_ref_photos(images_bgr: list, results_dir: Path = RESULTS_DIR) -> None:
    """Keep the reference photos of a search with its results (ref_1.jpg, ref_2.jpg, ...), so the results
    still show the right photo after the person's photos are changed. Old ref_*.jpg files are removed.
    A None image (photo file missing) is skipped, the numbers of the others stay the same."""
    import cv2  # only needed here; keeps the rest of storage free of OpenCV

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    for old in results_dir.glob("ref_*.jpg"):
        old.unlink(missing_ok=True)
    for n, img in enumerate(images_bgr, start=1):
        if img is not None:
            cv2.imwrite(str(ref_photo_path(n, results_dir)), img, [cv2.IMWRITE_JPEG_QUALITY, 92])


def load_results(results_dir: Path = RESULTS_DIR) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Read what save_results() wrote. Missing files -> empty tables and {}."""
    results_dir = Path(results_dir)

    def _read(name: str) -> pd.DataFrame:
        p = results_dir / name
        if not p.is_file() or p.stat().st_size == 0:
            return pd.DataFrame()
        try:
            df = pd.read_csv(p, encoding="utf-8-sig")
        except pd.errors.EmptyDataError:
            return pd.DataFrame()
        if "review" in df.columns:
            df["review"] = df["review"].fillna("").astype(str)
        return df

    summary: dict = {}
    sp = results_dir / "summary.json"
    if sp.is_file():
        try:
            summary = json.loads(sp.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            summary = {}
    return _read("matches.csv"), _read("detections.csv"), summary


def clear_data(data_dir: Path = DATA_DIR) -> None:
    """Delete every upload, snapshot and result file, then recreate the empty folders."""
    data_dir = Path(data_dir)
    if data_dir.is_dir():
        for child in data_dir.iterdir():
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            else:
                child.unlink(missing_ok=True)
    ensure_dirs(data_dir)
