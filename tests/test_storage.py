"""Tests for core/storage.py (safe uploads, CSV/JSON results, delete-all)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from core import storage


@pytest.mark.parametrize("raw,expected", [
    ("my video.mp4", "my_video.mp4"),
    ("../../evil.avi", "evil.avi"),
    ("C:\\x\\clip.MP4", "clip.mp4"),
])
def test_safe_filename_basic(raw, expected):
    assert storage.safe_filename(raw) == expected


def test_safe_filename_non_ascii_gets_unique_ascii_name():
    a = storage.safe_filename("ວິດີໂອ.mp4")
    b = storage.safe_filename("ຮູບ.mp4")
    assert a.endswith(".mp4") and b.endswith(".mp4") and a != b
    assert a.isascii()


def test_save_upload_rejects_wrong_type(tmp_path: Path):
    with pytest.raises(ValueError):
        storage.save_upload(b"abc", "virus.exe", tmp_path, allowed=(".mp4",), max_mb=1)


def test_save_upload_rejects_too_big(tmp_path: Path):
    with pytest.raises(ValueError):
        storage.save_upload(b"x" * (2 * 1024 * 1024), "big.mp4", tmp_path, allowed=(".mp4",), max_mb=1)


def test_save_upload_writes_file(tmp_path: Path):
    p = storage.save_upload(b"data", "clip one.mp4", tmp_path, allowed=(".mp4",), max_mb=1)
    assert p.name == "clip_one.mp4" and p.read_bytes() == b"data"


@pytest.mark.parametrize("name", ["a.jpg", "a.JPEG", "a.jfif", "a.png", "a.webp", "a.BMP"])
def test_save_upload_accepts_every_image_type(tmp_path: Path, name):
    p = storage.save_upload(b"img", name, tmp_path, allowed=storage.IMAGE_EXTS, max_mb=1)
    assert p.suffix == Path(name).suffix.lower()


def test_image_types_match_image_exts():
    """The st.file_uploader list and the server-side check must allow the same types."""
    assert ["." + e for e in storage.IMAGE_TYPES] == list(storage.IMAGE_EXTS)


@pytest.mark.parametrize("ext", [".webp", ".bmp", ".jpg"])
def test_opencv_decodes_every_image_type(ext):
    import cv2
    import numpy as np

    img = np.full((20, 30, 3), 128, np.uint8)
    ok, buf = cv2.imencode(ext, img)
    assert ok and cv2.imdecode(buf, cv2.IMREAD_COLOR).shape == (20, 30, 3)


def test_results_roundtrip_and_utf8_sig_csv(tmp_path: Path):
    matches = pd.DataFrame({"video": ["a.mp4"], "score_pct": [40.0], "review": [""]})
    dets = pd.DataFrame({"video": ["a.mp4"], "score_pct": [40.0]})
    storage.save_results(matches, dets, {"videos": 1}, results_dir=tmp_path)
    m2, d2, s2 = storage.load_results(results_dir=tmp_path)
    assert list(m2["video"]) == ["a.mp4"] and s2["videos"] == 1 and len(d2) == 1
    assert (tmp_path / "matches.csv").read_bytes().startswith(b"\xef\xbb\xbf")
    assert (tmp_path / "matches.json").exists()


def test_load_results_when_missing_returns_empty(tmp_path: Path):
    m, d, s = storage.load_results(results_dir=tmp_path)
    assert m.empty and d.empty and s == {}


def test_to_csv_bytes_has_bom_and_lao_text():
    data = storage.to_csv_bytes(pd.DataFrame({"ສະຖານະ": ["ຍອມຮັບ"]}))
    assert data.startswith(b"\xef\xbb\xbf")
    assert "ຍອມຮັບ" in data.decode("utf-8-sig")


def test_clear_data_dir_removes_files_but_keeps_folders(tmp_path: Path):
    (tmp_path / "uploads" / "videos").mkdir(parents=True)
    (tmp_path / "uploads" / "videos" / "a.mp4").write_bytes(b"1")
    (tmp_path / "snapshots" / "a").mkdir(parents=True)
    (tmp_path / "snapshots" / "a" / "f.jpg").write_bytes(b"1")
    storage.clear_data(tmp_path)
    assert not any(p.is_file() for p in tmp_path.rglob("*"))
    assert (tmp_path / "uploads" / "videos").is_dir()


META_OK = {"title": "ກ້ອງ 1 – Gate", "date": "2026-11-28", "unit_id": "U-01", "lat": 17.9757, "lng": 102.6331}


def test_video_meta_roundtrip_keeps_lao_text(tmp_path: Path):
    storage.save_video_meta("a.mp4", META_OK, folder=tmp_path)
    meta = storage.load_video_meta(tmp_path)
    assert meta["a.mp4"]["title"] == "ກ້ອງ 1 – Gate" and meta["a.mp4"]["lat"] == 17.9757


def test_load_video_meta_when_missing_is_empty(tmp_path: Path):
    assert storage.load_video_meta(tmp_path) == {}


def test_remove_video_also_removes_its_metadata(tmp_path: Path):
    (tmp_path / "a.mp4").write_bytes(b"1")
    storage.save_video_meta("a.mp4", META_OK, folder=tmp_path)
    storage.save_video_meta("b.mp4", {**META_OK, "unit_id": "U-02"}, folder=tmp_path)
    storage.remove_video("a.mp4", folder=tmp_path)
    assert not (tmp_path / "a.mp4").exists()
    assert set(storage.load_video_meta(tmp_path)) == {"b.mp4"}


@pytest.mark.parametrize("meta,missing", [
    (META_OK, []),
    ({"title": "  ", "date": None, "unit_id": "", "lat": None, "lng": None}, ["title", "date", "unit_id", "location"]),
    ({**META_OK, "lat": 95.0}, ["location"]),
    ({**META_OK, "lng": -200.0}, ["location"]),
])
def test_validate_video_meta_lists_missing_fields(meta, missing):
    assert storage.validate_video_meta(meta) == missing


def test_known_unit_ids_are_unique_and_sorted(tmp_path: Path):
    for name, unit in [("a.mp4", "U-02"), ("b.mp4", "U-01"), ("c.mp4", "U-02")]:
        storage.save_video_meta(name, {**META_OK, "unit_id": unit}, folder=tmp_path)
    assert storage.known_unit_ids(tmp_path) == ["U-01", "U-02"]


def test_video_library_lists_files_with_details_newest_first(tmp_path: Path):
    for name in ("old.mp4", "new.mp4", "nodetails.avi"):
        (tmp_path / name).write_bytes(b"x" * 10)
    (tmp_path / "notes.txt").write_text("not a video")
    storage.save_video_meta("old.mp4", {**META_OK, "uploaded_at": "2026-11-01T10:00:00"}, folder=tmp_path)
    storage.save_video_meta("new.mp4", {**META_OK, "uploaded_at": "2026-11-20T10:00:00"}, folder=tmp_path)
    storage.save_video_meta("gone.mp4", META_OK, folder=tmp_path)          # file was deleted by hand
    import os
    from datetime import datetime
    t10 = datetime(2026, 11, 10, 10, 0).timestamp()          # no upload time -> the file time is used
    os.utime(tmp_path / "nodetails.avi", (t10, t10))
    lib = storage.video_library(tmp_path)
    assert [v["name"] for v in lib] == ["new.mp4", "nodetails.avi", "old.mp4"]
    assert {v["name"] for v in lib} == {"old.mp4", "new.mp4", "nodetails.avi"}
    nd = next(v for v in lib if v["name"] == "nodetails.avi")
    assert nd["has_details"] is False and nd["size_bytes"] == 10 and nd["meta"] == {}
    assert next(v for v in lib if v["name"] == "new.mp4")["has_details"] is True


def test_save_ref_photos_replaces_old_set(tmp_path: Path):
    import numpy as np
    img = np.zeros((112, 112, 3), np.uint8)
    storage.save_ref_photos([img, img, img], tmp_path)
    storage.save_ref_photos([img], tmp_path)
    assert sorted(p.name for p in tmp_path.glob("ref_*.jpg")) == ["ref_1.jpg"]
    assert storage.ref_photo_path(1, tmp_path).is_file()


def test_save_ref_photos_keeps_numbering_when_one_is_missing(tmp_path: Path):
    import numpy as np
    img = np.zeros((112, 112, 3), np.uint8)
    storage.save_ref_photos([img, None, img], tmp_path)
    assert sorted(p.name for p in tmp_path.glob("ref_*.jpg")) == ["ref_1.jpg", "ref_3.jpg"]
