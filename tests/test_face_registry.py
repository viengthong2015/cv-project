"""Tests for core/face_registry.py (registered reference faces, stored permanently)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from core import face_registry as reg


def _emb(seed: int = 0) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=128).astype(np.float32)
    return v / np.linalg.norm(v)


def _register(tmp_path: Path, face_id: str, photo: str = "", **kw) -> dict:
    img = np.full((60, 50, 3), 120, np.uint8)
    return reg.register_face(face_id, _emb(len(face_id)), img, img[:40, :40], photo, [5, 6, 30, 32],
                             folder=tmp_path, **kw)


def _add(tmp_path: Path, face_id: str, seed: int, photo: str = "", box=(5, 6, 30, 32)) -> dict:
    img = np.full((60, 50, 3), 90, np.uint8)
    return reg.add_photo(face_id, _emb(seed), img, img[:40, :40], photo, list(box), source_name=f"s{seed}.jpg",
                         folder=tmp_path)


def test_next_face_id_counts_up(tmp_path: Path):
    assert reg.next_face_id(tmp_path) == "F-0001"
    _register(tmp_path, "F-0001")
    _register(tmp_path, "F-0007")
    _register(tmp_path, "BOSS")                       # custom IDs are allowed and ignored by the counter
    assert reg.next_face_id(tmp_path) == "F-0008"


def test_register_and_load_roundtrip_keeps_lao_name(tmp_path: Path):
    rec = _register(tmp_path, "F-0001", name="ສົມຊາຍ", lat=17.97, lng=102.63, source_name="group.jpg")
    faces = reg.load_faces(tmp_path)
    assert set(faces) == {"F-0001"}
    f = faces["F-0001"]
    p = reg.cover(f)
    assert (f["name"], f["lat"], f["lng"], p["source_name"]) == ("ສົມຊາຍ", 17.97, 102.63, "group.jpg")
    assert Path(reg.abs_path(p["crop"])).is_file() and Path(reg.abs_path(p["aligned"])).is_file()
    assert rec["created_at"]
    v = reg.face_vectors(f)[0]
    assert v.shape == (128,) and np.allclose(v, _emb(len("F-0001")), atol=1e-5)


def test_face_id_must_be_unique_and_not_empty(tmp_path: Path):
    _register(tmp_path, "F-0001")
    with pytest.raises(ValueError, match="face_id_taken"):
        _register(tmp_path, "F-0001")
    with pytest.raises(ValueError, match="face_id_empty"):
        _register(tmp_path, "  ")


def test_save_photo_stores_each_photo_once(tmp_path: Path):
    a = reg.save_photo(b"same bytes", "group.jpg", tmp_path)
    b = reg.save_photo(b"same bytes", "copy.jpg", tmp_path)
    c = reg.save_photo(b"other bytes", "other.png", tmp_path)
    assert a == b and a != c
    assert Path(reg.abs_path(a)).read_bytes() == b"same bytes" and c.endswith(".png")


def test_delete_face_keeps_photo_while_another_face_uses_it(tmp_path: Path):
    photo = reg.save_photo(b"group photo", "group.jpg", tmp_path)
    r1 = _register(tmp_path, "F-0001", photo=photo)
    _register(tmp_path, "F-0002", photo=photo)
    reg.delete_face("F-0001", tmp_path)
    assert set(reg.load_faces(tmp_path)) == {"F-0002"}
    assert not Path(reg.abs_path(reg.cover(r1)["crop"])).exists()
    assert Path(reg.abs_path(photo)).exists()            # still used by F-0002
    reg.delete_face("F-0002", tmp_path)
    assert not Path(reg.abs_path(photo)).exists()        # last user gone -> photo deleted


def test_update_face_changes_name_and_location(tmp_path: Path):
    _register(tmp_path, "F-0001")
    reg.update_face("F-0001", tmp_path, name="Ana", lat=1.5, lng=2.5)
    f = reg.load_faces(tmp_path)["F-0001"]
    assert (f["name"], f["lat"], f["lng"]) == ("Ana", 1.5, 2.5)


def test_faces_list_is_newest_first(tmp_path: Path):
    _register(tmp_path, "F-0001")
    _register(tmp_path, "F-0002")
    reg.update_face("F-0001", tmp_path, created_at="2020-01-01T00:00:00")
    assert [f["face_id"] for f in reg.faces_list(tmp_path)] == ["F-0002", "F-0001"]


def test_display_name():
    assert reg.display_name({"face_id": "F-0003", "name": "Ana"}) == "Ana (F-0003)"
    assert reg.display_name({"face_id": "F-0003", "name": ""}) == "F-0003"


# ---------------------------------------------------------------- several photos per person
def test_register_creates_one_photo(tmp_path: Path):
    rec = _register(tmp_path, "F-0001", source_name="a.jpg")
    assert len(rec["photos"]) == 1 and "embedding" not in rec
    assert reg.cover(rec)["source_name"] == "a.jpg"
    assert reg.face_vectors(rec).shape == (1, 128)


def test_add_photo_appends_and_vectors_follow_order(tmp_path: Path):
    _register(tmp_path, "F-0001")
    _add(tmp_path, "F-0001", seed=5, box=(50, 6, 30, 32))
    f = reg.load_faces(tmp_path)["F-0001"]
    v = reg.face_vectors(f)
    assert v.shape == (2, 128) and np.allclose(np.linalg.norm(v, axis=1), 1)
    assert np.allclose(v[1], _emb(5), atol=1e-5)
    assert all(Path(reg.abs_path(p["crop"])).is_file() for p in f["photos"])
    assert len({p["crop"] for p in f["photos"]}) == 2          # no file name clash
    assert f["photos"][1]["source_name"] == "s5.jpg" and f["photos"][1]["added_at"]


def test_add_photo_refuses_duplicate_and_unknown_face(tmp_path: Path):
    photo = reg.save_photo(b"x", "a.jpg", tmp_path)
    _register(tmp_path, "F-0001", photo=photo)
    with pytest.raises(ValueError, match="photo_already_added"):
        _add(tmp_path, "F-0001", seed=9, photo=photo, box=(6, 7, 30, 31))   # within 2 px
    _add(tmp_path, "F-0001", seed=9, photo=photo, box=(60, 7, 30, 31))      # other face, same file: ok
    with pytest.raises(ValueError, match="face_not_found"):
        _add(tmp_path, "F-0099", seed=1)


def test_old_single_photo_record_is_migrated(tmp_path: Path):
    old = {"F-0001": {"face_id": "F-0001", "name": "VT1", "lat": None, "lng": None, "photo": "p.png",
                      "crop": "c.jpg", "aligned": "a.jpg", "box": [1, 2, 3, 4],
                      "embedding": [float(x) for x in _emb(3)], "created_at": "2026-11-29T10:00:00",
                      "source_name": "me.png", "origin": "register"}}
    (tmp_path / reg.FACES_FILE).write_text(json.dumps(old), encoding="utf-8")
    f = reg.load_faces(tmp_path)["F-0001"]
    assert [p["crop"] for p in f["photos"]] == ["c.jpg"] and "crop" not in f
    assert f["photos"][0]["added_at"] == "2026-11-29T10:00:00" and f["name"] == "VT1"
    assert np.allclose(reg.face_vectors(f)[0], _emb(3), atol=1e-5)
    reg.update_face("F-0001", tmp_path, name="VT")
    raw = json.loads((tmp_path / reg.FACES_FILE).read_text(encoding="utf-8"))["F-0001"]
    assert "photos" in raw and "embedding" not in raw and raw["name"] == "VT"


def test_delete_photo_and_last_photo_is_protected(tmp_path: Path):
    _register(tmp_path, "F-0001")
    p2 = _add(tmp_path, "F-0001", seed=5, box=(50, 6, 30, 32))
    reg.delete_photo("F-0001", 1, tmp_path)
    assert len(reg.load_faces(tmp_path)["F-0001"]["photos"]) == 1
    assert not Path(reg.abs_path(p2["crop"])).exists()
    with pytest.raises(ValueError, match="last_photo"):
        reg.delete_photo("F-0001", 0, tmp_path)


def test_delete_photo_keeps_file_used_elsewhere(tmp_path: Path):
    photo = reg.save_photo(b"group", "g.jpg", tmp_path)
    _register(tmp_path, "F-0001", photo=photo)
    _add(tmp_path, "F-0001", seed=5, photo=photo, box=(50, 6, 30, 32))
    _register(tmp_path, "F-0002", photo=photo)
    reg.delete_photo("F-0001", 1, tmp_path)
    assert Path(reg.abs_path(photo)).exists()
    reg.delete_face("F-0001", tmp_path)
    reg.delete_face("F-0002", tmp_path)
    assert not Path(reg.abs_path(photo)).exists()


def test_register_face_stores_person_details(tmp_path: Path):
    details = {"first_name": " Somchai ", "last_name": "Vongsa", "birth_date": "1990-04-13", "gender": "male",
               "province": "ນະຄອນຫຼວງ ວຽງຈັນ", "province_id": "W6sNfkJcXGC", "district": "ຈັນທະບູລີ",
               "district_id": "J41dVMJoZF7", "village": "ສີສະເກດ", "village_id": "abc12345678",
               "nationality": "Laos", "nationality_code": "LA"}
    rec = _register(tmp_path, "F-0001", details=details)
    f = reg.load_faces(tmp_path)["F-0001"]
    assert rec["name"] == f["name"] == "Somchai Vongsa"
    assert reg.person_details(f) == {**details, "first_name": "Somchai"}


def test_person_details_of_old_record_uses_name_as_first_name(tmp_path: Path):
    _register(tmp_path, "F-0001", name="Ana")
    d = reg.person_details(reg.load_faces(tmp_path)["F-0001"])
    assert (d["first_name"], d["last_name"], d["gender"]) == ("Ana", "", "")


def test_identify_ranks_people_by_their_best_photo(tmp_path: Path):
    _register(tmp_path, "F-0001")                    # embedding _emb(6)
    _register(tmp_path, "F-0002x")                   # embedding _emb(7)
    _add(tmp_path, "F-0001", seed=42, photo="second.jpg")
    ranked = reg.identify(_emb(42), folder=tmp_path)
    assert [r["face"]["face_id"] for r in ranked] == ["F-0001", "F-0002x"]
    assert ranked[0]["ref_no"] == 2 and ranked[0]["similarity"] == pytest.approx(1.0, abs=1e-5)
    assert reg.identify(np.zeros(128), folder=tmp_path) == []
