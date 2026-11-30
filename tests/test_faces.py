"""Tests for core/faces.py (cosine similarity, thresholds, YuNet + SFace)."""
from __future__ import annotations

import io
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from core import faces
from tests.conftest import needs_models


def test_cosine_similarity_identical_vectors_is_one():
    v = np.random.default_rng(0).normal(size=128).astype(np.float32)
    assert faces.cosine_similarity(v, v) == pytest.approx(1.0, abs=1e-6)


def test_cosine_similarity_orthogonal_and_opposite():
    a = np.array([1.0, 0.0])
    assert faces.cosine_similarity(a, np.array([0.0, 2.0])) == pytest.approx(0.0)
    assert faces.cosine_similarity(a, np.array([-3.0, 0.0])) == pytest.approx(-1.0)


def test_cosine_similarity_zero_vector_is_zero_not_nan():
    assert faces.cosine_similarity(np.zeros(4), np.ones(4)) == 0.0


@pytest.mark.parametrize("sim,pct", [(-0.2, 0.0), (0.0, 0.0), (0.363, 36.3), (1.0, 100.0), (1.2, 100.0)])
def test_to_percent_is_clipped_similarity_times_100(sim, pct):
    assert faces.to_percent(sim) == pytest.approx(pct)


@pytest.mark.parametrize("pct,expected", [
    (36.0, "accepted"), (50.0, "accepted"), (35.9, "review"), (28.0, "review"), (27.9, "rejected"),
])
def test_match_status_boundaries(pct, expected):
    assert faces.match_status(pct, accept_pct=36, possible_pct=28) == expected


def test_enforce_order_clamps_possible_to_accepted():
    assert faces.enforce_order(30, 40) == (30, 30)
    assert faces.enforce_order(36, 28) == (36, 28)


def test_default_thresholds_match_sface_recommendation():
    assert faces.SFACE_COSINE_THRESHOLD == pytest.approx(0.363)
    assert faces.DEFAULT_ACCEPT_PCT == 36
    assert faces.DEFAULT_POSSIBLE_PCT == 28
    for acc, pos in faces.PRESETS.values():
        assert pos <= acc


def test_missing_models_reports_both_files(tmp_path: Path):
    missing = faces.missing_models(tmp_path)
    assert set(missing) == {faces.YUNET_FILE, faces.SFACE_FILE}


def _serve(payload: bytes):
    """Stand-in for urllib.request.urlopen that returns `payload` without using the network."""
    return lambda url, timeout=None: io.BytesIO(payload)


def test_download_models_saves_the_missing_files(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(urllib.request, "urlopen", _serve(b"x" * 200_000))
    assert faces.download_models(tmp_path) == []
    assert faces.missing_models(tmp_path) == []
    assert not list(tmp_path.glob("*.part"))


def test_download_models_keeps_existing_files(tmp_path: Path, monkeypatch):
    for name in (faces.YUNET_FILE, faces.SFACE_FILE):
        (tmp_path / name).write_bytes(b"local copy")
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: pytest.fail("must not download"))
    assert faces.download_models(tmp_path) == []


def test_download_models_rejects_lfs_pointer_and_network_errors(tmp_path: Path, monkeypatch):
    both = [faces.YUNET_FILE, faces.SFACE_FILE]
    monkeypatch.setattr(urllib.request, "urlopen", _serve(b"version https://git-lfs.github.com/spec/v1\n"))
    assert faces.download_models(tmp_path) == both

    def offline(url, timeout=None):
        raise urllib.error.URLError("no network")
    monkeypatch.setattr(urllib.request, "urlopen", offline)
    assert faces.download_models(tmp_path) == both
    assert not list(tmp_path.iterdir())          # no half-written files are left behind


def test_sort_faces_left_to_right():
    rows = np.zeros((3, 15), np.float32)
    rows[:, 0] = [200, 10, 90]
    assert list(faces.sort_left_to_right(rows)[:, 0]) == [10, 90, 200]


def test_draw_face_boxes_does_not_modify_input(color_img):
    rows = np.zeros((1, 15), np.float32)
    rows[0, :4] = [5, 5, 20, 20]
    before = color_img.copy()
    out = faces.draw_face_boxes(color_img, rows)
    assert np.array_equal(color_img, before)
    assert out.shape == color_img.shape and not np.array_equal(out, color_img)


def test_crop_face_stays_inside_image(color_img):
    row = np.zeros(15, np.float32)
    row[:4] = [70, 50, 30, 30]  # partly outside the 80x60 image
    crop = faces.crop_face(color_img, row, margin=0.2)
    assert crop.size > 0
    assert crop.shape[0] <= 60 and crop.shape[1] <= 80


@needs_models
def test_detect_faces_on_blank_image_finds_nothing():
    det = faces.create_detector()
    out = faces.detect_faces(det, np.zeros((240, 320, 3), np.uint8))
    assert out.shape == (0, 15)


@needs_models
def test_embedding_is_128_numbers_and_self_similarity_is_one(shapes_img):
    rec = faces.create_recognizer()
    row = np.array([100, 60, 120, 140, 130, 110, 190, 110, 160, 140, 135, 170, 185, 170, 0.99], np.float32)
    aligned = faces.align_face(rec, shapes_img, row)
    assert aligned.shape == (112, 112, 3)
    emb = faces.face_embedding(rec, aligned)
    assert emb.shape == (128,)
    assert np.linalg.norm(emb) == pytest.approx(1.0, abs=1e-4)
    assert faces.cosine_similarity(emb, faces.face_embedding(rec, aligned)) == pytest.approx(1.0, abs=1e-5)


def test_best_match_picks_the_closest_reference():
    a, b = np.eye(128, dtype=np.float32)[0], np.eye(128, dtype=np.float32)[1]
    emb = b * 0.9 + a * 0.1
    cos, idx = faces.best_match(np.stack([a, b]), emb)
    assert idx == 1 and cos == pytest.approx(faces.cosine_similarity(b, emb))
    assert faces.best_match(a, emb)[1] == 0                      # one 1-D reference still works
    assert faces.best_match(np.zeros((2, 128)), emb) == (0.0, 0)


def test_crop_square_is_square_and_keeps_the_face_near_a_border():
    img = np.zeros((200, 300, 3), np.uint8)
    row = np.zeros(15, np.float32)
    row[:4] = [2, 150, 30, 40]                     # face at the left and bottom border
    out, (x0, y0) = faces.crop_square(img, row, scale=3.0)
    assert out.shape[0] == out.shape[1] == 120     # 3 x the larger face side
    assert x0 <= 2 and y0 <= 150 and x0 + 120 >= 32 and y0 + 120 >= 190   # the whole face is inside
    big = np.zeros((50, 80, 3), np.uint8)
    out2, _ = faces.crop_square(big, row * 0 + np.r_[10, 10, 30, 30, np.zeros(11)].astype(np.float32), scale=3.0)
    assert out2.shape[:2] == (50, 50)              # never larger than the image allows
