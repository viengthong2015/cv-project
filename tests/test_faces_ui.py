"""Tests for the search target built from a registered person (ui/faces_ui.py)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import streamlit as st

from core import face_registry as reg
from ui import faces_ui as fu


def _emb(seed: int) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=128).astype(np.float32)
    return v / np.linalg.norm(v)


def _person_with_two_photos(tmp_path: Path) -> dict:
    img = np.full((60, 50, 3), 120, np.uint8)
    aligned = np.full((112, 112, 3), 60, np.uint8)
    reg.register_face("F-0001", _emb(1), img, aligned, "", [5, 6, 30, 32], name="Ana", folder=tmp_path)
    reg.add_photo("F-0001", _emb(2), img, aligned, "", [50, 6, 30, 32], folder=tmp_path)
    return reg.load_faces(tmp_path)["F-0001"]


def test_target_vectors_accepts_old_target():
    v = np.ones(128, np.float32)
    assert fu.target_vectors({"embedding": v}).shape == (1, 128)
    assert fu.target_vectors({"embeddings": np.stack([v, v])}).shape == (2, 128)


def test_target_from_face_uses_every_photo(tmp_path: Path):
    face = _person_with_two_photos(tmp_path)
    fu.set_target_from_face(face)
    tgt = st.session_state.target
    assert fu.target_vectors(tgt).shape == (2, 128)
    assert np.allclose(fu.target_vectors(tgt)[1], _emb(2), atol=1e-5)
    assert len(tgt["refs"]) == 2 and tgt["aligned"] is tgt["refs"][0]
    assert (tgt["face_id"], tgt["name"]) == ("F-0001", "Ana")


def test_target_from_face_skips_missing_aligned(tmp_path: Path):
    face = _person_with_two_photos(tmp_path)
    reg.abs_path(face["photos"][1]["aligned"]).unlink()
    fu.set_target_from_face(face)
    tgt = st.session_state.target
    assert fu.target_vectors(tgt).shape == (2, 128)
    # refs keep the photo numbering of the embeddings (photo #2 -> refs[1]), a missing file is None
    assert len(tgt["refs"]) == 2 and tgt["refs"][1] is None and tgt["aligned"] is tgt["refs"][0]


def test_target_cover_is_first_existing_photo(tmp_path: Path):
    face = _person_with_two_photos(tmp_path)
    reg.abs_path(face["photos"][0]["aligned"]).unlink()
    fu.set_target_from_face(face)
    tgt = st.session_state.target
    assert tgt["refs"][0] is None and tgt["aligned"] is tgt["refs"][1]
