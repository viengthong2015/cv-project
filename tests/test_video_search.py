"""Tests for core/video_search.py (video I/O, sampling, grouping, thresholds)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core import video_search as vs
from tests.conftest import needs_models


def test_probe_video_reads_metadata(tiny_video: Path):
    info = vs.probe_video(tiny_video)
    assert info.fps == pytest.approx(10.0, abs=0.01)
    assert info.frame_count == 30
    assert (info.width, info.height) == (64, 48)
    assert info.duration == pytest.approx(3.0, abs=0.01)
    assert info.name == "tiny.avi"


def test_probe_video_rejects_bad_file(tmp_path: Path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"this is not a video")
    with pytest.raises(ValueError):
        vs.probe_video(bad)


def test_iter_sampled_frames_reads_every_nth_frame(tiny_video: Path):
    got = list(vs.iter_sampled_frames(tiny_video, interval=5))
    assert [i for i, _ in got] == [0, 5, 10, 15, 20, 25]
    # MJPG is lossy, so compare brightness approximately
    assert abs(float(got[2][1].mean()) - 80) < 4


def test_iter_sampled_frames_interval_below_one_means_every_frame(tiny_video: Path):
    assert len(list(vs.iter_sampled_frames(tiny_video, interval=0))) == 30


@pytest.mark.parametrize("frame,fps,expected", [(15, 30, 0.5), (0, 25, 0.0), (50, 0, 2.0)])
def test_frame_to_timestamp(frame, fps, expected):
    assert vs.frame_to_timestamp(frame, fps) == pytest.approx(expected)


@pytest.mark.parametrize("secs,text", [(0, "00:00.0"), (65.34, "01:05.3"), (3725, "1:02:05.0")])
def test_format_timestamp(secs, text):
    assert vs.format_timestamp(secs) == text


def test_group_appearances_splits_on_gaps():
    times = [0.0, 1.0, 1.5, 5.0, 5.5, 20.0]
    scores = [40, 55, 45, 60, 38, 70]
    groups = vs.group_appearances(times, scores, max_gap=2.0)
    assert [(g["start"], g["end"], g["best"], g["count"]) for g in groups] == [
        (0.0, 1.5, 55, 3), (5.0, 5.5, 60, 2), (20.0, 20.0, 70, 1)]


def test_group_appearances_sorts_input_and_handles_empty():
    assert vs.group_appearances([], []) == []
    groups = vs.group_appearances([2.5, 0.0, 1.0], [10, 20, 30], max_gap=2.0)
    assert len(groups) == 1 and groups[0]["start"] == 0.0 and groups[0]["end"] == 2.5
    # exactly 2 s apart is NOT "under 2 s" -> two appearances
    assert len(vs.group_appearances([0.0, 2.0], [50, 50], max_gap=2.0)) == 2


def test_apply_thresholds_filters_and_labels():
    df = pd.DataFrame({"score_pct": [20.0, 30.0, 40.0, 36.0]})
    out = vs.apply_thresholds(df, accept_pct=36, possible_pct=28)
    assert list(out["score_pct"]) == [30.0, 40.0, 36.0]
    assert list(out["status"]) == ["review", "accepted", "accepted"]


def test_apply_thresholds_on_empty_frame_keeps_status_column():
    out = vs.apply_thresholds(pd.DataFrame({"score_pct": []}), 36, 28)
    assert "status" in out.columns and out.empty


def test_count_by_status():
    scores = [10, 29, 30, 36, 90]
    assert vs.count_by_status(scores, 36, 28) == (2, 2)


def test_preprocess_frame_resizes_and_keeps_color():
    frame = np.random.default_rng(0).integers(0, 256, (360, 640, 3), dtype=np.uint8)
    s = vs.SearchSettings(process_width=320, denoise=True, clahe=True)
    out = vs.preprocess_frame(frame, s)
    assert out.shape == (180, 320, 3)
    s2 = vs.SearchSettings(process_width=1280, denoise=False, clahe=False)
    assert np.array_equal(vs.preprocess_frame(frame, s2), frame)


def test_default_settings_keep_small_faces_of_hd_videos():
    """Regression (video 002, 1024x576): shrinking to 640 px turned ~26-px faces into ~16-px faces,
    and the 30-px minimum then dropped every face of the searched person."""
    s = vs.SearchSettings()
    for h, w in [(576, 1024), (720, 1280)]:
        assert vs.preprocess_frame(np.zeros((h, w, 3), np.uint8), s).shape[:2] == (h, w)
    assert s.min_face_size <= 20


def test_summarize_per_video_counts_appearances():
    df = pd.DataFrame({
        "video": ["a.mp4"] * 4 + ["b.mp4"],
        "time_s": [0.0, 0.5, 10.0, 11.0, 3.0],
        "score_pct": [50.0, 40.0, 30.0, 45.0, 31.0],
    })
    summ = vs.summarize_per_video(df, accept_pct=36, possible_pct=28, max_gap=2.0)
    a = summ[summ["video"] == "a.mp4"].iloc[0]
    b = summ[summ["video"] == "b.mp4"].iloc[0]
    assert (a["appearances"], a["to_review"], a["best_pct"]) == (2, 1, 50.0)
    assert (b["appearances"], b["to_review"], b["best_pct"]) == (0, 1, 31.0)


@needs_models
def test_search_video_without_faces_finds_nothing(tiny_video: Path, tmp_path: Path):
    from core import faces
    det, rec = faces.create_detector(), faces.create_recognizer()
    target = np.ones(128, np.float32) / np.sqrt(128)
    progress: list[float] = []
    res = vs.search_video(vs.probe_video(tiny_video), target, det, rec,
                          vs.SearchSettings(frame_interval=10, min_face_size=10),
                          snapshot_dir=tmp_path / "snaps", progress_cb=progress.append)
    assert res.matches == [] and res.detections == []
    assert res.frames_processed == 3
    assert progress and progress[-1] == pytest.approx(1.0)
    assert res.seconds >= 0


def test_read_frame_index_returns_that_frame(tiny_video: Path):
    frame = vs.read_frame_index(tiny_video, 10)
    assert frame is not None and abs(float(frame.mean()) - 80) < 4
    assert vs.read_frame_index(tiny_video, 999) is None


def test_pick_evidence_takes_best_and_skips_near_duplicates():
    df = pd.DataFrame({
        "video": ["a.mp4", "a.mp4", "a.mp4", "b.mp4", "a.mp4"],
        "time_s": [1.0, 1.5, 10.0, 1.2, 20.0],
        "score_pct": [50.0, 60.0, 40.0, 45.0, 10.0],
    })
    picked = vs.pick_evidence(df, n=3, min_gap=2.0)
    # 60 @ a:1.5 first; 50 @ a:1.0 is a near-duplicate; then 45 @ b:1.2 (other video), 40 @ a:10.0
    assert list(picked["score_pct"]) == [60.0, 45.0, 40.0]
    assert vs.pick_evidence(df.iloc[0:0], n=3).empty


def test_search_video_logs_box_for_every_detected_face(tiny_video: Path, tmp_path: Path, monkeypatch):
    from core import faces
    row = np.zeros((1, 15), np.float32)
    row[0, :4] = [10, 12, 20, 22]
    target = np.ones(128, np.float32) / np.sqrt(128)
    monkeypatch.setattr(faces, "detect_faces", lambda det, img, min_face_size=0, max_side=0: row)
    monkeypatch.setattr(faces, "align_face", lambda rec, img, r: np.zeros((112, 112, 3), np.uint8))
    monkeypatch.setattr(faces, "face_embedding", lambda rec, aligned: -target)  # dissimilar -> 0 %
    res = vs.search_video(vs.probe_video(tiny_video), target, None, None,
                          vs.SearchSettings(frame_interval=10, min_face_size=10),
                          snapshot_dir=tmp_path / "snaps")
    assert res.matches == [] and len(res.detections) == 3
    d = res.detections[0]
    assert (d["x"], d["y"], d["w"], d["h"]) == (10, 12, 20, 22)
    assert d["score_pct"] == 0.0


def test_summarize_best_pct_uses_all_detected_faces():
    matches = pd.DataFrame(columns=["video", "time_s", "score_pct"])
    dets = pd.DataFrame({"video": ["a.mp4", "a.mp4"], "time_s": [1.0, 2.0], "score_pct": [12.5, 21.0]})
    summ = vs.summarize_per_video(matches, 36, 28, videos=["a.mp4"], detections=dets)
    row = summ.iloc[0]
    assert (row["appearances"], row["to_review"], row["best_pct"]) == (0, 0, 21.0)


def test_probe_video_reports_codec(tiny_video: Path):
    assert vs.probe_video(tiny_video).fourcc == "MJPG"


@pytest.mark.parametrize("ext,fourcc,ok", [
    (".mp4", "avc1", True), (".mp4", "h264", True), (".mp4", "mp4v", False),
    (".avi", "H264", False), (".avi", "MJPG", False), (".mp4", "", False),
])
def test_browser_playable(ext, fourcc, ok):
    assert vs.browser_playable(ext, fourcc) is ok


@pytest.mark.parametrize("t,expected", [
    (1.2, (0.0, 3.5)),      # inside the appearance 0.5–1.5 s -> whole appearance with padding, clipped at 0
    (8.0, (7.0, 10.0)),     # single match at 8 s -> 1 s before, 2 s after
    (9.5, (8.5, 10.0)),     # clipped at the end of the video (10 s)
])
def test_clip_window(t, expected):
    groups = [{"start": 0.5, "end": 1.5}, {"start": 8.0, "end": 8.0}]
    assert vs.clip_window(t, groups, duration=10.0, before=1.0, after=2.0) == pytest.approx(expected)


def test_search_video_scores_best_of_all_references(tiny_video: Path, tmp_path: Path, monkeypatch):
    from core import faces
    row = np.zeros((1, 15), np.float32)
    row[0, :4] = [10, 12, 20, 22]
    a, b = np.eye(128, dtype=np.float32)[0], np.eye(128, dtype=np.float32)[1]
    monkeypatch.setattr(faces, "detect_faces", lambda det, img, min_face_size=0, max_side=0: row)
    monkeypatch.setattr(faces, "align_face", lambda rec, img, r: np.zeros((112, 112, 3), np.uint8))
    monkeypatch.setattr(faces, "face_embedding", lambda rec, aligned: b)   # same as reference photo #2
    res = vs.search_video(vs.probe_video(tiny_video), np.stack([a, b]), None, None,
                          vs.SearchSettings(frame_interval=10, min_face_size=10),
                          snapshot_dir=tmp_path / "snaps")
    assert {d["ref_no"] for d in res.detections} == {2}
    assert res.matches and res.matches[0]["score_pct"] == pytest.approx(100.0)
    assert res.matches[0]["ref_no"] == 2


@pytest.mark.parametrize("v,expected", [(None, None), ("", None), (float("nan"), None), (0, None),
                                        (2, 2), (2.0, 2), ("3", 3)])
def test_ref_number_handles_missing_values(v, expected):
    assert vs.ref_number(v) == expected


def test_matches_at_thresholds_sorts_and_survives_a_frame_without_columns():
    df = pd.DataFrame({"video": ["a", "a", "b"], "score_pct": [30.0, 50.0, 20.0]})
    out = vs.matches_at_thresholds(df, accept_pct=36, possible_pct=28)
    assert list(out["score_pct"]) == [50.0, 30.0] and list(out["status"]) == ["accepted", "review"]
    assert list(vs.matches_at_thresholds(df, 36, 28, order="asc")["score_pct"]) == [30.0, 50.0]
    assert vs.matches_at_thresholds(pd.DataFrame(), 36, 28).empty     # matches.csv missing -> no crash
