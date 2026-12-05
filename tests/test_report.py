"""Tests for core/report.py (dashboard: per-video report, by unit, by date, key findings)."""
from __future__ import annotations

import pandas as pd
import pytest

from core import report

PER_VIDEO = [
    {"video": "a.mp4", "duration_s": 10.0, "faces": 5, "seconds": 1.0},
    {"video": "b.mp4", "duration_s": 20.0, "faces": 3, "seconds": 2.0},
    {"video": "c.mp4", "duration_s": 30.0, "faces": 2, "seconds": 3.0},
]
MATCHES = pd.DataFrame({
    "video": ["a.mp4", "a.mp4", "a.mp4", "b.mp4"],
    "time_s": [1.0, 1.5, 8.0, 2.0],
    "score_pct": [50.0, 40.0, 45.0, 30.0],
})
DETS = pd.DataFrame({"video": ["c.mp4", "c.mp4"], "time_s": [3.0, 4.0], "score_pct": [20.0, 10.0]})
META = {
    "a.mp4": {"title": "Gate", "date": "2026-11-01", "unit_id": "U1", "lat": 17.9, "lng": 102.6},
    "b.mp4": {"title": "Hall", "date": "2026-11-02", "unit_id": "U1", "lat": 17.8, "lng": 102.7},
    "c.mp4": {"title": "Road", "date": "2026-11-02", "unit_id": "U2", "lat": 18.0, "lng": 102.5},
}


@pytest.fixture
def rep() -> pd.DataFrame:
    return report.video_report(PER_VIDEO, MATCHES, DETS, META, accept_pct=36, possible_pct=28)


def test_video_report_status_appearances_and_best(rep):
    assert list(rep["video"]) == ["a.mp4", "b.mp4", "c.mp4"]
    assert list(rep["status"]) == ["found", "review", "not_found"]
    a = rep.iloc[0]
    assert (a["appearances"], a["to_review"], a["best_pct"], a["first_seen_s"]) == (2, 0, 50.0, 1.0)
    assert (a["title"], a["unit_id"], a["date"]) == ("Gate", "U1", "2026-11-01")
    assert rep.iloc[2]["best_pct"] == 20.0          # from all detected faces
    assert pd.isna(rep.iloc[2]["first_seen_s"])


def test_video_report_without_metadata_uses_file_name():
    rep = report.video_report(PER_VIDEO[:1], MATCHES, DETS, {}, 36, 28)
    r = rep.iloc[0]
    assert r["title"] == "a.mp4" and r["unit_id"] == "" and r["date"] == ""
    assert pd.isna(r["lat"])


def test_unit_summary(rep):
    u = report.unit_summary(rep).set_index("unit_id")
    assert (u.loc["U1", "videos"], u.loc["U1", "found"], u.loc["U1", "review"], u.loc["U1", "appearances"]) == (2, 1, 1, 2)
    assert (u.loc["U2", "videos"], u.loc["U2", "not_found"]) == (1, 1)


def test_date_summary(rep):
    d = report.date_summary(rep).set_index("date")
    assert (d.loc["2026-11-01", "videos"], d.loc["2026-11-01", "appearances"]) == (1, 2)
    assert (d.loc["2026-11-02", "videos"], d.loc["2026-11-02", "appearances"]) == (2, 0)


def test_key_findings(rep):
    k = report.key_findings(rep)
    assert (k["videos"], k["found"], k["review"], k["appearances"]) == (3, 1, 1, 2)
    assert (k["best_title"], k["best_pct"]) == ("Gate", 50.0)
    assert (k["first_title"], k["first_date"], k["first_time_s"]) == ("Gate", "2026-11-01", 1.0)
    assert k["units_found"] == ["U1"]


def test_key_findings_when_nothing_found():
    rep = report.video_report(PER_VIDEO[2:], MATCHES.iloc[0:0], DETS, META, 36, 28)
    k = report.key_findings(rep)
    assert (k["found"], k["appearances"], k["first_title"]) == (0, 0, None)


# ---------------------------------------------------------------- tracking map (sightings)
TRACK_MATCHES = pd.DataFrame({
    "video": ["b.mp4", "b.mp4", "a.mp4", "a.mp4", "a.mp4", "c.mp4"],
    "time_s": [5.0, 5.5, 1.0, 1.5, 20.0, 3.0],
    "score_pct": [40.0, 50.0, 30.0, 45.0, 31.0, 20.0],
    "frame": [150, 165, 30, 45, 600, 90],
    "face_crop": ["b1.jpg", "b2.jpg", "a1.jpg", "a2.jpg", "a3.jpg", "c1.jpg"],
    "snapshot": ["b1f.jpg", "b2f.jpg", "a1f.jpg", "a2f.jpg", "a3f.jpg", "c1f.jpg"],
})
TRACK_META = {
    "a.mp4": {"title": "Gate", "date": "2026-11-01", "start_time": "09:00:00", "unit_id": "U1", "lat": 17.90, "lng": 102.60},
    "b.mp4": {"title": "Hall", "date": "2026-11-01", "start_time": "08:00:00", "unit_id": "U1", "lat": 17.95, "lng": 102.65},
    "c.mp4": {"title": "Road", "date": "2026-11-02", "unit_id": "U2", "lat": 18.00, "lng": 102.50},
}


def test_sightings_grouped_ordered_in_time_with_clock_time():
    s = report.sightings(TRACK_MATCHES, TRACK_META, accept_pct=36, possible_pct=28)
    # b.mp4 starts at 08:00 -> first; a.mp4 (09:00) has two sightings; c.mp4 score 20 % is below Possible
    assert list(s["order"]) == [1, 2, 3]
    assert list(s["video"]) == ["b.mp4", "a.mp4", "a.mp4"]
    first = s.iloc[0]
    assert (first["status"], first["best_pct"], first["face_crop"], first["frame"]) == ("accepted", 50.0, "b2.jpg", 165)
    assert first["detected_at"] == "2026-11-01 08:00:05"
    assert (first["t_start"], first["t_end"]) == (5.0, 5.5)
    assert list(s["status"]) == ["accepted", "accepted", "review"]   # a.mp4 at 1.0-1.5 s has a 45 % match
    assert s.iloc[2]["detected_at"] == "2026-11-01 09:00:20"


def test_sightings_without_start_time_and_status_filter():
    meta = {k: {kk: vv for kk, vv in v.items() if kk != "start_time"} for k, v in TRACK_META.items()}
    s = report.sightings(TRACK_MATCHES, meta, 36, 28, statuses=("accepted",))
    assert list(s["status"]) == ["accepted", "accepted"]
    assert (s["detected_at"] == "").all()
    assert list(s["video"]) == ["a.mp4", "b.mp4"]          # same date: ordered by position in the video
    assert report.sightings(TRACK_MATCHES.iloc[0:0], TRACK_META, 36, 28).empty


def test_haversine_km():
    assert report.haversine_km(0, 0, 0, 1) == pytest.approx(111.19, abs=0.1)
    assert report.haversine_km(17.9757, 102.6331, 17.9757, 102.6331) == 0


def test_spread_points_separates_markers_at_the_same_place():
    s = report.spread_points(report.sightings(TRACK_MATCHES, TRACK_META, 36, 28))
    a = s[s["video"] == "a.mp4"]
    assert (a.iloc[0]["plot_lat"], a.iloc[0]["plot_lng"]) == (17.90, 102.60)      # first one exactly on the place
    assert (a.iloc[1]["plot_lat"], a.iloc[1]["plot_lng"]) != (17.90, 102.60)
    assert report.haversine_km(17.90, 102.60, a.iloc[1]["plot_lat"], a.iloc[1]["plot_lng"]) < 0.1


def test_movement_summary():
    s = report.sightings(TRACK_MATCHES, TRACK_META, 36, 28)
    m = report.movement_summary(s)
    assert (m["sightings"], m["places"]) == (3, 2)
    assert m["distance_km"] == pytest.approx(report.haversine_km(17.95, 102.65, 17.90, 102.60), abs=1e-6)
    assert (m["first"], m["last"]) == ("2026-11-01 08:00:05", "2026-11-01 09:00:20")


def test_sightings_carry_ref_no_of_best_row():
    m = TRACK_MATCHES.assign(ref_no=[1] * len(TRACK_MATCHES))
    best = m[m["video"] == "b.mp4"]["score_pct"].idxmax()
    m.loc[best, "ref_no"] = 2
    s = report.sightings(m, TRACK_META, accept_pct=36, possible_pct=28)
    assert s.iloc[0]["video"] == "b.mp4" and s.iloc[0]["ref_no"] == 2


def test_sightings_without_ref_no_column():
    s = report.sightings(TRACK_MATCHES, TRACK_META, accept_pct=36, possible_pct=28)
    assert "ref_no" in s.columns and s["ref_no"].isna().all()


def test_sightings_prefer_the_time_printed_in_the_video():
    m = TRACK_MATCHES.copy()
    m["stamp_time"] = ""
    m.loc[m["video"] == "a.mp4", "stamp_time"] = "2026-10-30 07:00:01"     # stamp in a.mp4 -> earliest
    s = report.sightings(m, TRACK_META, accept_pct=36, possible_pct=28)
    first = s.iloc[0]
    assert (first["video"], first["detected_at"], first["time_source"]) == ("a.mp4", "2026-10-30 07:00:01", "stamp")
    b = s[s["video"] == "b.mp4"].iloc[0]
    assert (b["detected_at"], b["time_source"]) == ("2026-11-01 08:00:05", "start_time")
