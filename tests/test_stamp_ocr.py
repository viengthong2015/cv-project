"""Tests for core/stamp_ocr.py (reading the date-time printed in a video frame) and the stamp times of a search."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from core import stamp_ocr as so
from core import video_search as vs

FIX = Path(__file__).parent / "fixtures"


@pytest.mark.parametrize("name, expected", [("stamp_190900.png", "2026-11-23 19:09:00"),
                                            ("stamp_190910.png", "2026-11-23 19:09:10")])
def test_read_stamp_from_frame_corner(name, expected):
    img = cv2.imread(str(FIX / name))
    assert so.read_stamp(img) == expected
    # other video sizes: the same stamp smaller or larger
    assert so.read_stamp(cv2.resize(img, None, fx=0.8, fy=0.8, interpolation=cv2.INTER_AREA)) == expected
    assert so.read_stamp(cv2.resize(img, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)) == expected


def test_no_stamp_gives_empty():
    img = cv2.imread(str(FIX / "stamp_190900.png"))
    img[:, :] = (60, 60, 60)
    assert so.read_stamp(img) == ""
    assert so.read_stamp(np.zeros((50, 50, 3), np.uint8)) == ""


def test_parse_digits_checks_date_and_time():
    assert so.parse_digits("20261123190910") == "2026-11-23 19:09:10"
    assert so.parse_digits("20261323190910") == ""      # month 13
    assert so.parse_digits("20261123256010") == ""      # 25:60


def test_fill_stamp_times_uses_median_offset_and_ignores_misreads():
    m = [{"time_s": 0.0, "stamp_time": "2026-11-23 19:09:00"},
         {"time_s": 5.2, "stamp_time": "2026-11-23 19:09:05"},
         {"time_s": 7.0, "stamp_time": ""},                       # stamp not readable on this frame
         {"time_s": 9.9, "stamp_time": "2026-11-23 19:09:59"},    # misread
         {"time_s": 10.0, "stamp_time": "2026-11-23 19:09:10"}]
    vs.fill_stamp_times(m)
    assert [x["stamp_time"] for x in m] == ["2026-11-23 19:09:00", "2026-11-23 19:09:05", "2026-11-23 19:09:07",
                                            "2026-11-23 19:09:09", "2026-11-23 19:09:10"]


def test_fill_stamp_times_without_reads_gives_empty():
    m = [{"time_s": 1.0, "stamp_time": ""}, {"time_s": 2.0, "stamp_time": None}]
    vs.fill_stamp_times(m)
    assert [x["stamp_time"] for x in m] == ["", ""]
