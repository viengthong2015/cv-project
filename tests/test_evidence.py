"""Tests for the evidence card helpers (ui/evidence.py)."""
from __future__ import annotations

from ui import evidence as ev


def test_card_badges_status_colour_score_and_time():
    badges = ev.card_badges("review", 35.74, 3.3)
    assert [cls for cls, _ in badges] == ["ev-review", "dur"]
    assert badges[0][1].endswith("35.7%")          # status word (any language) + match %
    assert badges[1][1] == "00:03.3"
    assert ev.card_badges("accepted", 37.9, 0.7)[0][0] == "ev-accepted"
