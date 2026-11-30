"""Tests for the page tabs helper in ui/common.py."""
from __future__ import annotations

from ui import common as ui


def test_tab_default_keeps_a_known_tab_and_falls_back():
    ids = ["overview", "map", "clips"]
    assert ui.tab_default(ids, "map", "overview") == "map"
    assert ui.tab_default(ids, "gone", "overview") == "overview"
    assert ui.tab_default(ids, None, "nope") == "overview"


def test_tabs_keep_their_first_default_while_on_screen():
    # st.tabs counts `default` in its identity: changing it while the tabs are on screen resets them and
    # loses the user's click, so the default may only change when the tabs are created again
    ids = ["a", "b", "c"]
    assert ui.tabs_default(ids, alive=True, previous="a", stored="b") == "a"
    assert ui.tabs_default(ids, alive=False, previous="a", stored="b") == "b"
    assert ui.tabs_default(ids, alive=True, previous="gone", stored="b") == "b"


def test_video_filter_remembers_removed_videos_so_new_ones_show():
    # search 1 had a, b; the user removed b; search 2 adds c -> c must be shown
    assert ui.shown_videos(["a", "b", "c"], hidden=["b"]) == ["a", "c"]
    assert ui.hidden_videos(["a", "b", "c"], shown=["a"]) == ["b", "c"]
    assert ui.shown_videos(["a", "b"], hidden=["a", "b"]) == []        # removing every chip shows nothing


TAG = __import__("re").compile(r"<[a-zA-Z/][^>]*>")


def test_app_css_has_no_html_tags():
    # APP_CSS is injected as HTML: a tag inside it (even in a comment) ends the style block and every
    # style of the app is lost
    assert TAG.findall(ui.APP_CSS) == []
    assert TAG.findall("/* (for <p> margins) */") == ["<p>"]      # the check really catches the old bug
