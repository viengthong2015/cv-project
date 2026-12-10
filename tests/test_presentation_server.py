"""Tests for the presentation: local web server (127.0.0.1 only, port fallback) and the
self-contained slides used online (Streamlit Cloud cannot reach the local server)."""
from __future__ import annotations

import re
import socket
import urllib.request
from pathlib import Path

import pytest

from ui import presentation


@pytest.mark.parametrize("url,local", [
    ("http://localhost:8501/", True),
    ("http://127.0.0.1:8501/search", True),
    ("http://[::1]:8501/", True),
    ("https://cv-project.streamlit.app/", False),
    ("https://cv-project.streamlit.app/~/+/presentation", False),
    ("http://192.168.1.20:8501/", False),
    ("", False),
])
def test_is_local_host(url, local):
    assert presentation.is_local_host(url) is local


def test_bundle_inlines_css_js_images_and_fonts(tmp_path: Path):
    (tmp_path / "images").mkdir()
    (tmp_path / "fonts").mkdir()
    (tmp_path / "images" / "a.jpg").write_bytes(b"\xff\xd8 jpeg")
    (tmp_path / "fonts" / "f.ttf").write_bytes(b"ttf")
    (tmp_path / "style.css").write_text('@font-face { src: url("fonts/f.ttf") format("truetype"); }\n'
                                        "body { color: red; }", encoding="utf-8")
    (tmp_path / "script.js").write_text("var x = 1;", encoding="utf-8")
    (tmp_path / "index.html").write_text('<html><head><link rel="stylesheet" href="style.css"></head><body>'
                                         '<img src="images/a.jpg"><script src="script.js?v=2"></script></body></html>',
                                         encoding="utf-8")
    html = presentation.bundle_html(tmp_path)
    assert "body { color: red; }" in html and "var x = 1;" in html
    assert 'src="data:image/jpeg;base64,' in html
    assert 'url("data:font/ttf;base64,' in html
    for ref in ('href="style.css"', 'src="script.js', 'src="images/', 'url("fonts/'):
        assert ref not in html


def test_real_slides_bundle_needs_no_other_files():
    if not (presentation.PRESENTATION_DIR / "index.html").is_file():
        pytest.skip("presentation/index.html is missing")
    html = presentation.bundle_html()
    assert 'href="style.css"' not in html and 'src="script.js' not in html
    assert not re.search(r'(src|href|url\()"?(images|fonts)/', html)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_server_serves_html_as_html(tmp_path: Path):
    (tmp_path / "index.html").write_text("<h1>slides</h1>", encoding="utf-8")
    port = _free_port()
    server, used = presentation.start_static_server(tmp_path, start_port=port)
    try:
        assert server.server_address[0] == "127.0.0.1"
        with urllib.request.urlopen(f"http://127.0.0.1:{used}/index.html", timeout=5) as r:
            assert r.headers.get_content_type() == "text/html"
            assert b"slides" in r.read()
    finally:
        server.shutdown()
        server.server_close()


def test_server_makes_browser_check_for_edited_files(tmp_path: Path):
    """Without this a browser can keep running an old script.js for a day after the slides change
    (the new button shows, but its click code is the old one)."""
    (tmp_path / "script.js").write_text("var x = 1;", encoding="utf-8")
    port = _free_port()
    server, used = presentation.start_static_server(tmp_path, start_port=port)
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{used}/script.js", timeout=5) as r:
            assert "no-cache" in (r.headers.get("Cache-Control") or "")
    finally:
        server.shutdown()
        server.server_close()


def test_server_tries_next_port_when_busy(tmp_path: Path):
    busy = socket.socket()
    busy.bind(("127.0.0.1", 0))
    busy.listen(1)
    port = busy.getsockname()[1]
    try:
        server, used = presentation.start_static_server(tmp_path, start_port=port, attempts=10)
        try:
            assert used != port and port < used <= port + 10
        finally:
            server.shutdown()
            server.server_close()
    finally:
        busy.close()
