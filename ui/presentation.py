"""The project slides (presentation/) - two ways to show them.

* On this computer (http://localhost:8501): Python's built-in http.server on 127.0.0.1
  serves presentation/ and the button opens the slides in a new browser tab.
  Streamlit's static file serving shows .html as plain text, so the slides need their own server.
* Online (e.g. Streamlit Community Cloud): 127.0.0.1 would be the visitor's own computer,
  so the button opens the Presentation page, which embeds one self-contained HTML string
  (CSS, JavaScript, images and the Lao font inlined).
"""
from __future__ import annotations

import base64
import re
import socketserver
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import streamlit as st
import streamlit.components.v1 as components

from i18n import t

PRESENTATION_DIR = Path(__file__).resolve().parent.parent / "presentation"
PRESENTATION_PAGE = "pages/presentation.py"
START_PORT = 8600
HOST = "127.0.0.1"
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
SLIDES_HEIGHT = 760          # px; the 1600×900 slides scale themselves to the frame
_MIME = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".gif": "image/gif",
         ".svg": "image/svg+xml", ".webp": "image/webp", ".ttf": "font/ttf", ".otf": "font/otf",
         ".woff": "font/woff", ".woff2": "font/woff2"}


class _QuietHandler(SimpleHTTPRequestHandler):
    """Static file handler with correct MIME types on Windows and no console logging."""

    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".html": "text/html", ".css": "text/css", ".js": "text/javascript",
        ".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg",
        ".ttf": "font/ttf", ".md": "text/plain; charset=utf-8",
    }

    def end_headers(self) -> None:
        # The browser must ask every time whether a file changed (unchanged files get a cheap
        # 304). Without this it may reuse an old script.js for hours after the slides are edited.
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, format: str, *args) -> None:  # noqa: A002 - signature from base class
        pass


class _LocalServer(ThreadingHTTPServer):
    allow_reuse_address = False  # on Windows SO_REUSEADDR would let two servers share a port
    daemon_threads = True

    def server_bind(self) -> None:
        # Skip HTTPServer's socket.getfqdn() which can be slow on Windows.
        socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name, self.server_port = str(host), int(port)


def start_static_server(directory: Path, start_port: int = START_PORT, host: str = HOST,
                        attempts: int = 20) -> tuple[ThreadingHTTPServer, int]:
    """Start a background static server for `directory`; if a port is busy try the next one."""
    handler = partial(_QuietHandler, directory=str(directory))
    last_err: OSError | None = None
    for port in range(start_port, start_port + attempts):
        try:
            server = _LocalServer((host, port), handler)
        except OSError as err:
            last_err = err
            continue
        threading.Thread(target=server.serve_forever, name=f"slides-{port}", daemon=True).start()
        return server, port
    raise OSError(f"no free port in {start_port}..{start_port + attempts - 1}") from last_err


@st.cache_resource(show_spinner=False)
def _slides_port() -> int:
    """Started once per Streamlit process (shared by all reruns and pages)."""
    _, port = start_static_server(PRESENTATION_DIR)
    return port


def presentation_url() -> str | None:
    """URL of the slides, or None if presentation/index.html does not exist."""
    if not (PRESENTATION_DIR / "index.html").is_file():
        return None
    try:
        return f"http://{HOST}:{_slides_port()}/index.html"
    except OSError:
        return None


def is_local_host(url: str) -> bool:
    """True if `url` points to this computer (localhost, 127.0.0.1, ::1)."""
    return (urlparse(url).hostname or "").lower() in LOCAL_HOSTS


def browser_is_local() -> bool:
    """True if the app is opened on this computer, False online (e.g. *.streamlit.app)."""
    url = getattr(st.context, "url", None)            # the address in the visitor's browser
    if not url:                                       # older Streamlit: use the Host header instead
        url = "http://" + (st.context.headers.get("Host") or "")
    return is_local_host(url)


def _data_uri(path: Path) -> str:
    mime = _MIME.get(path.suffix.lower(), "application/octet-stream")
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def _inline_assets(text: str, directory: Path, pattern: str) -> str:
    """Replace each relative file reference matched by `pattern` (group 1 = path) with a data URI."""
    def repl(m: re.Match) -> str:
        path = directory / m.group(1)
        return m.group(0).replace(m.group(1), _data_uri(path)) if path.is_file() else m.group(0)
    return re.sub(pattern, repl, text)


def bundle_html(directory: Path = PRESENTATION_DIR) -> str:
    """index.html with style.css, script.js, images and fonts inlined: one HTML string that
    needs no other files (about 7 MB because of the screenshots)."""
    d = Path(directory)
    css = _inline_assets((d / "style.css").read_text(encoding="utf-8"), d, r'url\("?((?:fonts|images)/[^")]+)"?\)')
    js = (d / "script.js").read_text(encoding="utf-8")
    html = (d / "index.html").read_text(encoding="utf-8")
    html = re.sub(r'<link[^>]*href="style\.css"[^>]*>', lambda _: f"<style>\n{css}\n</style>", html)
    # script.js may carry ?v=N: a new N makes browsers fetch a script they cached before an edit
    html = re.sub(r'<script src="script\.js(?:\?[^"]*)?"></script>', lambda _: f"<script>\n{js}\n</script>", html)
    return _inline_assets(html, d, r'src="((?:images|fonts)/[^"]+)"')


def show_slides(height: int = SLIDES_HEIGHT) -> None:
    """Embed the self-contained slides in the current page."""
    html = bundle_html()
    if hasattr(st, "iframe"):
        st.iframe(html, height=height, alt=t("pres.alt"))
    else:                                             # Streamlit versions without st.iframe
        components.html(html, height=height)


def presentation_button(key: str) -> None:
    """The 🎤 Presentation button: a new browser tab on this computer, the Presentation page online."""
    if not (PRESENTATION_DIR / "index.html").is_file():
        st.button(t("btn.presentation"), disabled=True, width="stretch", key=key)
        st.caption(t("msg.presentation_missing"))
        return
    url = presentation_url() if browser_is_local() else None
    if url:
        st.link_button(t("btn.presentation"), url, width="stretch", help=t("btn.presentation_help"))
    elif st.button(t("btn.presentation"), width="stretch", key=key, help=t("btn.presentation_help_online")):
        st.switch_page(PRESENTATION_PAGE)
