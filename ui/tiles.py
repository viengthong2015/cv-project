"""Shared grid of media tiles for the Video library and Reference Face pages.

Every tile = thumbnail (with small badges) + title + one short info line + a ⋮ menu.
The menu returns the chosen action; the page then opens the matching dialog
(play / view, details, delete, add new). Styles: .fs-thumb / .fs-tile-* in ui/common.py.
"""
from __future__ import annotations

import base64
import hashlib
import html
from collections.abc import Callable, Sequence

import streamlit as st

from i18n import t

MENU_ICONS = {
    "play": ":material/play_arrow:", "view": ":material/image:", "details": ":material/info:",
    "search": ":material/person_search:", "add": ":material/add:", "delete": ":material/delete:",
    "add_photo": ":material/add_a_photo:",
}

PIN_SVG = ('<svg viewBox="0 0 24 24" width="13" height="13" aria-hidden="true"><path fill="currentColor" '
           'd="M12 2a7 7 0 0 0-7 7c0 5.2 7 13 7 13s7-7.8 7-13a7 7 0 0 0-7-7zm0 9.5A2.5 2.5 0 1 1 12 6.5a2.5 '
           '2.5 0 0 1 0 5z"/></svg>')


def item_key(prefix: str, ident: str) -> str:
    """Stable widget / CSS key for one item (file names can contain spaces, dots or Lao letters)."""
    return f"{prefix}_{hashlib.sha1(ident.encode('utf-8')).hexdigest()[:12]}"


def jpeg_uri(jpeg: bytes | None) -> str | None:
    """JPEG bytes -> data: URI for an <img> tag."""
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii") if jpeg else None


def esc(text) -> str:
    return html.escape(str(text), quote=True)


def thumb_html(src: str | None, kind: str = "video", badges: Sequence[tuple[str, str]] = (),
               extra_class: str = "") -> str:
    """Thumbnail box with a fixed aspect ratio (video 16:9, face 1:1) and badges [(css class, text)]."""
    inner = (f'<img src="{src}" alt="">' if src
             else f'<div class="fs-thumb-empty">{esc(t("tile.no_preview"))}</div>')
    marks = "".join(f'<span class="fs-badge {cls}">{esc(text)}</span>' for cls, text in badges)
    return f'<div class="fs-thumb {kind} {extra_class}">{inner}{marks}</div>'


def text_html(title: str, meta: Sequence[str] = (), muted_title: bool = False) -> str:
    """Title (one line, cut with …) and one info line. `meta` items are already safe HTML."""
    cls = "fs-tile-title muted" if muted_title else "fs-tile-title"
    line = "".join(f"<span>{m}</span>" for m in meta if m)
    return (f'<div class="fs-tile-text"><div class="{cls}" title="{esc(title)}">{esc(title)}</div>'
            f'<div class="fs-tile-meta">{line or "&nbsp;"}</div></div>')


def tile(key: str, thumb: str, text: str, actions: Sequence[str], labels: dict[str, str]) -> str | None:
    """Draw one tile; returns the action chosen in its ⋮ menu (or None)."""
    with st.container(border=True, key=f"tile_{key}", gap="small"):
        st.markdown(thumb, unsafe_allow_html=True)
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            st.markdown(text, unsafe_allow_html=True, width="stretch")
            return st.menu_button("", options=list(actions), key=f"tmenu_{key}", icon=":material/more_vert:",
                                  type="tertiary", help=t("tile.menu"),
                                  format_func=lambda a: f"{MENU_ICONS[a]} {labels[a]}")


def grid(items: Sequence, per_row: int, draw: Callable[[object], str | None]) -> tuple[str, object] | None:
    """Lay the items out in rows of `per_row` equal columns. Returns (action, item) of a used menu."""
    chosen = None
    for start in range(0, len(items), per_row):
        for col, item in zip(st.columns(per_row, gap="small"), items[start:start + per_row]):
            with col:
                action = draw(item)
            if action and chosen is None:
                chosen = (action, item)
    return chosen


def open_dialog(title: str, icon: str, body: Callable, *args, width: str = "large") -> None:
    """Open a modal dialog. Widgets inside rerun only the dialog; st.rerun() closes it."""
    st.dialog(title, icon=icon, width=width)(body)(*args)


def facts_html(rows: Sequence[tuple[str, str]]) -> str:
    """Two-column label / value list used in the details dialogs (values already safe HTML)."""
    cells = "".join(f"<dt>{esc(k)}</dt><dd>{v}</dd>" for k, v in rows)
    return f'<dl class="fs-facts">{cells}</dl>'
