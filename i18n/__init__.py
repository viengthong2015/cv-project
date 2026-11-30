"""Two UI languages (Lao + English). All UI text lives in lo.json / en.json.

Use t("key") everywhere in the pages. If a key is missing (or empty) in the
current language, the English text is used; if it is missing in English too,
the key itself is shown so the problem is easy to spot.
"""
from __future__ import annotations

import json
from pathlib import Path

I18N_DIR = Path(__file__).resolve().parent
LANGUAGES: dict[str, str] = {"lo": "ລາວ", "en": "English"}
DEFAULT_LANG = "lo"

_cache: dict[str, tuple[float, dict[str, str]]] = {}


def load_strings(lang: str) -> dict[str, str]:
    """Load i18n/<lang>.json (re-read automatically when the file changes)."""
    path = I18N_DIR / f"{lang}.json"
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return {}
    cached = _cache.get(lang)
    if cached is None or cached[0] != mtime:
        _cache[lang] = (mtime, json.loads(path.read_text(encoding="utf-8")))
    return _cache[lang][1]


def current_lang() -> str:
    """Language chosen in the sidebar (kept in st.session_state['lang'])."""
    try:
        import streamlit as st
        # 'lang_p' is the permanent value; 'lang' is the selector widget (its state can be dropped on page switches)
        lang = st.session_state.get("lang_p") or st.session_state.get("lang", DEFAULT_LANG)
    except Exception:  # outside a Streamlit run (tests, scripts)
        lang = DEFAULT_LANG
    return lang if lang in LANGUAGES else DEFAULT_LANG


def t(key: str, lang: str | None = None, **kwargs) -> str:
    """Translate `key` into the current language and fill {placeholders} from kwargs."""
    lang = lang or current_lang()
    text = load_strings(lang).get(key) or load_strings("en").get(key) or key
    if kwargs:
        try:
            text = text.format(**kwargs)
        except (KeyError, IndexError, ValueError):
            pass
    return text
