"""Tests for the i18n files and the t() helper."""
from __future__ import annotations

import json
import re
import string
from pathlib import Path

import i18n

I18N_DIR = Path(i18n.__file__).resolve().parent


def _load(lang: str) -> dict[str, str]:
    return json.loads((I18N_DIR / f"{lang}.json").read_text(encoding="utf-8"))


def test_lo_and_en_have_the_same_keys():
    lo, en = _load("lo"), _load("en")
    assert set(lo) - set(en) == set(), "keys only in lo.json"
    assert set(en) - set(lo) == set(), "keys only in en.json"


def test_no_empty_values():
    for lang in ("lo", "en"):
        empty = [k for k, v in _load(lang).items() if not str(v).strip()]
        assert empty == [], f"empty values in {lang}.json: {empty}"


def test_placeholders_match_between_languages():
    lo, en = _load("lo"), _load("en")
    fmt = string.Formatter()
    for key in en:
        names_en = {f for _, f, _, _ in fmt.parse(en[key]) if f}
        names_lo = {f for _, f, _, _ in fmt.parse(lo[key]) if f}
        assert names_en == names_lo, f"placeholder mismatch in '{key}'"


def test_lao_file_really_contains_lao_script():
    lao_chars = re.compile(r"[຀-໿]")
    lo = _load("lo")
    assert sum(1 for v in lo.values() if lao_chars.search(v)) > 0.8 * len(lo)


def test_t_returns_language_text_and_formats():
    assert i18n.t("app.title", lang="en") == _load("en")["app.title"]
    assert i18n.t("app.title", lang="lo") == _load("lo")["app.title"]


def test_t_falls_back_to_english_then_key(monkeypatch):
    monkeypatch.setitem(i18n.load_strings("lo"), "only.en.test", "")
    monkeypatch.setitem(i18n.load_strings("en"), "only.en.test", "English text")
    assert i18n.t("only.en.test", lang="lo") == "English text"
    assert i18n.t("no.such.key", lang="lo") == "no.such.key"


def test_t_formats_placeholders():
    monkey = i18n.load_strings("en")
    monkey["tmp.fmt"] = "Hello {name}"
    try:
        assert i18n.t("tmp.fmt", lang="en", name="SFace") == "Hello SFace"
    finally:
        monkey.pop("tmp.fmt")
