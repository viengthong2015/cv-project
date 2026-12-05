"""Tests for ui/person.py (how the personal details of a registered person are shown)."""
from __future__ import annotations

from datetime import date

from i18n import t
from ui import person


def test_fmt_birth_with_age():
    assert person.fmt_birth("1990-04-13", today=date(2026, 4, 12)) == f"13/04/1990 ({t('person.age', n=35)})"
    assert person.fmt_birth("1990-04-13", today=date(2026, 4, 13)) == f"13/04/1990 ({t('person.age', n=36)})"
    assert person.fmt_birth("") == "" and person.fmt_birth("not a date") == ""


def test_person_facts_lists_only_known_fields():
    face = {"face_id": "F-0001", "name": "Somchai Vongsa", "first_name": "Somchai", "last_name": "Vongsa",
            "gender": "male", "nationality": "Laos", "nationality_code": "LA", "province": "ນະຄອນຫຼວງ ວຽງຈັນ",
            "lat": 17.97, "lng": 102.6, "photos": [{"embedding": [0.0] * 128}]}
    facts = dict(person.person_facts(face))
    assert facts[t("ref.person_name")] == "Somchai Vongsa"
    assert facts[t("ref.gender")] == t("ref.gender.male")
    assert facts[t("ref.nationality")] == "Laos"
    assert "ນະຄອນຫຼວງ ວຽງຈັນ" in facts[t("ref.address")]
    assert t("ref.birth_date") not in facts                   # not given -> not shown
