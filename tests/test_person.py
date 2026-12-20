"""Tests for ui/person.py (how the personal details of a registered person are shown)."""
from __future__ import annotations

from datetime import date

import pandas as pd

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


# ---------------------------------------------------------------- CSV export: the searched person on every row
PERSON_COLS = ["ref.face_id", "ref.person_name", "ref.first_name", "ref.last_name", "ref.birth_date", "ref.gender",
               "ref.nationality", "ref.province", "ref.district", "ref.village"]


def test_export_columns_of_a_registered_person():
    face = {"face_id": "F-0003", "name": "Somchai O'Neil", "first_name": "Somchai", "last_name": "O'Neil",
            "birth_date": "1990-04-13", "gender": "female", "nationality": "Laos", "nationality_code": "LA",
            "province": "ນະຄອນຫຼວງ ວຽງຈັນ", "district": "ສີສັດຕະນາກ", "village": "ບ້ານ ໂພນປ່າເປົ້າ",
            "photos": [{"embedding": [0.0] * 128}]}
    cols = person.export_columns(face)
    assert list(cols) == [t(k) for k in PERSON_COLS]          # Face ID first, one column per registered field
    assert list(cols.values()) == ["F-0003", "Somchai O'Neil", "Somchai", "O'Neil", "13/04/1990",
                                   t("ref.gender.female"), "Laos", "ນະຄອນຫຼວງ ວຽງຈັນ", "ສີສັດຕະນາກ",
                                   "ບ້ານ ໂພນປ່າເປົ້າ"]       # plain text for Excel: no HTML escaping, no age


def test_export_columns_are_always_present_and_empty_when_unknown():
    assert person.export_columns(None) == {t(k): "" for k in PERSON_COLS}   # unregistered photo
    cols = person.export_columns({"face_id": "F-0009", "name": ""})
    assert cols[t("ref.face_id")] == "F-0009" and cols[t("ref.gender")] == "" and cols[t("ref.birth_date")] == ""


def test_searched_face_uses_the_current_registry_record():
    faces = {"F-0003": {"face_id": "F-0003", "name": "New name", "photos": []}}
    assert person.searched_face({"face_id": "F-0003", "name": "Old name"}, faces) is faces["F-0003"]
    # the person was deleted after the search -> what the search saved
    assert person.searched_face({"face_id": "F-0007", "name": "Gone"}, faces) == {"face_id": "F-0007", "name": "Gone"}
    assert person.searched_face({"face_id": "", "source": "photo.jpg"}, faces) is None   # unregistered photo
    assert person.searched_face({}, faces) is None


def test_with_person_columns_puts_the_person_first_on_every_row():
    table = pd.DataFrame({"Video": ["a.mp4", "b.mp4"], "Match %": [61.2, 48.0]})
    out = person.with_person_columns(table, {"Face ID": "F-0003", "Name": "VT"})
    assert list(out.columns) == ["Face ID", "Name", "Video", "Match %"]
    assert out["Face ID"].tolist() == ["F-0003", "F-0003"] and out["Name"].tolist() == ["VT", "VT"]
    assert out["Video"].tolist() == ["a.mp4", "b.mp4"]
    assert list(table.columns) == ["Video", "Match %"]          # the shown table is not changed


def test_export_file_name_carries_the_face_id():
    assert person.export_file_name("face_search_results", "F-0003") == "face_search_results_F-0003.csv"
    assert person.export_file_name("face_search_results", "") == "face_search_results.csv"
