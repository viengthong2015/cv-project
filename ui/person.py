"""The personal details of a registered person: the form (register / edit) and how they are shown.

Nationality and address (province › district › village) come from DHIS2 lists (core/dhis2.py); the
location is set from the chosen village. Used by Reference Face (form + details) and Dashboard (person card).
"""
from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st

from core import dhis2
from core import face_registry as reg
from core import storage
from i18n import current_lang, t
from ui import tiles
from ui.map_picker import map_markers


GENDERS = ("male", "female")
OLD_VALUE = "__old__"      # a value typed before the DHIS2 lists were used (kept so it is not lost)
LEVELS = ("province", "district", "village")


def dhis2_cfg() -> dict:
    """The [dhis2] section of .streamlit/secrets.toml ({} if missing)."""
    try:
        return dict(st.secrets.get("dhis2", {}))
    except Exception:  # no secrets.toml
        return {}


@st.cache_data(ttl=3600, show_spinner=False)
def nationality_options() -> tuple[list[dict], bool]:
    """(options, live): the DHIS2 "Countries" option set, Laos first. live=False -> the saved copy is used."""
    cfg = dhis2_cfg()
    opts, live = [], False
    if cfg.get("url") and cfg.get("nationality_option_set"):
        try:
            opts, live = dhis2.fetch_option_set(cfg["url"], cfg.get("username", ""), cfg.get("password", ""),
                                                cfg["nationality_option_set"]), True
        except (OSError, ValueError):
            opts = []
    if not opts:
        opts = dhis2.load_snapshot()
    return dhis2.first(opts, "LA"), live


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def address_tree() -> tuple[dict, bool]:
    """(tree, live): provinces › districts › villages from the DHIS2 organisation unit groups.

    Downloaded at most once a day (~5-10 s); live=False -> the saved copy in assets/dhis2/ is used.
    """
    cfg = dhis2_cfg()
    if all(cfg.get(k) for k in ("url", "province_group", "district_group", "village_group")):
        try:
            return dhis2.fetch_address(cfg["url"], cfg.get("username", ""), cfg.get("password", ""),
                                       cfg["province_group"], cfg["district_group"], cfg["village_group"]), True
        except (OSError, ValueError):
            pass
    return dhis2.load_address_snapshot(), False


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def address_index() -> dict[str, dict]:
    """{unit id: unit} for provinces, districts and villages."""
    tree = address_tree()[0]
    return {u["id"]: u for level in ("provinces", "districts", "villages") for u in tree[level]}


def unit_name(u: dict, lang: str | None = None) -> str:
    return u["en"] if (lang or current_lang()) == "en" else (u.get("lo") or u["en"])


def coded_select(container, label: str, items: list[tuple[str, str]], stored_id: str, stored_text: str,
                 key: str, help_text: str, disabled: bool = False) -> str:
    """A selectbox of (id, label) items. Returns the chosen id, OLD_VALUE (older free text) or ''.

    A value saved as free text (no id) is shown as an extra first option, so it is not lost.
    """
    labels = dict(items)
    ids = [i for i, _ in items]
    if not stored_id and stored_text:
        ids.insert(0, OLD_VALUE)
    current = stored_id if stored_id in labels else (OLD_VALUE if OLD_VALUE in ids else None)
    choice = container.selectbox(label, ids, index=ids.index(current) if current else None,
                                 format_func=lambda i: stored_text if i == OLD_VALUE else labels.get(i, i),
                                 placeholder=t("ref.gender_ph"), key=key, help=help_text, disabled=disabled)
    return choice or ""


def nationality_select(prefix: str, d: dict[str, str], label: str, container) -> tuple[str, str]:
    """Nationality from the DHIS2 option list. Returns (name, code)."""
    opts, live = nationality_options()
    names = {o["code"]: o["name"] for o in opts}
    stored = d["nationality_code"] or next((c for c, n in names.items() if n.lower() == d["nationality"].lower()), "")
    code = coded_select(container, label, list(names.items()), stored, d["nationality"], f"{prefix}_nat",
                        t("ref.nationality_help") if live else t("ref.nationality_offline"))
    if code == OLD_VALUE:
        return d["nationality"], d["nationality_code"]
    return (names[code], code) if code else ("", "")


def address_select(prefix: str, d: dict[str, str]) -> dict[str, str]:
    """Province › district › village from the DHIS2 lists; each list shows only the units of the one above.

    Returns {province, province_id, district, district_id, village, village_id} (names in Lao, as in DHIS2).
    """
    with st.spinner(t("ref.address_loading")):
        tree, live = address_tree()
    help_text = t("ref.address_help") if live else t("ref.address_offline")
    out, parent, cols = {}, None, st.columns(3)
    for level, col in zip(LEVELS, cols):
        units = tree[level + "s"] if level == "province" else [u for u in tree[level + "s"] if u.get("parent") == parent]
        items = [(u["id"], unit_name(u)) for u in units]
        if level == "village":
            items.sort(key=lambda it: it[1])
        key = f"{prefix}_{level}" + (f"_{parent}" if parent else "")   # new list -> new widget when the parent changes
        stored_id = d[f"{level}_id"]
        stored_text = d[level] if not stored_id else ""
        choice = coded_select(col, t(f"ref.{level}"), items, stored_id, stored_text, key, help_text,
                              disabled=level != "province" and not parent and not stored_text)
        if choice == OLD_VALUE:
            out[level], out[f"{level}_id"], parent = d[level], "", None
        elif choice:
            u = next(x for x in units if x["id"] == choice)
            out[level], out[f"{level}_id"], parent = u.get("lo") or u["en"], choice, choice
        else:
            out[level], out[f"{level}_id"], parent = "", "", None
    return out


def person_form(prefix: str, face: dict) -> dict[str, str]:
    """Personal details of a person (all optional). Returns {field: text} for reg.PERSON_FIELDS.

    Widget values live in st.session_state[prefix + '_<field>'] (clear_form(prefix) empties the form).
    """
    d = reg.person_details(face)
    opt = f" ({t('meta.optional')})"
    c1, c2 = st.columns(2)
    first = c1.text_input(t("ref.first_name") + opt, value=d["first_name"], key=f"{prefix}_first", max_chars=60)
    last = c2.text_input(t("ref.last_name") + opt, value=d["last_name"], key=f"{prefix}_last", max_chars=60)
    c1, c2, c3 = st.columns(3)
    try:
        born = date.fromisoformat(d["birth_date"]) if d["birth_date"] else None
    except ValueError:
        born = None
    birth = c1.date_input(t("ref.birth_date") + opt, value=born, min_value=date(1900, 1, 1), max_value=date.today(),
                          format="DD/MM/YYYY", key=f"{prefix}_birth")
    gender = c2.selectbox(t("ref.gender") + opt, GENDERS, format_func=lambda g: t(f"ref.gender.{g}"),
                          index=GENDERS.index(d["gender"]) if d["gender"] in GENDERS else None,
                          placeholder=t("ref.gender_ph"), key=f"{prefix}_gender")
    nationality, nationality_code = nationality_select(prefix, d, t("ref.nationality") + opt, c3)
    st.markdown(f"**{t('ref.address')}** ({t('meta.optional')})")
    address = address_select(prefix, d)
    out = {"first_name": first, "last_name": last, "birth_date": birth.isoformat() if birth else "",
           "gender": gender or "", **address, "nationality": nationality, "nationality_code": nationality_code}
    return {k: str(v or "").strip() for k, v in out.items()}


def village_point(village_id: str) -> tuple[float, float] | None:
    """(lat, lng) of a DHIS2 village, or None (no village chosen / DHIS2 has no coordinate for it)."""
    u = address_index().get(village_id or "")
    return (float(u["lat"]), float(u["lng"])) if u and u.get("lat") is not None else None


def village_location(details: dict[str, str], key: str, keep: tuple | None = None,
                     map_height: int = 240) -> tuple[float | None, float | None]:
    """Location set automatically from the chosen village (it cannot be picked on the map by hand).

    No village chosen -> `keep` (the location saved earlier, when editing) or no location.
    Shows the coordinates and a read-only map; returns (lat, lng) or (None, None).
    """
    st.markdown(f"**{t('meta.location')}** ({t('ref.loc_auto')})")
    if details["village_id"]:
        loc = village_point(details["village_id"])
        note = None if loc else t("ref.loc_village_none", v=details["village"])
    else:
        loc = keep if keep and keep[0] is not None and keep[1] is not None else None
        note = t("ref.loc_kept") if loc else t("ref.loc_choose_village")
    if loc:
        st.markdown(f":material/location_on: `{loc[0]:.5f}, {loc[1]:.5f}`")
    if note:
        st.caption(note)
    if loc:
        map_markers([{"lat": loc[0], "lng": loc[1], "color": "#B8892B", "tip": details["village"] or ""}],
                    key=f"{key}_{loc[0]}_{loc[1]}", height=map_height)   # new key -> map re-centres on the village
    return loc if loc else (None, None)


def address_text(d: dict[str, str]) -> str:
    """'Village X, District Y, Province Z' in the current language (only the parts that are set), or '–'."""
    index = address_index()
    parts = []
    for level in reversed(LEVELS):
        u = index.get(d[f"{level}_id"])
        name = unit_name(u) if u else d[level]
        if name:
            parts.append(f"{t(f'ref.{level}')} {name}")
    return ", ".join(parts) or "–"


def fmt_birth(iso: str, today: date | None = None) -> str:
    """'1990-04-13' -> '13/04/1990 (36 years)' ('' if empty or invalid)."""
    try:
        born = date.fromisoformat(iso)
    except (TypeError, ValueError):
        return ""
    today = today or date.today()
    age = today.year - born.year - ((today.month, today.day) < (born.month, born.day))
    return f"{born.strftime('%d/%m/%Y')} ({t('person.age', n=age)})"


def person_facts(face: dict) -> list[tuple[str, str]]:
    """(label, safe HTML value) rows of everything known about a registered person; empty fields are left out."""
    d = reg.person_details(face)
    photos = len(reg.photos_of(face))
    has_loc = face.get("lat") is not None and face.get("lng") is not None
    rows = [
        (t("ref.person_name"), face.get("name") or ""),
        (t("ref.face_id"), face.get("face_id") or ""),
        (t("ref.birth_date"), fmt_birth(d["birth_date"])),
        (t("ref.gender"), t(f"ref.gender.{d['gender']}") if d["gender"] in GENDERS else ""),
        (t("ref.nationality"), d["nationality"]),
        (t("ref.address"), "" if address_text(d) == "–" else address_text(d)),
        (t("col.location"), f"{float(face['lat']):.5f}, {float(face['lng']):.5f}" if has_loc else ""),
        (t("ref.f.photos"), str(photos) if photos else ""),
    ]
    return [(k, tiles.esc(v)) for k, v in rows if v]


# ---------------------------------------------------------------- CSV export: who was searched, on every row
def searched_face(target: dict, faces: dict[str, dict]) -> dict | None:
    """The Reference Face record of the person a search was for (current values from the registry).

    target = summary["target"] saved with the search. Person deleted since -> {face_id, name} as the search
    saved them; the search used an unregistered photo -> None.
    """
    face_id = str((target or {}).get("face_id") or "")
    if not face_id:
        return None
    return faces.get(face_id) or {"face_id": face_id, "name": target.get("name", "")}


def export_columns(face: dict | None) -> dict[str, str]:
    """{column title: plain text} of a registered person for a CSV export, in the current language.

    Every column is always there ('' when unknown, all '' for an unregistered photo), so files of
    different searches have the same columns.
    """
    d = reg.person_details(face or {})
    index = address_index()
    born = ""
    try:
        born = date.fromisoformat(d["birth_date"]).strftime("%d/%m/%Y") if d["birth_date"] else ""
    except ValueError:
        pass
    cols = {
        t("ref.face_id"): str((face or {}).get("face_id") or ""),
        t("ref.person_name"): str((face or {}).get("name") or ""),
        t("ref.first_name"): d["first_name"], t("ref.last_name"): d["last_name"],
        t("ref.birth_date"): born,
        t("ref.gender"): t(f"ref.gender.{d['gender']}") if d["gender"] in GENDERS else "",
        t("ref.nationality"): d["nationality"],
    }
    for level in LEVELS:
        u = index.get(d[f"{level}_id"])
        cols[t(f"ref.{level}")] = unit_name(u) if u else d[level]
    return cols


def with_person_columns(table: pd.DataFrame, cols: dict[str, str]) -> pd.DataFrame:
    """A copy of `table` with the person's columns first, the same values on every row."""
    out = table.copy()
    for i, (name, value) in enumerate(cols.items()):
        out.insert(i, name, [value] * len(out))
    return out


def export_file_name(stem: str, face_id: str) -> str:
    """'face_search_results_F-0003.csv' ('face_search_results.csv' for an unregistered photo)."""
    return f"{stem}_{storage.safe_filename(face_id)}.csv" if face_id else f"{stem}.csv"
