"""Option lists from a DHIS2 server (e.g. the "Countries" option set used for a person's nationality).

The server address, login and option set ID are in .streamlit/secrets.toml:

    [dhis2]
    url = "https://dhis2.asia/chilao"
    username = "..."
    password = "..."
    nationality_option_set = "Zd0Zy8VfMls"

When the server cannot be reached (no internet, wrong login) the copy saved in assets/dhis2/ is used,
so the form still works offline. Address lists (province › district › village) come from three
organisation unit groups (province_group, district_group, village_group in the same [dhis2] section).
"""
from __future__ import annotations

import base64
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SNAPSHOT_DIR = ROOT / "assets" / "dhis2"
NATIONALITY_SNAPSHOT = SNAPSHOT_DIR / "nationality_options.json"
TIMEOUT_S = 10


def fetch_option_set(url: str, username: str, password: str, option_set_id: str,
                     timeout: float = TIMEOUT_S) -> list[dict]:
    """Options of one DHIS2 option set, in DHIS2 order: [{code, name, id, sortOrder}, ...].

    Raises OSError / ValueError when the server cannot be reached or answers with something unexpected.
    """
    query = urllib.parse.urlencode({"fields": "id,name,options[id,code,name,sortOrder]"})
    api = f"{url.rstrip('/')}/api/optionSets/{urllib.parse.quote(option_set_id)}.json?{query}"
    token = base64.b64encode(f"{username}:{password}".encode("utf-8")).decode("ascii")
    req = urllib.request.Request(api, headers={"Authorization": f"Basic {token}", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return clean_options(data.get("options"))


def clean_options(options) -> list[dict]:
    """Keep options that have a code and a name, sorted by DHIS2's sortOrder."""
    if not isinstance(options, list):
        raise ValueError("no options")
    out = [{"code": str(o["code"]).strip(), "name": str(o["name"]).strip(), "id": str(o.get("id", "")),
            "sortOrder": int(o.get("sortOrder") or 0)}
           for o in options if isinstance(o, dict) and o.get("code") and o.get("name")]
    if not out:
        raise ValueError("no options")
    return sorted(out, key=lambda o: o["sortOrder"])


def load_snapshot(path: Path = NATIONALITY_SNAPSHOT) -> list[dict]:
    """The saved copy of the option list ([] if missing or broken)."""
    try:
        return clean_options(json.loads(Path(path).read_text(encoding="utf-8")).get("options"))
    except (OSError, ValueError, json.JSONDecodeError, KeyError, TypeError):
        return []


def first(options: list[dict], code: str) -> list[dict]:
    """Move the option with this code to the top (e.g. Laos for a Lao app), keep the rest in order."""
    top = [o for o in options if o["code"] == code]
    return top + [o for o in options if o["code"] != code]


# ---------------------------------------------------------------- address: province › district › village
# Organisation unit groups on the DHIS2 server (see .streamlit/secrets.toml [dhis2]):
#   province_group = "jblbYwuvO33" (PHO: Provinces), district_group = "Zh1inFu0Z2O" (DHO: Districts),
#   village_group = "dGSmKUusVZG" (Villages). A village belongs to the district that appears in its path.
ADDRESS_SNAPSHOT = SNAPSHOT_DIR / "address.json"
_NUM_PREFIX = re.compile(r"^\d+\s+")
_VILLAGE_PREFIX = re.compile(r"^(ບ\.|ບ້ານ|B\.|Ban)\s*", re.IGNORECASE)   # the field label already says "village"


def _get(url: str, username: str, password: str, path: str, params: dict, timeout: float) -> dict:
    query = urllib.parse.urlencode(params, doseq=True)
    token = base64.b64encode(f"{username}:{password}".encode("utf-8")).decode("ascii")
    req = urllib.request.Request(f"{url.rstrip('/')}/api/{path}?{query}",
                                 headers={"Authorization": f"Basic {token}", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_group_units(url: str, username: str, password: str, group_id: str, timeout: float = 60,
                      geometry: bool = False) -> list[dict]:
    """All organisation units of one group: [{id, code, name, shortName, path, translations[, geometry]}, ...].

    geometry=True also downloads the GeoJSON geometry (villages: a Point [lng, lat]).
    """
    fields = "id,code,name,shortName,path,translations[locale,property,value]" + (",geometry" if geometry else "")
    data = _get(url, username, password, "organisationUnits.json",
                {"filter": f"organisationUnitGroups.id:eq:{group_id}", "paging": "false", "fields": fields}, timeout)
    units = data.get("organisationUnits")
    if not isinstance(units, list):
        raise ValueError("no organisation units")
    return units


def _names(unit: dict) -> tuple[str, str]:
    """(English name, Lao name) without the number prefix ('01 Vientiane Capital' -> 'Vientiane Capital')."""
    tr = {(t.get("locale"), t.get("property")): str(t.get("value") or "").strip()
          for t in unit.get("translations") or [] if isinstance(t, dict)}
    en = unit.get("shortName") or unit.get("name") or ""
    lo = tr.get(("lo", "SHORT_NAME")) or tr.get(("lo", "NAME")) or en
    return _NUM_PREFIX.sub("", str(en).strip()), _NUM_PREFIX.sub("", lo)


def point(unit: dict) -> tuple[float, float] | None:
    """(lat, lng) of a unit whose DHIS2 geometry is a Point (GeoJSON order is [lng, lat]), else None."""
    g = unit.get("geometry") or {}
    try:
        lng, lat = (float(v) for v in g["coordinates"][:2])
    except (KeyError, TypeError, ValueError):
        return None
    if g.get("type") != "Point" or not (-90 <= lat <= 90 and -180 <= lng <= 180):
        return None
    return round(lat, 6), round(lng, 6)


def build_address(provinces: list[dict], districts: list[dict], villages: list[dict]) -> dict:
    """Province › district › village lists, linked by id; units that do not fit the tree are left out.

    {"provinces": [{id, code, en, lo}], "districts": [{id, code, en, lo, parent}],
     "villages": [{id, code, en, lo, parent[, lat, lng]}]}   (lat/lng only when DHIS2 has a point)
    """
    def item(u: dict, parent: str | None = None, village: bool = False) -> dict:
        en, lo = _names(u)
        if village:
            en, lo = _VILLAGE_PREFIX.sub("", en) or en, _VILLAGE_PREFIX.sub("", lo) or lo
        d = {"id": u["id"], "code": str(u.get("code") or ""), "en": en, "lo": lo}
        if village and (pt := point(u)):
            d["lat"], d["lng"] = pt
        if parent:
            d["parent"] = parent
        return d

    def path_ids(u: dict) -> list[str]:
        return [p for p in str(u.get("path") or "").split("/") if p]

    prov = {u["id"]: item(u) for u in provinces if u.get("id")}
    dist = {}
    for u in districts:
        parent = next((p for p in reversed(path_ids(u)[:-1]) if p in prov), None)
        if u.get("id") and parent:
            dist[u["id"]] = item(u, parent)
    vill = []
    for u in villages:
        parent = next((p for p in reversed(path_ids(u)[:-1]) if p in dist), None)
        if u.get("id") and parent:
            vill.append(item(u, parent, village=True))
    by_name = lambda d: (d["en"].lower(), d["id"])       # noqa: E731
    return {"provinces": sorted(prov.values(), key=lambda d: d["code"] or d["en"]),
            "districts": sorted(dist.values(), key=lambda d: d["code"] or d["en"]),
            "villages": sorted(vill, key=by_name)}


def fetch_address(url: str, username: str, password: str, province_group: str, district_group: str,
                  village_group: str, timeout: float = 60) -> dict:
    """Download the three groups and build the address tree (about 5 s for ~8 400 villages)."""
    groups = [fetch_group_units(url, username, password, g, timeout, geometry=g == village_group)
              for g in (province_group, district_group, village_group)]
    tree = build_address(*groups)
    if not tree["provinces"] or not tree["districts"]:
        raise ValueError("empty address tree")
    return tree


def load_address_snapshot(path: Path = ADDRESS_SNAPSHOT) -> dict:
    """The saved copy of the address tree (empty lists if missing or broken)."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return {k: list(data[k]) for k in ("provinces", "districts", "villages")}
    except (OSError, ValueError, KeyError, TypeError):
        return {"provinces": [], "districts": [], "villages": []}
