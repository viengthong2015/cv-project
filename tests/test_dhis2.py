"""Tests for core/dhis2.py (DHIS2 option lists, saved copy for offline use)."""
from __future__ import annotations

import pytest

from core import dhis2


def test_clean_options_sorts_and_drops_incomplete():
    opts = dhis2.clean_options([{"code": "CN", "name": "China", "sortOrder": 2},
                                {"code": "TH", "name": "Thailand", "sortOrder": 1},
                                {"code": "", "name": "No code"}, {"name": "x"}])
    assert [o["code"] for o in opts] == ["TH", "CN"]


def test_clean_options_rejects_empty():
    with pytest.raises(ValueError):
        dhis2.clean_options([])


def test_first_moves_one_code_to_top():
    opts = [{"code": c, "name": c} for c in ("TH", "CN", "LA", "VN")]
    assert [o["code"] for o in dhis2.first(opts, "LA")] == ["LA", "TH", "CN", "VN"]


def test_saved_nationality_list_has_laos():
    opts = dhis2.load_snapshot()
    assert len(opts) > 200
    assert {"code": "LA", "name": "Laos"}.items() <= next(o for o in opts if o["code"] == "LA").items()


def test_fetch_failure_raises_oserror():
    with pytest.raises(OSError):
        dhis2.fetch_option_set("http://127.0.0.1:9", "u", "p", "x", timeout=2)


def _unit(uid, name, path, lo=None):
    tr = [{"locale": "lo", "property": "NAME", "value": lo}] if lo else []
    return {"id": uid, "code": uid.upper(), "name": name, "path": path, "translations": tr}


def test_build_address_links_levels_and_cleans_names():
    provs = [_unit("p1", "01 Vientiane Capital", "/la/p1", "01 ນະຄອນຫຼວງ ວຽງຈັນ")]
    dists = [_unit("d1", "0101 Chanthabouli", "/la/p1/d1", "0101 ຈັນທະບູລີ"),
             _unit("dx", "Orphan", "/other/dx")]
    vills = [_unit("v1", "B. Sisaket", "/la/p1/d1/hc/v1", "ບ. ສີສະເກດ"),     # below a health centre
             _unit("vx", "B. Lost", "/la/p1/v_no_district")]
    tree = dhis2.build_address(provs, dists, vills)
    assert tree["provinces"] == [{"id": "p1", "code": "P1", "en": "Vientiane Capital", "lo": "ນະຄອນຫຼວງ ວຽງຈັນ"}]
    assert [(d["id"], d["parent"], d["lo"]) for d in tree["districts"]] == [("d1", "p1", "ຈັນທະບູລີ")]
    assert [(v["id"], v["parent"], v["en"], v["lo"]) for v in tree["villages"]] == [("v1", "d1", "Sisaket", "ສີສະເກດ")]


def test_saved_address_tree_is_complete():
    tree = dhis2.load_address_snapshot()
    assert len(tree["provinces"]) == 18
    dist_ids = {d["id"] for d in tree["districts"]}
    assert len(tree["villages"]) > 8000 and all(v["parent"] in dist_ids for v in tree["villages"])


def test_village_point_is_lat_lng():
    v = _unit("v1", "B. Sisaket", "/la/p1/d1/v1")
    v["geometry"] = {"type": "Point", "coordinates": [102.6123456789, 17.9612345678]}
    tree = dhis2.build_address([_unit("p1", "P", "/la/p1")], [_unit("d1", "D", "/la/p1/d1")], [v])
    assert (tree["villages"][0]["lat"], tree["villages"][0]["lng"]) == (17.961235, 102.612346)
    assert dhis2.point({"geometry": {"type": "Polygon", "coordinates": [[[1, 2]]]}}) is None
    assert dhis2.point({}) is None


def test_saved_villages_mostly_have_coordinates():
    vills = dhis2.load_address_snapshot()["villages"]
    assert sum("lat" in v for v in vills) > 0.9 * len(vills)
