"""Signed local catalyst screens, raw numerical exports and builder handoffs."""

import csv
import json
from pathlib import Path

import pytest

from chemrefine.gui.app import create_app

_SITE = "http://127.0.0.1:8457"
_HEADERS = {"Origin": _SITE, "X-ChemRefine-Token": "local"}
_PRE = "/api/screening/preview"
_SAVE = "/api/screening/export"
_CAT = "/api/catalyst/preview"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CHEMREFINE_HOME", str(tmp_path))
    return create_app(token="local", desktop=True).test_client()


def _post(client, url, data, status=200):
    response = client.post(url, json=data, base_url=_SITE, headers=_HEADERS)
    assert response.status_code == status, response.text[:300]
    assert response.cache_control.no_store
    return response.get_json()


def _plan(client, name="palladium"):
    template = _post(client, _CAT, {"action": "example", "example": name})
    return {"graph": template["graph"], "layout": template["layout"], "grid": 48}


def test_signed_screen_export_and_reinspection(tmp_path, client):
    plan = _plan(client)
    plan.update(metals=["Pd", "Pt"], site=0, ligands=["keep", "dmpe"], spins=[1, 2, 3], mask=0)
    data = _post(client, _PRE, plan)
    assert len(data["models"]) == 4
    assert len(data["rows"]) == 12
    assert data["rows"][1]["error"]
    assert data["rows"][0]["populations"] == [2, 2, 2, 2, 0]
    assert data["rows"][2]["populations"] == [2, 2, 2, 1, 1]
    model = data["models"][0]
    assert model["values"]["ledger"] == {
        "charge": 0,
        "ligands": -2,
        "other_metals": 0,
        "oxidation": 2,
        "d": 8,
        "donation": 8,
        "count": 16,
        "warnings": [],
    }
    assert len(model["values"]["cones"]) == 2
    assert len(model["values"]["bites"]) == 1
    assert model["values"]["steric"]["percent"] == pytest.approx(
        data["models"][2]["values"]["steric"]["percent"]
    )
    variant = data["models"][3]
    assert variant["graph"]["symbols"][0] == "Pt"
    assert variant["fit"] and len(variant["fit"]["sites"]) == 2
    preview = _post(
        client,
        _CAT,
        {
            "action": "inspect",
            "graph": {**variant["graph"], "multiplicity": 3},
            "layout": variant["layout"],
        },
    )
    assert preview["coordination_approval"] and preview["graph"]["multiplicity"] == 3
    req = {
        "plan": plan,
        "approval": data["approval"],
        "folder": str(tmp_path),
        "selected": 11,
        "confirm": True,
    }
    for bad in (
        {"selected": 1},
        {"selected": 20},
        {"confirm": False},
        {"confirm": 1},
        {"path": "/foo"},
        {"plan": {**plan, "radius": 3.7}},
        {"plan": {**plan, "site": 2}},
    ):
        _post(client, _SAVE, {**req, **bad}, 400)
    assert not list(tmp_path.glob("ChemRefine-screening-*"))
    dest = Path(_post(client, _SAVE, req)["path"])
    out = json.loads((dest / "screening.json").read_bytes())
    assert out["selected"] == 11 and len(out["rows"]) == 12 and "hints" not in out["plan"]["graph"]
    assert out["models"][3]["values"]["steric"] == variant["values"]["steric"]
    assert (dest / "screening.svg").read_text().find("Occupied chord") > 0
    assert (dest / "screening.pdf").read_bytes().startswith(b"%PDF")
    assert (dest / "screening.png").read_bytes().startswith(b"\x89PNG")
    field_svg = (dest / "screening.field.svg").read_text()
    assert "Relative level / e\u03c3" in field_svg and "No physical gap" in field_svg
    assert (dest / "screening.field.pdf").read_bytes().startswith(b"%PDF")
    assert (dest / "screening.field.png").read_bytes().startswith(b"\x89PNG")
    with (dest / "screening.field.csv").open() as reader:
        levels = list(csv.DictReader(reader))
        assert sum(int(v["degeneracy"]) for v in levels) == 5
        assert sum(int(v["electrons_if_d_only"]) for v in levels) == 8
        assert sum(
            int(v["degeneracy"]) * float(v["relative_e_sigma"]) for v in levels
        ) == pytest.approx(0)
    xyz = (dest / "screening.xyz").read_text().splitlines()
    assert int(xyz[0]) == len(variant["graph"]["symbols"])
    assert xyz[2].split()[0] == "Pt" and "multiplicity=3" in xyz[1]
    with (dest / "screening.csv").open() as reader:
        rows = list(csv.DictReader(reader))
        assert (
            len(rows) == 12 and rows[1]["status"] == "invalid" and rows[-1]["multiplicity"] == "3"
        )
    with (dest / "screening.map.csv").open() as reader:
        rows = list(csv.DictReader(reader))
        assert len(rows) == sum(
            v is not None for row in variant["values"]["steric"]["map"] for v in row
        )


def test_carbon_substitution_and_scope_checks(client):
    plan = _plan(client, "ruthenium")
    h = plan["graph"]["symbols"].index("H")
    plan.update(hydrogen=h, groups=["keep", "F", "Br", "Me", "CF3", "CN"])
    data = _post(client, _PRE, plan)
    assert not any(row["error"] for row in data["rows"])
    models = data["models"]
    assert [m["graph"]["symbols"][h] for m in models] == ["H", "F", "Br", "C", "C", "C"]
    assert models[4]["graph"]["symbols"][-3:] == ["F"] * 3
    assert models[5]["graph"]["symbols"][-1] == "N"
    assert any(order == 3 for _, _, order in models[5]["graph"]["bonds"])
    for bad in (
        {"hydrogen": 0},
        {"groups": ["bad"]},
        {"ligands": ["bpy"], "site": 0},
        {"ligands": ["py"], "site": 0},
        {"spins": [3, 3]},
        {"metals": ["Os", "Ru", "Pd"]},
        {"oxidation": 12},
        {"grid": 100},
        {"metals": ["N"]},
        {"axis": 7},
    ):
        _post(client, _PRE, {**plan, **bad}, 400)


@pytest.mark.parametrize("example", ["paddlewheel", "ferrocene"])
def test_no_one_center_field_for_faces_or_clusters(client, example):
    data = _post(client, _PRE, _plan(client, example))
    v = data["models"][0]["values"]
    assert v["field"] is None and v["warnings"]
    assert v["ledger"]["count"] == (18 if example == "ferrocene" else None)
    assert 0 < v["steric"]["percent"] < 100


@pytest.mark.parametrize("route", [_PRE, _SAVE])
def test_gate(client, route):
    _post(create_app(token="local").test_client(), route, {}, 400)
    assert client.post(route, json={}, base_url=_SITE).status_code == 401
    assert (
        client.post(
            route,
            json={},
            headers=_HEADERS,
            base_url=_SITE,
            environ_overrides={"REMOTE_ADDR": "192.0.2.8"},
        ).status_code
        == 400
    )
    _post(client, route + "?args=x", {}, 400)
