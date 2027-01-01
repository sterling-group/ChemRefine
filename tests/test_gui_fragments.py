"""Exercise fragment substitution with real valence, stereo and conformer operations."""

from __future__ import annotations

import math

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import rdForceFieldHelpers as ff

from chemrefine.gui import fragments
from chemrefine.gui.app import create_app

_SITE = "http://127.0.0.1:8457"
_HEADERS = {"Origin": _SITE, "X-ChemRefine-Token": "desktop"}
_LIBRARY = "/api/fragments/library"
_PREVIEW = "/api/fragments/preview"
_C = {"symbols": ["C"], "positions": [[0, 0, 0]], "bonds": []}


def _client(enabled=True):
    return create_app(token="desktop", desktop=enabled).test_client()


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CHEMREFINE_HOME", str(tmp_path))
    return _client()


def _post(client, route, body, status=200):
    r = client.post(route, json=body, base_url=_SITE, headers=_HEADERS)
    assert r.status_code == status, r.text[:200]
    assert r.cache_control.no_store and "PRIVATE" not in r.text
    return r.get_json()


def _attach(client, graph, fragment="methyl", site=0, status=200, **extra):
    return _post(client, _PREVIEW, dict(graph=graph, site=site, fragment=fragment, **extra), status)


def _structure(client, text):
    return _post(client, "/api/sketch/import", {"format": "smiles", "text": text})["graph"]


def test_desktop_route_gates(client):
    _post(_client(False), _LIBRARY, {}, 400)
    cases: list[tuple[int, dict]] = [
        (401, {"headers": {}}),
        (400, {"headers": dict(_HEADERS, Origin="https://other.example")}),
        (400, {"environ_overrides": {"REMOTE_ADDR": "10.2.3.4"}}),
        (400, {"base_url": "http://localhost:8457"}),
        (400, {"content_type": "text/plain"}),
        (400, {"query_string": {"x": "y"}}),
        (400, {"data": b" " * (256 * 1024 + 1)}),
        (400, {"data": b'{"site":0,"site":1}'}),
    ]
    for route in (_LIBRARY, _PREVIEW):
        for status, extra in cases:
            params = {
                "headers": _HEADERS,
                "base_url": _SITE,
                "data": b"{}",
                "content_type": "application/json",
            }
            r = client.post(route, **(params | extra))
            assert r.status_code == status
    _post(client, _LIBRARY, {"filename": "PRIVATE"}, 400)


def test_library_groups_attach_to_benzene_with_frozen_parent(client):
    groups = _post(client, _LIBRARY, {})["fragments"]
    assert len(groups) == len({group["id"] for group in groups}) >= 25
    required = {
        "phenyl": "C12H10",
        "amine": "C6H7N",
        "nitro": "C6H5NO2",
        "methyl": "C7H8",
        "hydroxyl": "C6H6O",
        "carboxyl": "C7H6O2",
        "trifluoromethyl": "C7H5F3",
        "tert-butyl": "C10H14",
    }
    parent = _structure(client, "c1ccccc1")
    for g in groups:
        assert all(g[k] for k in ("id", "name", "category", "formula", "smiles"))
        result = _attach(client, parent, g["id"])
        assert result["valid"] and result["approval"] and not result["implicit_h"]
        if g["id"] in required:
            assert result["formula"] == required.pop(g["id"])
        targeted = Chem.MolFromSmiles(g["smiles"].replace("*", "c1ccccc1"))
        assert Chem.MolToSmiles(targeted) == result["smiles"]
        product, meta = result["graph"], result["placement"]
        assert meta["removed"] >= 6 and meta["mapping"][meta["removed"]] is None
        assert meta["added"] == list(range(11, len(product["symbols"])))
        assert meta["site"] == 0 and meta["anchor"] in meta["added"]
        assert [meta["site"], meta["anchor"], 1] in product["bonds"]
        for i, j in enumerate(meta["mapping"]):
            if j is not None:
                assert product["positions"][j] == parent["positions"][i]
                assert product["symbols"][j] == parent["symbols"][i]
        vector = np.subtract(product["positions"][meta["anchor"]], parent["positions"][0])
        expected = np.subtract(parent["positions"][meta["removed"]], parent["positions"][0])
        np.testing.assert_allclose(
            vector / meta["length"], expected / np.linalg.norm(expected), atol=1e-10
        )
        assert 1 < math.hypot(*vector) < 2.4
    assert not required


def test_explicit_site_rotates_as_one_body(client):
    graph = _structure(client, "[H]C(F)(Cl)Br")
    result = _attach(client, graph, "phenyl")
    p = result["placement"]
    assert p["removed"] == 0 and p["site"] == 0 and p["mapping"][:3] == [None, 0, 1]
    assert p["alternatives"] == 24
    assert _attach(client, graph, "phenyl") == result
    rotated = _attach(client, graph, "phenyl", angle=90)
    a = np.array(result["graph"]["positions"])
    b = np.array(rotated["graph"]["positions"])
    np.testing.assert_allclose(a[: p["anchor"] + 1], b[: p["anchor"] + 1], atol=1e-9)
    aa, bb = a[p["added"]], b[p["added"]]
    assert not np.allclose(aa, bb)
    np.testing.assert_allclose(
        np.linalg.norm(aa[:, None] - aa, axis=2),
        np.linalg.norm(bb[:, None] - bb, axis=2),
        atol=1e-9,
    )
    assert "@" in result["smiles"] and result["smiles"] == rotated["smiles"]
    _post(
        client,
        "/api/sketch/export",
        {"graph": rotated["graph"], "approval": result["approval"], "confirm": True, "folder": "~"},
        400,
    )


def test_implicit_sites_and_labels(client):
    state = _attach(client, _C, "hydroxyl")
    assert state["formula"] == "CH4O" and state["implicit_h"] == 3
    assert state["placement"]["alternatives"] == 96 and state["placement"]["removed"] is None
    parent = _structure(client, "[NH4+]")
    implicit = _post(client, "/api/sketch/edit", {"graph": parent, "action": "remove-h"})["graph"]
    assert _attach(client, implicit)["smiles"] == "C[NH3+]"
    labelled = _structure(client, "[2H][O:7][H]")
    _attach(client, labelled, site=0, status=400)
    product = _attach(client, labelled, site=1)
    assert product["placement"]["removed"] == 2 and product["graph"]["isotopes"][0] == 2
    assert ":7" in product["smiles"]
    followup = _post(client, "/api/sketch/edit", {"graph": product["graph"], "action": "inspect"})
    assert followup["approval"] == product["approval"]


def test_explicit_sterics_and_twist(client):
    # Two nonbonded helium markers crowd only the right and upper hydrogen sites.
    host = {
        "symbols": ["C", "H", "H", "He", "He"],
        "positions": [[0, 0, 0], [1.08, 0, 0], [0, 1.08, 0], [2.3, 0, 0], [0, 2.4, 0]],
        "bonds": [[0, 1, 1], [0, 2, 1]],
    }
    forced = _attach(client, host, "fluoro", site=1)
    automatic = _attach(client, host, "fluoro")
    assert forced["placement"]["clashes"] and "Short contacts" in " ".join(forced["warnings"])
    assert forced["placement"]["removed"] == 1
    assert automatic["placement"]["clashes"] == 0 and automatic["placement"]["removed"] is None
    assert forced["placement"]["closest"] < automatic["placement"]["closest"]
    assert automatic["placement"]["alternatives"] == 4


def test_linear_axis_no_out_of_plane_reference(client):
    linear = {
        "symbols": ["N", "C", "H"],
        "positions": [[-1.16, 0, 0], [0, 0, 0], [1.06, 0, 0]],
        "bonds": [[0, 1, 3], [1, 2, 1]],
    }
    data = _attach(client, linear, "fluoro", site=2)
    meta = data["placement"]
    assert meta["alternatives"] == 1 and meta["closest"] is None
    assert data["graph"]["positions"][2] == pytest.approx([meta["length"], 0, 0])
    assert data["smiles"] == "N#CF"


@pytest.mark.parametrize(
    "text", ["*OC", "[*:1]C(=O)N", "F[C@H](*)Cl", "*C/C=C/F", "*C/C=C\\F", "*c1ccccc1"]
)
def test_custom_attachments(client, text):
    result = _attach(client, _C, "custom", smiles=text)
    expected = Chem.MolFromSmiles(text.replace("[*:1]", "*").replace("*", "C"))
    assert result["smiles"] == Chem.MolToSmiles(expected)
    assert result["valid"] and result["approval"]


@pytest.mark.parametrize(
    "text",
    [
        "*",
        "C",
        "*C*",
        "C*C",
        "*=O",
        "*C.C",
        "*C LABEL",
        "*N|a|",
        "*C1",
        "*C~C",
        "*N->[Cu]",
        "*C[CH2]",
        "*[CH3:2]",
        "*" + 24 * "C",
        "*" + 160 * "C",
        "*PRIVATE",
    ],
)
def test_invalid_custom_group(client, text):
    _attach(client, _C, "custom", smiles=text, status=400)


def test_unsupported_requests_and_hosts(client):
    _attach(client, _C, "missing", status=400)
    _attach(client, _C, smiles="*O", status=400)
    for extra in (
        {"site": 2},
        {"site": True},
        {"filename": "PRIVATE"},
        {"angle": 361},
        {"angle": float("inf")},
    ):
        _attach(client, _C, status=400, **extra)
    _attach(client, dict(_C, connectivity="none"), status=400)
    _attach(client, dict(_C, symbols=["H"]), status=400)
    _attach(client, dict(_C, symbols=["Xe"]), status=400)
    _attach(client, _structure(client, "C(F)(F)(F)F"), status=400)
    _attach(
        client,
        {"symbols": ["C", "C"], "positions": [[0, 0, 0], [1, 0, 0]], "bonds": [[0, 1, 1.5]]},
        status=400,
    )
    _attach(
        client,
        {"symbols": ["C", "H"], "positions": [[0, 0, 0], [0.1, 0, 0]], "bonds": [[0, 1, 1]]},
        status=400,
    )
    large = {"symbols": ["C"] * 256, "positions": [[3 * i, 0, 0] for i in range(256)], "bonds": []}
    _attach(client, large, status=400)


def test_unavailable_parameters_and_invalid_coordinates(client, monkeypatch):
    monkeypatch.setattr(ff, "UFFHasAllMoleculeParams", lambda *a: False)
    monkeypatch.setattr(ff, "GetUFFBondStretchParams", lambda *a: None)
    state = _attach(client, _C, "methyl")
    expected = 2 * Chem.GetPeriodicTable().GetRcovalent(6)
    assert state["placement"]["length"] == pytest.approx(expected)
    monkeypatch.setattr(fragments, "_metrics", lambda *a: (math.nan, 0, None))
    _attach(client, _C, status=400)
