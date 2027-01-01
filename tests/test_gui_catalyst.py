"""Exercise the desktop catalyst workflow through the same authenticated requests as the UI."""

from __future__ import annotations

import csv
import json
import math
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ase.data import atomic_numbers

from chemrefine import portable_files
from chemrefine.errors import ConfigError
from chemrefine.gui import catalyst
from chemrefine.gui.app import create_app

_SITE = "http://127.0.0.1:8457"
_HEADERS = {"Origin": _SITE, "X-ChemRefine-Token": "desktop"}
_PREVIEW = "/api/catalyst/preview"
# Deliberately noncanonical order: neither the metal nor the first donor is atom zero.
_IMPORTED: dict[str, Any] = {
    "symbols": ["Cl", "Pd", "Cl"],
    "charges": [-1, 2, -1],
    "isotopes": [37, 0, 0],
    "positions": [[1.0, 2.0, 5.3], [1.0, 2.0, 3.0], [1.0, 4.4, 3.0]],
    "bonds": [],
    "dative": [[2, 1], [0, 1]],
    "multiplicity": 1,
}


def _client(enabled=True):
    return create_app(token="desktop", desktop=enabled).test_client()


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CHEMREFINE_HOME", str(tmp_path))
    return _client()


def _post(client, route, body, status=200):
    r = client.post(route, json=body, headers=_HEADERS, base_url=_SITE)
    assert r.status_code == status, r.text[:200]
    assert r.cache_control.no_store and "PRIVATE" not in r.text
    return r.get_json()


def _preview(client, action, state=None, status=200, **fields):
    if state is not None:
        fields = {"graph": state["graph"], "layout": state["layout"], **fields}
    return _post(client, _PREVIEW, {"action": action, **fields}, status)


@pytest.mark.parametrize("route", ["preview", "library", "donors", "export"])
def test_local_gate(client, route):
    url = "/api/catalyst/" + route
    _post(_client(False), url, {}, 400)
    cases: list[tuple[dict[str, Any], int]] = [
        ({"headers": {}}, 401),
        ({"headers": {**_HEADERS, "Origin": "https://example.org"}}, 400),
        ({"query_string": {"x": "1"}}, 400),
        ({"environ_overrides": {"REMOTE_ADDR": "192.0.2.2"}}, 400),
        ({"data": b" " * (512 * 1024 + 1)}, 400),
    ]
    for options, code in cases:
        args = {
            "base_url": _SITE,
            "headers": _HEADERS,
            "data": b"{}",
            "content_type": "application/json",
        }
        assert client.post(url, **(args | options)).status_code == code


def test_catalog_is_consistent_and_preserves_written_donor_indices(client):
    url = "/api/catalyst/library"
    _post(client, url, {"file": "PRIVATE"}, 400)
    book = _post(client, url, {})
    assert {"Fe", "Pt", "Pd", "Ru", "Co", "Ni", "Ir", "Cu"} <= set(book["metals"])
    assert {f["denticity"] for f in book["ligands"]} == set(range(1, 7))
    for name, vectors in book["geometries"].items():
        ion = _preview(client, "center", geometry=name)
        assert ion["layout"]["vectors"] == vectors
        assert ion["layout"]["occupied"] == [None] * len(vectors)
        assert 2 <= len(vectors) <= 8
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1)
    assert {m["id"] for m in book["examples"]} >= {"iron", "nickel", "palladium", "ruthenium"}
    for bad in ({}, {"smiles": "N", "file": "PRIVATE"}, {"smiles": [0, 1]}):
        _post(client, "/api/catalyst/donors", bad, 400)
    atoms = _post(client, "/api/catalyst/donors", {"smiles": "NCCO"})["atoms"]
    assert [a["index"] for a in atoms if a["eligible"]] == [0, 3]


@pytest.mark.parametrize(
    "key,symbol,charge,d_count,bites,coordination",
    [
        ("palladium", "Pd", 0, 8, 1, 4),
        ("ruthenium", "Ru", 0, 6, 2, 6),
        ("iron", "Fe", 2, 6, 3, 6),
        ("nickel", "Ni", 2, 8, 3, 6),
    ],
)
def test_starter_contacts_and_bite_angles_use_measured_geometry(
    client, tmp_path, key, symbol, charge, d_count, bites, coordination
):
    result = _preview(client, "example", example=key)
    g, a = result["graph"], result["analysis"]
    assert result["approval"] and result["coordination_approval"]
    assert result["valid"] and not result["implicit_h"] and result["charge"] == charge
    assert (a["metal"], a["oxidation"], a["d_count"]) == (symbol, 2, d_count)
    assert a["electrons"] == sum(atomic_numbers[s] for s in g["symbols"]) - charge
    assert len(a["contacts"]) == len(g["dative"]) == coordination
    assert len(a["angles"]) == math.comb(coordination, 2)
    assert sum(group["charge"] for group in a["groups"]) + a["oxidation"] == charge
    xyz = np.asarray(g["positions"])
    center = a["center"]
    assert sorted([c["donor"], center] for c in a["contacts"]) == sorted(g["dative"])
    vectors = {}
    for c in a["contacts"]:
        v = xyz[c["donor"]] - xyz[center]
        assert 1.5 < c["distance"] < 3
        assert np.linalg.norm(v) == pytest.approx(c["distance"])
        vectors[c["site"]] = v / np.linalg.norm(v)
    for row in a["angles"]:
        u, v = (vectors[i] for i in row["sites"])
        actual = math.degrees(math.atan2(float(np.linalg.norm(np.cross(u, v))), float(u @ v)))
        assert row["angle"] == pytest.approx(actual, abs=2e-6)
    measured = [r["angle"] for r in a["angles"] if r["bite"]]
    assert len(measured) == bites and all(50 < angle < 130 for angle in measured)
    assert a["angle_rms"] == pytest.approx(
        math.sqrt(np.mean([(r["angle"] - r["ideal"]) ** 2 for r in a["angles"]]))
    )
    if key == "ruthenium":
        chlorides = [c["site"] for c in a["contacts"] if c["element"] == "Cl"]
        row = next(r for r in a["angles"] if r["sites"] == chlorides)
        assert row["ideal"] == pytest.approx(90) and row["angle"] == pytest.approx(90)
    assert _preview(client, "inspect", result)["analysis"] == a

    # Complete the user-visible loop through the actual V3000 writer and sketch
    # importer, which does not have access to the initial site assignments.
    save = _post(
        client,
        "/api/sketch/export",
        {"confirm": True, "approval": result["approval"], "folder": str(tmp_path), "graph": g},
    )
    text = (Path(save["path"]) / "molecule.sdf").read_text()
    restored = _post(client, "/api/sketch/import", {"format": "sdf", "text": text})["graph"]
    assert restored["symbols"] == g["symbols"] and restored["dative"] == g["dative"]
    np.testing.assert_allclose(restored["positions"], xyz, atol=1e-6)
    matched = _preview(client, "adopt", graph=restored, geometry=result["layout"]["geometry"])
    assert matched["formula"] == result["formula"] and matched["charge"] == charge
    assert sorted(group["atoms"] for group in matched["analysis"]["groups"]) == sorted(
        group["atoms"] for group in a["groups"]
    )


def test_electronic_state_updates_without_moving_or_inventing_atomic_radicals(client):
    ion = _preview(client, "center", metal="Fe", oxidation=3, multiplicity=2)
    first = _preview(client, "place", ion, ligand="chloride")
    assert first["analysis"]["electrons"] == 41 and first["charge"] == 2
    assert first["graph"]["hints"]["attributes"][0][2] == 0
    wrong = _preview(client, "state", first, oxidation=2, multiplicity=2)
    assert not wrong["approval"] and not wrong["coordination_approval"]
    assert "electron count" in " ".join(wrong["warnings"])
    second = _preview(client, "state", wrong, oxidation=2, multiplicity=1)
    assert second["approval"] and second["analysis"]["d_count"] == 6
    assert second["analysis"]["electrons"] == 42 and second["charge"] == 1
    assert second["graph"]["positions"] == first["graph"]["positions"]
    assert second["graph"]["charges"] == [2, -1]
    assert second["graph"]["multiplicity"] == 1


def test_rotated_import_recovery_and_replacement_preserve_atom_identity(client):
    initial = _preview(client, "adopt", graph=_IMPORTED, geometry="square-planar")
    assert initial["graph"]["positions"] == _IMPORTED["positions"]
    a = initial["analysis"]
    assert a["center"] == 1 and a["angle_rms"] < 1e-5
    assert all(c["deviation"] < 1e-5 for c in a["contacts"])
    assert sorted(c["distance"] for c in a["contacts"]) == pytest.approx([2.3, 2.4])
    slots = [i for i, atom in enumerate(initial["layout"]["occupied"]) if atom is None]
    built = _preview(client, "place", initial, ligand="en", selected=slots, lengths=[2.03])
    assert built["fit"]["targets"] == [2.03, 2.03]
    assert built["graph"]["positions"][:3] == _IMPORTED["positions"]
    assert all(metal == 1 for _, metal in built["graph"]["dative"])
    detached = _preview(client, "remove", built, remove_site=slots[1])
    assert detached["mapping"] == [0, 1, 2] + [None] * 12
    assert detached["layout"] == initial["layout"]
    for col in ("symbols", "charges", "isotopes", "positions", "dative", "bonds", "multiplicity"):
        assert detached["graph"][col] == _IMPORTED[col]
    first = initial["layout"]["occupied"].index(0)
    replaced = _preview(
        client, "place", built, remove_site=first, selected=[first], ligand="bromide"
    )
    assert replaced["mapping"] == [None, *range(len(built["graph"]["symbols"]) - 1)]
    assert replaced["graph"]["positions"][:-1] == built["graph"]["positions"][1:]
    assert replaced["graph"]["symbols"][-1] == "Br"
    assert replaced["analysis"]["center"] == 0
    assert replaced["layout"]["occupied"][first] == len(replaced["graph"]["symbols"]) - 1
    assert all(metal == 0 for _, metal in replaced["graph"]["dative"])


def test_rotated_eight_site_recovery_finds_proper_assignment_across_batches(client):
    geometry = "square-antiprismatic"
    template = np.array(_preview(client, "center", geometry=geometry)["layout"]["vectors"])
    rotated = template[[4, 2, 6, 1, 7, 0, 3, 5]][:, [1, 2, 0]]
    center = np.array([1.5, 0.125, -2.0])
    graph = {
        "symbols": ["Zr"] + ["F"] * 8,
        "positions": [center.tolist(), *(center + 2.12 * rotated).tolist()],
        "charges": [4] + [-1] * 8,
        "dative": [[j, 0] for j in range(1, 9)],
        "bonds": [],
    }
    preview = _preview(client, "adopt", graph=graph, geometry=geometry)
    layout = preview["layout"]
    assert preview["graph"]["positions"] == graph["positions"]
    assert preview["analysis"]["angle_rms"] < 1e-5
    assert sorted(layout["occupied"]) == list(range(1, 9))
    assert np.linalg.det(template.T @ layout["vectors"]) > 0
    for edge in preview["analysis"]["contacts"]:
        assert edge["deviation"] < 1e-5
        assert edge["distance"] == pytest.approx(2.12)


def test_explicit_donor_order_and_rigid_builder_geometry(client):
    ion = _preview(client, "center", metal="Ni", geometry="square-planar")
    args = {"donors": [3, 0], "selected": [1, 0], "lengths": [2.0, 2.15]}
    custom = _preview(client, "place", ion, ligand="custom", smiles="NCCO", **args)
    assert custom["graph"]["dative"] == [[4, 0], [1, 0]]
    assert custom["fit"]["sites"] == [1, 0]
    assert [r["element"] for r in custom["analysis"]["contacts"]] == ["N", "O"]
    src = _post(client, "/api/sketch/import", {"format": "smiles", "text": "[NH2:4]CC[18OH]"})[
        "graph"
    ]
    second = _preview(client, "place", ion, ligand="sketch", source=src, **args)
    g = second["graph"]
    assert g["dative"] == custom["graph"]["dative"]
    assert g["isotopes"][1:] == src["isotopes"]
    assert g["hints"]["attributes"][1:] == src["hints"]["attributes"]
    assert second["fit"]["distances"] == pytest.approx(args["lengths"])
    xyz = np.array(src["positions"])
    placed = np.array(g["positions"][1:])
    assert not np.allclose(xyz, placed)
    np.testing.assert_allclose(
        np.linalg.norm(xyz[:, None] - xyz, axis=2),
        np.linalg.norm(placed[:, None] - placed, axis=2),
        atol=1e-9,
    )


def test_alternatives_partial_matching_rolled_and_strained_fits(client):
    ion = _preview(client, "center", metal="Pd", geometry="square-planar")
    a = _preview(client, "place", ion, ligand="en", selected=[0])
    assert 1 < len(a["fit"]["choices"]) <= 6
    dest = a["fit"]["choices"][1]
    b = _preview(client, "place", ion, ligand="en", selected=[0], rank=1)
    assert b["fit"]["sites"] == dest["sites"] and b["fit"]["sites"][0] == 0
    assert b["fit"]["rank"] == 1 and b["fit"]["sites"] != a["fit"]["sites"]
    strained = _preview(client, "place", ion, ligand="en", selected=[0, 2])
    assert max(strained["fit"]["angles"]) > 30
    assert any("strains" in note for note in strained["cautions"])
    assert any("30°" in note for note in strained["cautions"])
    rotated = _preview(client, "place", ion, ligand="en", selected=[0, 1], roll=180)
    fit = rotated["fit"]
    assert fit["choices"][fit["rank"]]["clashes"] == fit["clashes"] > 0
    assert any("short contacts" in note for note in rotated["cautions"])
    assert any("orientation" in note for note in rotated["cautions"])


def test_reject_malformed_templates_mirrors_and_unbound_components(client):
    graph = _IMPORTED
    for patch in (
        {"symbols": ["Cl", "Cl", "Cl"]},
        {"symbols": ["Fe", "Pd", "Cl"]},
        {"positions": [[1, 2, 3], [1, 2, 3], [1, 4.4, 3]]},
        {"dative": [[0, 1]]},
        {"bonds": [[2, 1, 1]], "dative": [[0, 1]]},
        {"dative": [], "connectivity": "none"},
    ):
        _preview(client, "adopt", graph={**graph, **patch}, status=400)
    too_many = {
        **graph,
        "symbols": [*graph["symbols"], "Cl"],
        "positions": [*graph["positions"], [3, 2, 3]],
        "dative": [*graph["dative"], [3, 1]],
        "charges": [-1, 2, -1, -1],
        "isotopes": [0] * 4,
    }
    _preview(client, "adopt", graph=too_many, geometry="linear", status=400)
    implicit = {
        "symbols": ["Pt", "N"],
        "positions": [[0, 0, 0], [0, 0, 2]],
        "dative": [[1, 0]],
        "bonds": [],
    }
    _preview(client, "adopt", graph=implicit, status=400)
    ion = _preview(client, "center", geometry="tetrahedral")
    for broken in (
        {"labels": [None] * 2},
        {"occupied": [None, 0, None, None]},
        {"vectors": [[x, y, -z] for x, y, z in ion["layout"]["vectors"]]},
    ):
        _preview(client, "inspect", ion, layout={**ion["layout"], **broken}, status=400)
    result = _preview(client, "adopt", graph=ion["graph"], geometry="tetrahedral")
    assert result["layout"] == ion["layout"]
    _preview(client, "inspect", graph=ion["graph"], status=400)
    _preview(client, "inspect", status=400)
    _preview(client, "example", example="PRIVATE", status=400)
    _preview(client, "center", metal="C", status=400)
    _preview(client, "center", geometry="PRIVATE", status=400)
    _preview(client, "center", file="PRIVATE", status=400)


def test_invalid_requests_cannot_silently_use_other_sites(client, monkeypatch):
    ion = _preview(client, "center", geometry="linear")
    _preview(client, "remove", ion, status=400)
    _preview(client, "remove", ion, remove_site=0, status=400)
    for args in [
        {"ligand": "PRIVATE"},
        {"ligand": "sketch"},
        {"ligand": "chloride", "lengths": [1.0, 2.0]},
        {"ligand": "en", "selected": [0, 0]},
        {"ligand": "chloride", "selected": [2]},
        {"ligand": "chloride", "selected": [0], "rank": 1},
        {"ligand": "chloride", "rank": 6},
        {"ligand": "en", "selected": [True]},
        {"ligand": "terpy"},
        {"ligand": "chloride", "lengths": [0.01]},
    ]:
        _preview(client, "place", ion, status=400, **args)
    occupied = _preview(client, "place", ion, ligand="chloride", selected=[0])
    _preview(client, "place", occupied, ligand="water", selected=[0], status=400)
    tampered = deepcopy(occupied)
    tampered["graph"]["hints"]["identity"] = "0" * 64
    _preview(client, "place", tampered, ligand="chloride", status=400)

    def fail(*args, **kwargs):
        raise ConfigError("PRIVATE")

    monkeypatch.setattr(catalyst, "fit_ligand", fail)
    result = _preview(client, "place", ion, ligand="chloride", status=400)
    assert "No rigid alignment" in result["error"]


def test_full_assembly_atom_bound(client):
    # One prepared macrocycle leaves no room for another atom.
    n = 255
    points = [
        [2 + 80 * math.sin(math.tau * i / n), 80 * (1 - math.cos(math.tau * i / n)), 0]
        for i in range(n)
    ]
    graph = {
        "symbols": ["Pd"] + ["S"] * n,
        "positions": [[0, 0, 0], *points],
        "bonds": [[i + 1, 1 + (i + 1) % n, 1] for i in range(n)],
        "dative": [[1, 0]],
    }
    draft = _preview(client, "adopt", graph=graph)
    error = _preview(client, "place", draft, ligand="chloride", status=400)
    assert "256" in error["error"]


def test_coordinate_export_binds_site_table_and_graph_to_this_session(client, tmp_path):
    r = _preview(client, "example", example="nickel")
    export = "/api/catalyst/export"
    params = {
        "approval": r["coordination_approval"],
        "confirm": True,
        "folder": str(tmp_path),
        "graph": r["graph"],
        "layout": r["layout"],
    }
    changed = deepcopy(r["layout"])
    changed["occupied"].reverse()
    altered = deepcopy(r["graph"])
    altered["positions"][1][2] += 0.001
    for bad in [
        {"graph": altered},
        {"approval": r["approval"]},
        {"confirm": False},
        {"layout": changed},
    ]:
        _post(client, export, params | bad, 400)
    _post(_client(), export, params, 400)
    assert not list(tmp_path.glob("ChemRefine-coordination-*"))
    result = _post(client, export, params)
    folder = Path(result["path"])
    assert portable_files.is_private(folder, directory=True)
    assert set(result["files"]) == {
        "coordination.json",
        "coordination.csv",
        "coordination.angles.csv",
    }
    data = json.loads((folder / "coordination.json").read_text())
    assert data["index_base"] == 0 and data["analysis"] == r["analysis"]
    assert data["layout"] == r["layout"] and "hints" not in data["graph"]
    for suffix, key in (("csv", "contacts"), ("angles.csv", "angles")):
        file = folder / ("coordination." + suffix)
        assert portable_files.is_private(file)
        with file.open(newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == len(r["analysis"][key])
        for value, obs in zip(rows, r["analysis"][key], strict=True):
            if key == "contacts":
                assert (
                    int(value["site"]) == obs["site"] + 1
                    and int(value["donor"]) == obs["donor"] + 1
                )
                assert float(value["distance_angstrom"]) == pytest.approx(obs["distance"])
            else:
                assert [int(value["site1"]), int(value["site2"])] == [s + 1 for s in obs["sites"]]
                assert float(value["angle_deg"]) == pytest.approx(obs["angle"])


def test_n4py_vacancy_and_guard_against_organic_transformations(client):
    state = _preview(client, "example", example="n4py")
    graph, layout = state["graph"], state["layout"]
    assert state["charge"] == 2
    assert state["formula"] == "C23H21FeN5+2"
    assert len(graph["dative"]) == 5
    assert [i for i, atom in enumerate(layout["occupied"]) if atom is None] == [5]
    assert layout["occupied"][4] == 1
    assert max(c["deviation"] for c in state["analysis"]["contacts"]) < 20
    hydrated = _preview(client, "place", state, ligand="water")
    assert hydrated["fit"]["sites"] == [5]
    assert hydrated["graph"]["positions"][: len(graph["positions"])] == graph["positions"]
    assert hydrated["charge"] == 2 and len(hydrated["graph"]["dative"]) == 6
    for endpoint, spec in (
        ("fragments/preview", {"site": 2, "fragment": "methyl"}),
        ("torsion/scan", {"atoms": [1, 2, 3, 4], "mode": "relaxed", "step": 30}),
    ):
        _post(client, "/api/" + endpoint, {"graph": graph, **spec}, 400)


def test_n4py_starter_handles_both_equatorial_windings(client, monkeypatch):
    """Opposite input winding must be fitted by site choice, never ligand reflection."""
    from chemrefine.gui import ligands

    reference = _preview(client, "example", example="n4py")
    # Use a single free ligand with the opposite winding to the successful
    # pose. This reproduces variation between conformer-generator versions.
    placed = np.asarray(reference["graph"]["positions"][1:])
    with client.application.app_context():
        ligand = ligands.prepare("n4py")[0]
    reflected = placed * [-1, 1, 1]
    new = ligand.model_copy(update={"positions": [tuple(p) for p in reflected.tolist()]})
    monkeypatch.setattr(ligands, "prepare", lambda code: [new])
    alternate = _preview(client, "example", example="n4py")
    assert alternate["layout"]["occupied"][4:] == [1, None]
    assert not alternate["cautions"]
    assert max(r["deviation"] for r in alternate["analysis"]["contacts"]) < 20
    out = np.asarray(alternate["graph"]["positions"][1:])
    u, _, vt = np.linalg.svd((reflected - reflected.mean(0)).T @ (out - out.mean(0)))
    assert np.linalg.det(u @ vt) == pytest.approx(1)
    np.testing.assert_allclose(
        (reflected - reflected.mean(0)) @ u @ vt, out - out.mean(0), atol=1e-7
    )
