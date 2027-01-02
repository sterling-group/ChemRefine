"""Small physical scans, independent interpolation checks and desktop review boundaries."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError
from rdkit import Chem
from rdkit.Chem import rdForceFieldHelpers as fields
from rdkit.Chem import rdMolTransforms as transforms
from scipy.special import gamma, kv

from chemrefine import portable_files
from chemrefine.errors import ConfigError
from chemrefine.gui import graph_ops, landscape
from chemrefine.gui.app import create_app

_SITE = "http://127.0.0.1:42133"
_HEADERS = {"Origin": _SITE, "X-ChemRefine-Token": "private"}
_HEADER = "x,y,energy_kj_mol\n"


def _client(desktop=True):
    return create_app(token="private", desktop=desktop, heartbeat=lambda: None).test_client()


@pytest.fixture
def client():
    return _client()


def _post(client, action, body, status=200):
    r = client.post("/api/landscape/" + action, base_url=_SITE, headers=_HEADERS, json=body)
    assert r.status_code == status, r.text[:400]
    assert r.cache_control.no_store
    return r.get_json()


def _plan(client, n=5):
    seed = _post(client, "example", {})["graph"]
    return {
        "graph": seed,
        "x": {"atoms": [1, 2, 3, 4], "start": -120.0, "end": 120.0, "n": n},
        "y": {"atoms": [2, 3, 4, 5], "start": -120.0, "end": 120.0, "n": n},
        "adaptive": True,
        "budget": 9,
        "relaxed": True,
    }


def _csv(heights=(1, 4, 2, 3, 8, 1, 5, 7, 0), nx=3):
    return _HEADER + "\n".join(f"{i % nx},{i // nx},{z}" for i, z in enumerate(heights))


def test_desktop_auth_and_review_binding(client, monkeypatch):
    path = "/api/landscape/example"
    assert client.post(path, base_url=_SITE, json={}).status_code == 401
    assert (
        client.post(
            path,
            base_url=_SITE,
            json={},
            headers={**_HEADERS, "Origin": "http://different.invalid"},
        ).status_code
        == 400
    )
    _post(_client(False), "example", {}, 400)
    _post(client, "example?extra=1", {}, 400)
    _post(client, "review", {"graph": {}}, 400)
    _post(client, "import", {"text": _csv(), "path": "/untrusted"}, 400)
    req = _plan(client)
    approval = _post(client, "review", req)
    assert approval["points"] == 9 and approval["size"] == 25
    assert approval["method"] == "MMFF94"
    monkeypatch.setattr(landscape, "calculate", lambda *args: pytest.fail("unreviewed scan"))
    execute = {"plan": req, "approval": approval["approval"], "confirm": True}
    for invalid in (1, False, "true", None):
        _post(client, "run", {**execute, "confirm": invalid}, 400)
    for key, value in [
        ("budget", 12),
        ("adaptive", False),
        ("relaxed", False),
        ("x", {**req["x"], "end": 130.0}),
    ]:
        _post(client, "run", {**execute, "plan": {**req, key: value}}, 400)
    _post(client, "run", {**execute, "unknown": True}, 400)
    _post(_client(), "run", execute, 400)
    assert not client.application.extensions["surface_cache"]


@pytest.mark.parametrize(
    "atoms,start,end,measure,tolerance",
    [
        ([[1, 2], [4, 5]], 1.50, 1.55, transforms.GetBondLength, 0.01),
        ([[1, 2, 3], [3, 4, 5]], 106.0, 114.0, transforms.GetAngleDeg, 0.12),
        ([[1, 2, 3, 4], [2, 3, 4, 5]], -120.0, 120.0, transforms.GetDihedralDeg, 0.35),
    ],
    ids=["distance", "angle", "torsion"],
)
@pytest.mark.parametrize("relaxed", [False, True])
def test_observed_geometry_and_unrestrained_energy(
    client, atoms, start, end, measure, tolerance, relaxed
):
    graph = _plan(client)["graph"]
    data = {"graph": graph, "adaptive": False, "relaxed": relaxed}
    for key, ids in zip(("x", "y"), atoms, strict=True):
        data[key] = {"atoms": ids, "start": start, "end": end, "n": 3}
    scan = landscape.Scan.model_validate_json(json.dumps(data))
    with client.application.app_context():
        surface = landscape.calculate(scan)
    assert surface["method"] == "MMFF94"
    assert surface["evaluations"] == 9 and not surface["modelled"] and not surface["failed"]
    assert surface["base"] == min(p["energy"] for p in surface["grid"])
    assert surface["graph"]["positions"] == graph["positions"]
    # Recompute on a separate unrestricted field so constraint energies cannot pass this test.
    molecule = Chem.AddHs(Chem.MolFromSmiles("CCCCC"))
    assert graph["symbols"] == [atom.GetSymbol() for atom in molecule.GetAtoms()]
    for p in surface["grid"]:
        conf = Chem.Conformer(len(p["positions"]))
        for i, xyz in enumerate(p["positions"]):
            conf.SetAtomPosition(i, xyz)
        molecule.RemoveAllConformers()
        molecule.AddConformer(conf)
        field = fields.MMFFGetMoleculeForceField(
            molecule, fields.MMFFGetMoleculeProperties(molecule, mmffVariant="MMFF94")
        )
        assert p["energy"] == pytest.approx(4.184 * field.CalcEnergy(), abs=1e-6)
        assert p["relative"] == pytest.approx(p["energy"] - surface["base"])
        assert p["uncertainty"] == 0 and p["status"] == "evaluated"
        for dimension, key in enumerate(("x", "y")):
            actual = measure(conf, *(i - 1 for i in atoms[dimension]))
            assert p["observed"][dimension] == pytest.approx(actual, abs=1e-9)
            assert abs(p[key] - actual) <= (tolerance if relaxed else 1e-8)


def test_uff_fallback_checks_topology_and_coordinates(client, monkeypatch):
    with client.application.app_context():
        seed = graph_ops.seed_graph()
        monkeypatch.setattr(fields, "MMFFHasAllMoleculeParams", lambda m: False)
        mol, method = graph_ops.organic(seed)
        assert method == "UFF"
        assert graph_ops.energy(mol, method) == pytest.approx(
            4.184 * fields.UFFGetMoleculeForceField(mol).CalcEnergy()
        )
        with pytest.raises(ConfigError):
            graph_ops.organic(seed.model_copy(update={"multiplicity": 3}))
        with pytest.raises(ConfigError):
            graph_ops.organic(graph_ops.seed_graph("[CH3]"))
        with pytest.raises(ConfigError):
            graph_ops.organic(seed.model_copy(update={"connectivity": "none"}))
        conf = mol.GetConformer()
        conf.SetAtomPosition(1, conf.GetAtomPosition(0))
        with pytest.raises(ConfigError):
            graph_ops.geometry(mol)
        monkeypatch.setattr(fields, "UFFHasAllMoleculeParams", lambda m: False)
        with pytest.raises(ConfigError):
            graph_ops.organic(seed)


@pytest.mark.parametrize(
    "atoms,start,end,n",
    [
        ([0, 2], 1.0, 1.3, 4),
        ([1, 2], 0.0, 1.0, 3),
        ([1, 2], 2.0, 1.0, 3),
        ([1, 2], 1.0, 1.0, 4),
        ([1, 2, 1], 90.0, 120.0, 4),
        ([1, 2, 3], 20.0, 181.0, 3),
        ([1, 2, 3, 4], -181.0, 0.0, 5),
        ([1, 2], 1.0, 1.5, 34),
        ([1, 2], 1.0, 1.5, 2),
        ([1, 2], 1.0, math.nan, 4),
    ],
)
def test_invalid_axis(atoms, start, end, n):
    with pytest.raises(ValidationError):
        landscape.Axis(atoms=atoms, start=start, end=end, n=n)


def test_coordinates_must_be_distinct_bonded_and_acyclic(client):
    p = _plan(client)
    for ids in [[1, 3, 2, 4], [1, 2, 3, 99], [5, 4, 3, 2], [9, 2, 3, 4]]:
        # Reject alt end atoms around an already selected central torsion too.
        key = "y" if ids[0] == 9 else "x"
        _post(client, "review", {**p, key: {**p[key], "atoms": ids}}, 400)
    over = _plan(client, 10)
    _post(client, "review", {**over, "adaptive": False}, 400)
    _post(client, "review", {**p, "budget": 82}, 400)
    with client.application.app_context():
        for smiles in ["C1CCCCC1", "CC=CCC"]:
            g = graph_ops.seed_graph(smiles).model_dump(mode="json", exclude={"hints"})
            _post(client, "review", {**p, "graph": g}, 400)


def test_matern_predictions_match_bessel_covariance_and_direct_solve():
    points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.3, 0.1], [0.4, 0.85], [0.0, 0.5]])
    training = [2, 0, 1]
    known = np.array([3.0, -6.0, 7.0])
    rows = {i: {"energy": z} for i, z in zip(training, known, strict=True)}
    pred, sd = landscape._estimate(points, rows)

    # The independent definition uses the modified Bessel K function, not the
    # polynomial/exponential simplification used by the production kernel.
    def cov(a, b):
        ratio = math.sqrt(5) * math.dist(a, b) / 0.24
        if not ratio:
            return 1.0
        return 2 ** (-1.5) / gamma(2.5) * ratio**2.5 * kv(2.5, ratio)

    matrix = np.array([[cov(a, b) for a in points[training]] for b in points[training]])
    matrix += np.eye(len(training)) * 1e-8
    for i, point in enumerate(points):
        if i in training:
            assert pred[i] == rows[i]["energy"] and sd[i] == 0
            continue
        cross = np.array([cov(point, t) for t in points[training]])
        weights = np.linalg.solve(matrix, cross)
        assert pred[i] == pytest.approx(known.mean() + weights @ (known - known.mean()), abs=1e-10)
        assert sd[i] == pytest.approx(known.std() * math.sqrt(1 - weights @ cross), abs=1e-10)


def test_adaptive_sampling_records_and_refines_only_estimates(client, tmp_path):
    plan = _plan(client)
    approval = _post(client, "review", plan)["approval"]
    result = _post(client, "run", {"plan": plan, "approval": approval, "confirm": True})
    assert (result["evaluations"], result["modelled"], result["failed"]) == (9, 16, 0)
    sampled = [0, 2, 4, 10, 12, 14, 20, 22, 24]
    for i, p in enumerate(result["grid"]):
        if i in sampled:
            assert p["status"] == "evaluated" and p["uncertainty"] == 0
        else:
            assert p["status"] == "estimated" and p["uncertainty"] > 0
            assert "positions" not in p and "observed" not in p and "energy" not in p
    pick = {"key": result["key"], "start": 0, "end": 24}
    route = _post(client, "path", pick)
    need = set(route["route"]["path"]) - set(sampled)
    assert need and route["route"]["predicted"] == len(need)
    confirm = {**pick, "confirm": True, "folder": str(tmp_path), "approval": route["approval"]}
    _post(client, "refine", {**confirm, "confirm": False}, 400)
    _post(client, "refine", {**confirm, "start": 1}, 400)
    refined = _post(client, "refine", confirm)
    assert not list(tmp_path.iterdir())
    assert refined["key"] != result["key"] and refined["evaluations"] == 9 + len(need)
    for p in refined["grid"]:
        if p["i"] in need:
            assert p["status"] == "evaluated" and p["positions"]
        elif p["i"] in sampled:
            assert p["energy"] == result["grid"][p["i"]]["energy"]
    assert _post(client, "path", pick) == route


def test_local_failures_are_holes_and_no_unconverged_geometry_is_published(client, monkeypatch):
    scan = landscape.Scan.model_validate_json(json.dumps(_plan(client, 3)))
    real = landscape._point

    def one_bad(mol, method, p, x, y):
        if x == 0 and y == 0:
            raise ConfigError("Unconverged")
        return real(mol, method, p, x, y)

    monkeypatch.setattr(landscape, "_point", one_bad)
    s = landscape.calculate(scan)
    assert s["failed"] == 1 and s["evaluations"] == 8 and s["modelled"] == 0
    hole = s["grid"][4]
    assert hole["status"] == "failed" and hole["relative"] is hole["uncertainty"] is None
    assert "positions" not in hole and "energy" not in hole
    assert 4 not in landscape.explore(s, 1, 7)["path"]
    with pytest.raises(ConfigError):
        landscape.explore(s, 4, 8)

    def failed(*args):
        raise RuntimeError("failure")

    monkeypatch.setattr(landscape, "_point", failed)
    with pytest.raises(ConfigError):
        landscape.calculate(scan)


def test_shortest_among_minimum_height_routes():
    # A cheaper but longer prefix should lose once both paths cross the same high endpoint.
    s = landscape.imported(_csv([0, 0, 0, 0, 1, 0, 9, 9, 2]))
    route = landscape.explore(s, start=3, end=8)
    assert route["path"] == [3, 4, 5, 8]
    assert route["rise"] == 2 and route["peak"] == 8
    assert landscape.explore(s, start=8, end=3)["rise"] == 0


def test_four_neighbor_minimax_agrees_with_all_simple_paths():
    heights = [1, 9, 0, 2, 4, 6, 2, 0, 3]
    s = landscape.imported(_csv(heights))

    def enumerate_costs(path, end):
        if path[-1] == end:
            yield max(heights[i] for i in path), len(path)
            return
        row, column = divmod(path[-1], 3)
        for i in range(9):
            r, c = divmod(i, 3)
            if i not in path and abs(r - row) + abs(c - column) == 1:
                yield from enumerate_costs([*path, i], end)

    for a in range(9):
        for b in range(9):
            if a == b:
                with pytest.raises(ConfigError):
                    landscape.explore(s, a, b)
                continue
            r = landscape.explore(s, a, b)
            expected = min(enumerate_costs([a], b))
            assert (r["rise"] + heights[a], len(r["path"])) == expected
            assert r["predicted"] == 0
    for i in (1, 4, 7):
        s["grid"][i]["relative"] = None
    r = landscape.explore(s, 0, 8)
    assert r["path"] == [] and r["peak"] is r["rise"] is None


@pytest.mark.parametrize(
    "content",
    [
        "x,y,z\n0,0,1",
        _HEADER,
        _csv() + "\n0,0,8",
        _csv() + "\n0,0,",
        _csv().replace("0,0,1", "0,0,1,99"),
        _csv().replace("0,0,1", "0,0,nan"),
        _csv().replace("0,0,1", "0,0,1e10"),
        _csv().replace("0,0,1", "0,0"),
        _csv().replace("0,0,1", ""),
        _csv().replace("\n2,", "\n5,"),
        _csv(range(6)),
        _csv(range(65 * 3), 65),
        _csv(range(4097), 64),
        _HEADER + "1" * 512001,
    ],
)
def test_external_grid_rejects_ambiguities(client, content):
    _post(client, "import", {"text": content}, 400)
    assert not client.application.extensions["surface_cache"]


def test_external_grid_order_units_cache_eviction_and_refinement_guard(client, tmp_path):
    source = _csv([-3, 1, 7, 5, 9, 2, 2, 0, 8])
    shuffled = _HEADER + "\n".join(reversed(source.splitlines()[1:]))
    first = _post(client, "import", {"text": shuffled})
    assert first["base"] == -3 and first["graph"] is None
    assert first["key"] == _post(client, "import", {"text": source})["key"]
    assert first["evaluations"] == 9 and first["failed"] == first["modelled"] == 0
    assert [p["relative"] for p in first["grid"]] == [0, 4, 10, 8, 12, 5, 5, 3, 11]
    for i, p in enumerate(first["grid"]):
        assert (p["x"], p["y"]) == (i % 3, i // 3)
        assert "positions" not in p and p["uncertainty"] is None and p["status"] == "imported"
    pick = {"key": first["key"]}
    _post(
        client,
        "refine",
        dict(pick, approval=first["approval"], folder=str(tmp_path), confirm=True),
        400,
    )
    _post(_client(), "path", pick, 400)
    _post(client, "path", dict(pick, start=4, end=4), 400)
    for n in range(4):
        _post(client, "import", {"text": _csv([n, *range(1, 9)])})
    _post(client, "path", pick, 400)
    assert not list(tmp_path.iterdir())


def test_export_requires_current_signed_route_and_keeps_model_data_separate(client, tmp_path):
    p = _plan(client)
    p.update(budget=12, relaxed=False)
    accepted = _post(client, "review", p)
    assert accepted["points"] == 12
    result = _post(client, "run", {"plan": p, "approval": accepted["approval"], "confirm": True})
    assert result["evaluations"] == 12 and result["modelled"] == 13
    pick = {"key": result["key"], "start": 0, "end": 24}
    reviewed = _post(client, "path", pick)
    request = {**pick, "confirm": True, "approval": reviewed["approval"], "folder": str(tmp_path)}
    for changed in (
        {"confirm": False},
        {"confirm": 1},
        {"start": 1},
        {"approval": "f" * 64},
        {"folder": "relative"},
        {"path": [0, 1]},
        {"folder": str(tmp_path / "missing")},
    ):
        _post(client, "export", {**request, **changed}, 400)
    assert not list(tmp_path.iterdir())
    saved = _post(client, "export", request)
    dest = Path(saved["path"])
    assert dest.parent == tmp_path and portable_files.is_private(dest, directory=True)
    assert sorted(saved["files"]) == [
        f"surface.{ext}" for ext in ["csv", "json", "pdf", "png", "svg"]
    ]
    assert (dest / "surface.png").read_bytes().startswith(b"\x89PNG")
    assert (dest / "surface.pdf").read_bytes().startswith(b"%PDF-")
    assert "Relative potential energy (kJ/mol)" in (dest / "surface.svg").read_text()
    record = json.loads((dest / "surface.json").read_text())
    assert record["path_analysis"] == reviewed["route"]
    assert record["grid"] == result["grid"] and record["graph"] == result["graph"]
    assert "approval" not in record
    rows = list(csv.DictReader((dest / "surface.csv").read_text().splitlines()))
    for p, row in zip(record["grid"], rows, strict=True):
        assert row["status"] == p["status"]
        assert int(row["index"]) == p["i"]
        assert row["on_path"] == str(p["i"] in reviewed["route"]["path"])
        assert float(row["relative_kJ_mol"]) == p["relative"]
        if p["status"] == "estimated":
            assert not row["energy_kJ_mol"] and float(row["model_sd"]) > 0
        else:
            assert float(row["energy_kJ_mol"]) == p["energy"] and float(row["model_sd"]) == 0


def test_unavailable_surface_service_refuses_overlapping_calculations(client):
    with landscape._LOCK:
        _post(client, "import", {"text": _csv()}, 400)
    assert _post(client, "import", {"text": _csv()})["evaluations"] == 9
