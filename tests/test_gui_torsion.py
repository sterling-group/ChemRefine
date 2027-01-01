"""Torsion sampling, angular fidelity, force-field separation and signed files."""

from __future__ import annotations

import csv
import json
import math
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from rdkit import Chem
from rdkit.Chem import rdForceFieldHelpers as ff
from rdkit.Chem import rdMolTransforms as mt

from chemrefine import portable_files
from chemrefine.gui import sketch, torsion
from chemrefine.gui.app import create_app

_SITE = "http://127.0.0.1:8339"
_HEADERS = {"Origin": _SITE, "X-ChemRefine-Token": "local"}
_TORSION = "/api/torsion/"
_ATOMS = [0, 1, 2, 3]


@pytest.fixture
def client(tmp_path, monkeypatch):
    for key in ("HOME", "CHEMREFINE_HOME", "MPLCONFIGDIR", "XDG_CACHE_HOME"):
        monkeypatch.setenv(key, str(tmp_path))
    return create_app(token="local", desktop=True).test_client()


def _post(client, path, status=200, **body):
    response = client.post(path, base_url=_SITE, headers=_HEADERS, json=body)
    assert response.status_code == status, response.text[:200]
    assert response.cache_control.no_store and "PRIVATE" not in response.text
    return response.get_json()


def _molecule(client, smiles="CCCC"):
    return _post(client, "/api/sketch/import", format="smiles", text=smiles)["graph"]


def _scan(client, graph, *, status=200, **params):
    body = {"atoms": _ATOMS, "graph": graph, "step": 30, "mode": "rigid"}
    return _post(client, _TORSION + "scan", status, **(body | params))


def _save(client, graph, scan, folder, status=200, confirm=True):
    return _post(
        client,
        _TORSION + "export",
        status,
        graph=graph,
        scan=scan,
        folder=str(folder),
        confirm=confirm,
    )


def _dihedral(positions):
    """Independent signed dihedral from the projections perpendicular to BC."""
    a, b, c, d = np.asarray(positions)[:4]
    axis = c - b
    axis = axis / np.linalg.norm(axis)
    p = np.cross(a - b, axis)
    q = np.cross(d - c, axis)
    return math.degrees(math.atan2(np.dot(axis, np.cross(p, q)), np.dot(p, q))) % 360


@pytest.mark.parametrize("route", ["point", "scan", "export"])
def test_loopback_and_authentication(client, route):
    url = _TORSION + route
    other = create_app(token="local", desktop=False).test_client()
    _post(other, url, 400)
    cases: list[tuple[dict[str, object], int]] = [
        ({"headers": {}}, 401),
        ({"headers": {**_HEADERS, "Origin": "https://other.invalid"}}, 400),
        ({"base_url": "http://localhost:8339"}, 400),
        ({"content_type": "text/plain"}, 400),
        ({"environ_overrides": {"REMOTE_ADDR": "192.0.2.4"}}, 400),
        ({"query_string": {"extra": 1}}, 400),
        ({"data": b'{"x":1,"x":2}'}, 400),
        ({"data": b" " * (4 * 1024**2 + 1)}, 400),
    ]
    for patch, status in cases:
        params = {
            "headers": _HEADERS,
            "base_url": _SITE,
            "data": b"{}",
            "content_type": "application/json",
        }
        assert client.post(url, **(params | patch)).status_code == status


@pytest.mark.parametrize("angle", [0.0, 1.25, 123.456789, 175.0, 240.0, 359.99999, 360.0])
def test_preview_preserves_bonds_and_deltas_match_input(client, angle):
    g = _molecule(client)
    start = np.asarray(g["positions"])
    p = _post(client, _TORSION + "point", atoms=_ATOMS, graph=g, angle=angle)
    assert p["method"] == "MMFF94"
    assert p["angle"] == angle and 0 <= p["actual"] < 360
    assert abs(math.remainder(_dihedral(p["positions"]) - angle, 360)) < 1e-6
    assert abs(math.remainder(p["actual"] - angle, 360)) < 1e-6
    for i, j, _ in g["bonds"]:
        assert math.dist(p["positions"][i], p["positions"][j]) == pytest.approx(
            math.dist(start[i], start[j]), abs=1e-8
        )
    np.testing.assert_allclose(np.asarray(p["positions"])[:3], start[:3], atol=1e-9)
    original = _post(client, _TORSION + "point", atoms=_ATOMS, graph=g, angle=_dihedral(start))
    assert original["relative"] == pytest.approx(0, abs=1e-9)
    assert p["relative"] == pytest.approx(p["energy"] - original["energy"], abs=1e-9)
    assert "approval" not in p


@pytest.mark.parametrize("step", [5, 10, 15, 30, 45, 60])
def test_full_turn_no_duplicate_endpoints_and_same_roots(client, step):
    g = _molecule(client)
    s = _scan(client, g, step=step)
    assert s["method"] == "MMFF94" and s["atoms"] == _ATOMS and s["step"] == step
    assert [p["angle"] for p in s["points"]] == list(range(0, 360, step))
    assert s["rdkit_version"] and s["approval"]
    low = min(p["energy"] for p in s["points"])
    for p in s["points"]:
        assert p["relative"] == pytest.approx(p["energy"] - low)
        assert abs(math.remainder(p["actual"] - p["angle"], 360)) < 1e-6
    one = s["points"][len(s["points"]) // 3]
    preview = _post(client, _TORSION + "point", atoms=_ATOMS, angle=one["angle"], graph=g)
    assert preview["energy"] == pytest.approx(one["energy"])
    np.testing.assert_allclose(preview["positions"], one["positions"], atol=1e-9)


def test_relaxed_butane_converges_and_uses_unrestrained_energy(client):
    g = _molecule(client)
    s = _scan(client, g, mode="relaxed", step=30)
    points = s["points"]
    assert points[6]["relative"] == pytest.approx(0.0, abs=0.05)
    assert (
        points[6]["relative"]
        < points[2]["relative"]
        < points[4]["relative"]
        < points[0]["relative"]
    )
    assert points[2]["relative"] == pytest.approx(points[10]["relative"], abs=0.02)
    for p in points:
        assert abs(math.remainder(p["actual"] - p["angle"], 360)) <= 0.1
        assert abs(math.remainder(_dihedral(p["positions"]) - p["actual"], 360)) < 1e-6
        with client.application.app_context():
            mol = sketch.build(
                sketch.Graph.model_validate_json(json.dumps(dict(g, positions=p["positions"]))), []
            )
            Chem.SanitizeMol(mol)
            field = ff.MMFFGetMoleculeForceField(mol, ff.MMFFGetMoleculeProperties(mol))
            assert field.CalcEnergy() == pytest.approx(p["energy"], abs=1e-9)


def test_real_example_and_uff_fallback(client, monkeypatch):
    g = _post(client, "/api/reference")["graph"]
    sample = _scan(client, g, mode="relaxed", step=60, atoms=[2, 1, 3, 4])
    assert len(sample["points"]) == 6
    monkeypatch.setattr(ff, "MMFFHasAllMoleculeParams", lambda m: False)
    fallback = _scan(client, _molecule(client), mode="relaxed", step=60)
    assert fallback["method"] == "UFF" and "UFF" in fallback["warnings"][-1]
    monkeypatch.setattr(ff, "UFFHasAllMoleculeParams", lambda m: False)
    assert "covers" in _scan(client, g, status=400, atoms=[2, 1, 3, 4])["error"]


def test_invalid_graph_rotor_and_sampling_settings(client):
    graph = _molecule(client)
    for patch in (
        {"atoms": [0, 1, 2]},
        {"atoms": [True, 1, 2, 3]},
        {"step": 0},
        {"step": 7},
        {"mode": "PRIVATE"},
        {"extra": "PRIVATE"},
    ):
        _scan(client, graph, status=400, **patch)
    for atoms in ([0, 1, 2, 1], [0, 1, 2, 23], [0, 1, 3, 2]):
        _scan(client, graph, status=400, atoms=atoms)
    for angle in (-1, 361, "60", False):
        _post(client, _TORSION + "point", 400, atoms=_ATOMS, graph=graph, angle=angle)
    _scan(client, dict(graph, connectivity="inferred"), status=400)
    _scan(client, dict(graph, hints={**graph["hints"], "identity": "0" * 64}), status=400)
    for smiles in ("C1CCC1", "C/C=C/C", "[CH2]CCC"):
        _scan(client, _molecule(client, smiles), status=400)
    heavy = _post(client, "/api/sketch/edit", graph=graph, action="remove-h")["graph"]
    assert "Add H" in _scan(client, heavy, status=400)["error"]
    missing = dict(heavy, bonds=heavy["bonds"][:-1], hints=None)
    assert "connected" in _scan(client, missing, status=400)["error"]
    invalid = dict(graph, symbols=["F", *graph["symbols"][1:]], hints=None)
    _scan(client, invalid, status=400)
    for xyz in ([[0, 0, 0]] * 4, [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]]):
        _scan(client, dict(graph, positions=xyz + graph["positions"][4:]), status=400)


def test_refuse_unusable_fields_and_drift(client, monkeypatch):
    g = _molecule(client)
    monkeypatch.setattr(ff, "MMFFGetMoleculeForceField", lambda *_: None)
    assert "initialize" in _scan(client, g, status=400)["error"]
    monkeypatch.setattr(
        ff, "MMFFGetMoleculeForceField", lambda *_: SimpleNamespace(CalcEnergy=lambda: math.nan)
    )
    assert "finite" in _scan(client, g, status=400)["error"]
    monkeypatch.setattr(
        ff,
        "MMFFGetMoleculeForceField",
        lambda *_: SimpleNamespace(
            MMFFAddTorsionConstraint=lambda *_: None,
            Initialize=lambda: None,
            Minimize=lambda **kw: 1,
        ),
    )
    assert "converge" in _scan(client, g, mode="relaxed", status=400)["error"]
    monkeypatch.setattr(mt, "SetDihedralDeg", lambda *_: None)
    assert "missed" in _scan(client, g, status=400)["error"]


def test_refuse_stereochemical_flip_or_invalid_minimized_geometry(client, monkeypatch):
    g = _molecule(client)
    monkeypatch.setattr(torsion, "_relax", lambda *_: None)
    states = iter(([1], [2]))
    monkeypatch.setattr(torsion, "_stereochemistry", lambda m: next(states))
    assert "stereocenter" in _scan(client, g, mode="relaxed", status=400)["error"]
    monkeypatch.setattr(sketch, "coordinates", lambda mol: [[1e5, 0, 1]])
    assert "out of range" in _scan(client, g, status=400)["error"]


def test_export_rechecks_approval_graph_and_coordinates(client, tmp_path):
    g = _molecule(client)
    s = _scan(client, g)
    _save(client, g, None, tmp_path, 400)
    _save(client, g, s, tmp_path, 400, False)
    _save(client, g, s, tmp_path / "missing", 400)
    _save(client, g, s, "relative", 400)
    _save(client, g, s, "\x00PRIVATE", 400)
    other = create_app(token="local", desktop=True).test_client()
    _save(other, g, s, tmp_path, 400)
    updated = deepcopy(g)
    updated["positions"][0][2] += 0.005
    _save(client, updated, s, tmp_path, 400)
    for field, value in [
        ("energy", float("nan")),
        ("angle", 1),
        ("relative", 0.02),
        ("actual", math.nextafter(s["points"][0]["actual"], 1)),
    ]:
        altered = deepcopy(s)
        altered["points"][0][field] = value
        _save(client, g, altered, tmp_path, 400)
    _save(client, g, dict(s, method="PRIVATE"), tmp_path, 400)
    assert not list(tmp_path.glob("ChemRefine-torsion-*"))
    min(s["points"], key=lambda p: p["relative"])["relative"] = 0
    s["points"][0]["angle"] = -0.0
    dest = _save(client, g, s, tmp_path)
    root = Path(dest["path"])
    assert root.parent == tmp_path and portable_files.is_private(root, directory=True)
    assert set(dest["files"]) == {
        f"torsion.{f}" for f in ["csv", "xyz", "json", "png", "pdf", "svg"]
    }
    for file in root.iterdir():
        assert portable_files.is_private(file)
    assert (root / "torsion.pdf").read_bytes().startswith(b"%PDF")
    assert "<text" in (root / "torsion.svg").read_text()
    with Image.open(root / "torsion.png") as im:
        assert im.size == (4320, 2640) and im.info["dpi"][0] == pytest.approx(600, abs=0.1)
        im.verify()
    record = json.loads((root / "torsion.json").read_bytes())
    assert "approval" not in record["scan"] and "hints" not in record["graph"]
    frame_size = len(g["positions"]) + 2
    xyz = (root / "torsion.xyz").read_text().splitlines()
    assert len(xyz) == frame_size * len(s["points"])
    with (root / "torsion.csv").open() as f:
        rows = list(csv.DictReader(f))
    for i, p in enumerate(s["points"]):
        assert float(rows[i]["relative_kcal_mol"]) == p["relative"]
        assert not rows[i]["energy_hartree"]
        assert p["positions"] == record["scan"]["points"][i]["positions"]
        assert xyz[i * frame_size] == str(len(g["symbols"]))


def test_quantum_scan_export_retains_hartree_values(client, tmp_path):
    g = _molecule(client)
    s = _scan(client, g, step=60)
    s.pop("approval")
    hartrees = [-1.0 + i * 0.01 for i in range(6)]
    s.update(mode="quantum", method="HF / STO-3G", quantum={"energy_hartree": hartrees})
    with client.application.app_context():
        reviewed = torsion.seal_scan(sketch.Graph.model_validate_json(json.dumps(g)), s)
    result = _save(client, g, reviewed, tmp_path)
    with (Path(result["path"]) / "torsion.csv").open() as source:
        assert [float(row["energy_hartree"]) for row in csv.DictReader(source)] == hartrees
