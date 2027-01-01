"""Check frame identity and coordinated components independently from placement ranking."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from chemrefine.errors import ConfigError
from chemrefine.gui import coordination as co
from chemrefine.gui import hapticity, sketch
from chemrefine.gui.app import create_app


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CHEMREFINE_HOME", str(tmp_path / "app"))
    app = create_app(token="session", desktop=True)
    with app.app_context():
        yield app.test_client()


def post(client, path, **body):
    site = "http://127.0.0.1:7798"
    result = client.post(
        "/api/" + path,
        json=body,
        base_url=site,
        headers={"Origin": site, "X-ChemRefine-Token": "session"},
    )
    assert result.status_code == 200, result.text[:180]
    return result.get_json()


@pytest.mark.parametrize(
    ("key", "formula", "count", "shared", "eta"),
    [
        ("ferrocene", "C10H10Fe", [2], 0, [5, 5]),
        ("bisbenzene", "C12H12Cr", [2], 0, [6, 6]),
        ("zeise", "C2H4Cl3Pt-", [4], 0, [2]),
        ("arene-dimer", "C12H12Cl4Ru2", [4, 4], 2, [6, 6]),
        ("pd-dimer", "Cl6Pd2-2", [4, 4], 2, []),
        ("cu-dimer", "Cl6Cu2-2", [4, 4], 2, []),
        ("paddlewheel", "C8H12Cu2O8", [4, 4], 4, []),
        ("oxo-core", "Fe3O+7", [1, 1, 1], 1, []),
    ],
)
def test_cluster_examples_sdf_and_rematching(client, tmp_path, key, formula, count, shared, eta):
    draft = post(client, "catalyst/preview", action="example", example=key)
    g = draft["graph"]
    saved = post(
        client,
        "sketch/export",
        graph=g,
        folder=str(tmp_path),
        approval=draft["approval"],
        confirm=True,
    )
    block = (Path(saved["path"]) / "molecule.sdf").read_text()
    reloaded = post(client, "sketch/import", format="sdf", text=block)
    centers = draft["analysis"]["centers"]
    restored = post(
        client,
        "catalyst/preview",
        action="restore",
        graph=reloaded["graph"],
        geometries=[s["geometry"] for s in centers],
    )
    graph = restored["graph"]
    assert draft["formula"] == reloaded["formula"] == restored["formula"] == formula
    assert g["symbols"] == graph["symbols"] and g["charges"] == graph["charges"]
    assert sorted(g.get("dative", [])) == sorted(graph.get("dative", []))
    assert g.get("haptic") == graph.get("haptic")
    np.testing.assert_allclose(graph["positions"], g["positions"], atol=1e-6)
    for view in (draft, restored):
        a = view["analysis"]
        assert len(a["bridges"]) == shared
        assert [len(s["contacts"]) for s in a["centers"]] == count
        assert [
            len(c["atoms"]) for s in a["centers"] for c in s["contacts"] if c["kind"] == "pi"
        ] == eta
        indices = [i for ligand in a["components"] for i in ligand["atoms"]] + [
            c["center"] for c in a["centers"]
        ]
        assert sorted(indices) == list(range(len(graph["symbols"])))
        assert (
            sum(s["oxidation"] for s in a["centers"])
            + sum(group["charge"] for group in a["components"])
            == view["charge"]
        )
        assert len(a["pairs"]) == math.comb(len(count), 2) and all(
            pair["order"] == 0 for pair in a["pairs"]
        )
        if key == "paddlewheel":
            assert all(group["charge"] == -1 and not group["angles"] for group in a["bridges"])
        if key == "oxo-core":
            oxide = a["bridges"][0]
            assert oxide["charge"] == -2 and len(oxide["atoms"]) == 1 and len(oxide["angles"]) == 3
            angle = math.degrees(2 * math.asin(3.14 / (2 * 1.9)))
            assert [r["angle"] for r in oxide["angles"]] == pytest.approx([angle] * 3, abs=0.001)


def test_shared_face_reversal_and_sigma_contact_are_distinct(client):
    ions = sketch.Graph(symbols=["Fe", "Ru"], positions=[(0, 0, 1.7), (0, 0, -1.6)], bonds=[])
    face = hapticity.prepare("benzene")
    all_atoms = list(range(6))
    bound, layout = co.append_ligand(
        ions,
        co.restore(ions, []),
        face,
        [list(p) for p in face.positions],
        "Arene",
        [(0, 0, all_atoms), (1, 3, all_atoms[::-1])],
    )
    info = co.analysis(bound, layout)
    assert len(info["components"]) == len(info["bridges"]) == 1
    assert [s["contacts"][0]["distance"] for s in info["centers"]] == pytest.approx([1.7, 1.6])
    assert info["bridges"][0]["angles"][0]["angle"] == pytest.approx(180)
    assert len(info["components"][0]["atoms"]) == 12
    mixed, mlayout = co.append_ligand(
        ions,
        co.restore(ions, []),
        face,
        [list(p) for p in face.positions],
        "Arene",
        [(0, 0, all_atoms), (1, 3, [0])],
    )
    row = co.analysis(mixed, mlayout)["bridges"][0]
    assert [site["kind"] for site in row["bindings"]] == ["pi", "sigma"]
    assert not row["angles"]


def test_proper_rotation_recovery_with_a_face_representative(client):
    # The centroid lies on the ideal ray while its first atom is deliberately off axis.
    name = "square-antiprismatic"
    rot = Rotation.from_euler("xyz", [13, 61, -37], degrees=True).as_matrix()
    vectors = np.asarray(co.directions(name)) @ rot
    pivot = np.array([4.0, -1.7, 0.55])
    n = vectors[7]
    side = np.cross(n, [0.0, 0.0, 1.0])
    side *= 0.67 / np.linalg.norm(side)
    points = np.vstack(
        [
            pivot + 2 * vectors[7] - side,
            pivot,
            pivot + 2 * vectors[7] + side,
            pivot + vectors[:7] * 2.1,
        ]
    )
    molecule = sketch.Graph(
        symbols=["C", "Zr", "C"] + ["Cl"] * 7,
        positions=list(map(tuple, points.tolist())),
        bonds=[(0, 2, 2)],
        charges=[0, 4, 0] + [-1] * 7,
        dative=[(i, 1) for i in [7, 6, 4, 8, 9, 3, 5]],
        haptic=[sketch.Haptic(metal=1, atoms=[2, 0])],
    )
    before = molecule.model_dump()
    matching = co.restore(molecule, [])
    a = co.analysis(molecule, matching)
    assert matching.geometry == name and a["center"] == 1
    rotation = np.linalg.lstsq(co.directions(name), matching.vectors, rcond=None)[0]
    assert np.linalg.det(rotation) == pytest.approx(1)
    assert a["angle_rms"] < 1e-5
    h = next(c for c in a["contacts"] if c["kind"] == "pi")
    assert h["donor"] == 2 and h["atoms"] == [2, 0]
    np.testing.assert_allclose(h["position"], pivot + vectors[7] * 2, atol=1e-6)
    assert molecule.model_dump() == before


def test_drop_reindexes_every_sphere_contact_and_preserves_order(client):
    ion = sketch.Graph(
        symbols=["Cl", "Rh", "Cu", "Rh"],
        charges=[-1, 1, 1, 1],
        isotopes=[37, 0, 0, 0],
        positions=[(0, 1.7, 0), (0, 0, -1.3), (0, 8, 0), (0, 0, 1.3)],
        bonds=[(3, 1, 2)],
        dative=[(0, 1), (0, 3)],
        multiplicity=1,
    )
    frames = co.restore(ion, ["octahedral", "linear", "square-planar"]).ordered()
    focus = co.active(frames, 2)
    assert focus.ordered() == frames
    ligand = hapticity.prepare("ethene")
    intact, layout = co.append_ligand(
        ion,
        focus,
        ligand,
        [[x, y, z + 3.1] for x, y, z in ligand.positions],
        "Ethene",
        [(2, frames[2].occupied.index(None), [0, 1])],
    )
    out, view, old_to_new = co.drop(intact, layout, {0})
    assert old_to_new == [None, *range(9)]
    assert view.focus == 2 and co.metals(out) == [0, 1, 2]
    assert out.bonds[0] == (2, 0, 2) and not out.dative
    assert out.haptic == [sketch.Haptic(metal=2, atoms=[3, 4])]
    assert out.multiplicity == 1 and co.analysis(out, view)["groups"][0]["name"] == "Ethene"
    shorter, active, _ = co.drop(out, view, {1})
    assert active.focus == 1 and shorter.multiplicity is None
    details = co.analysis(shorter, active)
    assert details["pairs"][0]["order"] == 2 and details["pairs"][0]["distance"] == pytest.approx(
        2.6
    )
    assert details["contacts"][0]["atoms"] == [2, 3]
    assert active.occupied.count(None) == 3
    end, single, _ = co.drop(shorter, active, set(range(2, len(shorter.symbols))))
    assert not end.haptic and not co.analysis(end, single)["components"]
    assert co.drop(end, single, {1})[1].focus == 0


def test_invalid_frames_components_and_capacity(client):
    blank = co.vacant("linear")
    ion = sketch.Graph(symbols=["Co"], positions=[(0, 0, 0)], bonds=[])
    for invalid in ([], [blank]):
        with pytest.raises(ConfigError):
            co.active(invalid, len(invalid))
    with pytest.raises(ConfigError):
        co.active([blank], 0).model_copy(update={"focus": 1}).ordered()
    with pytest.raises(ConfigError):
        co.analysis(ion, co.active([blank, blank], 0))
    with pytest.raises(ConfigError):
        co.restore(ion, ["linear", "linear"])
    with pytest.raises(ConfigError):
        co.vacant("unsupported")
    with pytest.raises(ConfigError):
        co.restore(
            sketch.Graph(symbols=["Zn"] * 9, positions=[(i, 0, 0) for i in range(9)], bonds=[]), []
        )
    with pytest.raises(ConfigError):
        co.metals(ion.model_copy(update={"connectivity": "none"}))
    joined = sketch.Graph(
        symbols=["Ru", "Cl"], positions=[(0, 0, 0), (0, 2.4, 0)], bonds=[(0, 1, 1)]
    )
    with pytest.raises(ConfigError):
        co.metals(joined)
    salt = joined.model_copy(update={"bonds": []})
    with pytest.raises(ConfigError):
        co.analysis(salt, co.restore(salt, []))
    with pytest.raises(ConfigError):
        co.attributes(hapticity.prepare("benzene").model_copy(update={"symbols": ["C"] * 12}))
    with pytest.raises(ConfigError):
        co.attributes(sketch.Graph(symbols=["C"], bonds=[], positions=[(0, 0, 0)]))
    bad = sketch.Graph(
        symbols=["Pd", "Cl", "Cl", "Cl"],
        positions=[(0, 0, 0), (0, 0.1, 0), (0, -1, 0), (1, 0, 0)],
        bonds=[],
        dative=[(1, 0), (2, 0), (3, 0)],
    )
    with pytest.raises(ConfigError):
        co.restore(bad, ["linear"])
    with pytest.raises(ConfigError):
        co.restore(bad, [])
    reflected = co.vacant("tetrahedral", [(z, y, x) for x, y, z in co.directions("tetrahedral")])
    with pytest.raises(ConfigError):
        co.analysis(ion, co.active([reflected], 0))
    chloride = sketch.Graph(symbols=["Cl"], positions=[(2, 0, 0)], charges=[-1], bonds=[])
    with pytest.raises(ConfigError):
        co.append_ligand(
            ion,
            co.active([blank], 0),
            chloride,
            [[2.0, 0.0, 0.0]],
            "Cl",
            [(0, 0, [0]), (0, 0, [0])],
        )
    full = sketch.Graph(symbols=["Co"] * 256, positions=[(i, 0, 0) for i in range(256)], bonds=[])
    with pytest.raises(ConfigError):
        co.append_ligand(
            full, co.active([blank], 0), chloride, [[2.0, 0.0, 0.0]], "Cl", [(0, 0, [0])]
        )
