"""Verify haptic ligand geometry, face orientation, steric screening and measurements."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from rdkit import Chem
from scipy.spatial.distance import pdist

from chemrefine.errors import ConfigError
from chemrefine.gui import hapticity, sketch
from chemrefine.gui.app import create_app

_Z = (0.0, 0.0, 1.0)
_FE = sketch.Graph(symbols=["Fe"], positions=[(0.0, 0.0, 0.0)], charges=[2], bonds=[])


@pytest.fixture(autouse=True)
def _session(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CHEMREFINE_HOME", str(tmp_path))
    with create_app(token="desktop", desktop=True).app_context():
        yield


def _join(host, g, atoms, pose):
    n = len(host.symbols)
    binding = sketch.Haptic(metal=0, atoms=[i + n for i in atoms])
    return sketch.Graph(
        symbols=host.symbols + g.symbols,
        positions=host.positions + [tuple(x) for x in pose["positions"]],
        charges=host.charges + g.charges,
        bonds=host.bonds + [(i + n, j + n, k) for i, j, k in g.bonds],
        haptic=[*(host.haptic or []), binding],
    )


def test_catalog_has_explicit_h_cartesians_and_one_charge_per_ligand():
    signatures = {q["id"]: (q["formula"], q["charge"], q["hapticity"]) for q in hapticity.library()}
    assert signatures == {
        "cp": ("C5H5-", -1, 5),
        "cpstar": ("C10H15-", -1, 5),
        "benzene": ("C6H6", 0, 6),
        "toluene": ("C7H8", 0, 6),
        "hexamethylbenzene": ("C12H18", 0, 6),
        "ethene": ("C2H4", 0, 2),
        "ethyne": ("C2H2", 0, 2),
        "allyl": ("C3H5-", -1, 3),
        "butadiene": ("C4H6", 0, 4),
        "tropylium": ("C7H7+", 1, 7),
        "cot": ("C8H8-2", -2, 8),
    }
    stale = hapticity.library()
    stale[0]["atoms"].clear()
    for item in hapticity.library():
        g = hapticity.prepare(item["id"])
        atoms = item["atoms"]
        assert item["hapticity"] == len(atoms)
        assert g == hapticity.prepare(item["id"])
        assert min(pdist(g.positions)) > 1.0
        mol = sketch.build(g, [])
        assert sketch.valid(mol, [])
        assert all(a.GetTotalNumHs() == 0 for a in mol.GetAtoms())
        assert Chem.GetFormalCharge(mol) == item["charge"]
        report = sketch.report(g, [])
        assert report["approval"] and report["formula"] == item["formula"]
        pose = hapticity.place(_FE, 0, g, atoms, (0.4, -1.1, 0.9), item["height"])
        assert not pose["clashes"]
        assert pose["height"] == pytest.approx(item["height"])
        assert pose["planarity"] < 1e-12
        assert pose["slippage"] < 1e-12
        assert pose["tilt"] < 1e-10
        np.testing.assert_allclose(pdist(g.positions), pdist(pose["positions"]), atol=1e-12)
        after = _join(_FE, g, atoms, pose)
        check = hapticity.measure(after, 0, after.haptic[0].atoms)
        for k, v in check.items():
            assert pose[k] == pytest.approx(v, abs=1e-10)
        assert json.dumps(pose, allow_nan=False)
    with pytest.raises(ConfigError, match="listed"):
        hapticity.prepare("unknown")


@pytest.mark.parametrize(
    ("direction", "roll"), [(_Z, 0.0), ((-1.0, 2.0, 0.5), 36.0), ((1.0, 0.0, 0.0), -72.0)]
)
def test_ferrocene_holds_two_distinct_parallel_faces(direction, roll):
    host = _FE.model_copy(update={"positions": [(-1.0, 2.0, 3.0)]})
    cp = hapticity.prepare("cp")
    indices = list(range(5))
    original = cp.model_dump()
    ray = np.asarray(direction) / np.linalg.norm(direction)
    for sign in (1, -1):
        pose = hapticity.place(host, 0, cp, indices, tuple(sign * ray), 1.65, roll=roll)
        host = _join(host, cp, indices, pose)
    assert cp.model_dump() == original
    assert len(host.symbols) == 21 and sum(host.charges) == 0 and not host.dative
    assert host.haptic is not None
    assert len(host.haptic) == 2 and set(host.haptic[0].atoms).isdisjoint(host.haptic[1].atoms)
    first, second = [hapticity.measure(host, 0, face.atoms) for face in host.haptic]
    assert np.dot(first["normal"], second["normal"]) == pytest.approx(-1)
    assert math.dist(first["centroid"], second["centroid"]) == pytest.approx(3.30)
    for face in [first, second]:
        np.testing.assert_allclose(face["distances"], [2.03987810288] * 5, atol=1e-9)
        assert face["hapticity"] == 5 and face["tilt"] < 1e-10 and face["slippage"] < 1e-12
    report = sketch.report(host, [])
    assert report["approval"] and report["formula"] == "C10H10Fe"


def test_substituted_ring_flip_is_a_proper_rotation():
    ligand = hapticity.prepare("toluene")
    atoms = list(range(1, 7))
    opposite = []
    for flip in [False, True]:
        fit = hapticity.place(_FE, 0, ligand, atoms, _Z, 1.74, flip=flip)
        out = np.array(fit["positions"])
        origin = np.array(ligand.positions)
        u, _, vt = np.linalg.svd((origin - origin.mean(0)).T @ (out - out.mean(0)))
        assert np.linalg.det(u @ vt) == pytest.approx(1.0)
        np.testing.assert_allclose(
            (origin - origin.mean(0)) @ u @ vt, out - out.mean(0), atol=1e-10
        )
        opposite.append(np.cross(out[2] - out[1], out[3] - out[1]))
    np.testing.assert_allclose(opposite[0], -opposite[1], atol=1e-10)


def test_signed_roll_and_exclusion_of_intentional_contacts():
    ligand = hapticity.prepare("ethene")
    bare = hapticity.place(_FE, 0, ligand, [0, 1], _Z, 1.8)
    assert bare["best_roll"] == 0 and not bare["clashes"]
    first = np.array(bare["positions"][1]) - [0, 0, 1.8]
    turned = hapticity.place(_FE, 0, ligand, [0, 1], _Z, 1.8, roll=90)
    second = np.array(turned["positions"][1]) - [0, 0, 1.8]
    assert np.cross(first, second)[2] > 0 and abs(first @ second) < 1e-10
    host = sketch.Graph(
        symbols=["Fe", "Cl"], positions=[(0.0, 0.0, 0.0), (2.9, 0.0, 1.8)], bonds=[]
    )
    tol = hapticity.prepare("toluene")
    atoms = [1, 2, 3, 4, 5, 6]
    best = hapticity.place(host, 0, tol, atoms, _Z, 1.8)
    variants = [hapticity.place(host, 0, tol, atoms, _Z, 1.8, roll=v) for v in range(0, 360, 36)]
    worst = max(variants, key=lambda item: item["score"])
    assert worst["score"] > best["score"]
    assert worst["closest"] < best["closest"] and worst["clashes"] > 0
    assert best["alternatives"] == 60


def test_metal_offset_from_the_face_normal_has_reproducible_sign_and_units():
    mol = hapticity.prepare("benzene")
    host = _FE.model_copy(update={"positions": [(0.3, -0.4, 1.7)]})
    bound = _join(host, mol, list(range(6)), {"positions": mol.positions})
    data = hapticity.measure(bound, 0, [1, 2, 3, 4, 5, 6])
    assert data["centroid"] == pytest.approx([0.0, 0.0, 0.0])
    assert data["height"] == pytest.approx(1.7)
    assert data["normal"] == pytest.approx([0.0, 0.0, -1.0])
    assert data["slippage"] == pytest.approx(0.5)
    assert data["centroid_distance"] == pytest.approx(math.hypot(0.5, 1.7))
    assert data["tilt"] == pytest.approx(math.degrees(math.atan2(0.5, 1.7)))
    reverse = hapticity.measure(bound, 0, [3, 4, 5, 6, 1, 2])
    assert reverse["distances"] == pytest.approx(data["distances"][2:] + data["distances"][:2])
    assert reverse["tilt"] == pytest.approx(data["tilt"])
    below = bound.model_copy(update={"positions": [(0.0, 0.0, -1.7), *bound.positions[1:]]})
    assert hapticity.measure(below, 0, [1, 2, 3, 4, 5, 6])["normal"] == pytest.approx(
        [0.0, 0.0, 1.0]
    )
    with pytest.raises(ConfigError, match="indices"):
        hapticity.measure(bound, 1, [1, 2, 3])
    with pytest.raises(ConfigError, match="coincides"):
        hapticity.measure(
            _join(_FE, mol, list(range(6)), {"positions": mol.positions}), 0, [1, 2, 3, 4, 5, 6]
        )


@pytest.mark.parametrize(
    "patch",
    [
        {"center": -1},
        {"height": 0.99},
        {"slip": -0.1},
        {"slip": 1.51},
        {"tilt": 46},
        {"tilt": -46},
        {"roll": 361},
        {"vector": (0.0, 0.0, 0.0)},
        {"vector": (1.0, 0.0)},
        {"vector": (0.0, 0.0, math.nan)},
        {"atoms": [0, 1, 2, 0]},
        {"atoms": [0, 2]},
        {"atoms": [0, 6]},
        {"flip": 1},
    ],
)
def test_invalid_indices_and_orientation(patch):
    fields = {"center": 0, "atoms": list(range(6)), "vector": _Z, "height": 1.7}
    with pytest.raises(ConfigError):
        hapticity.place(_FE, ligand=hapticity.prepare("benzene"), **(fields | patch))


def test_reject_invalid_free_molecules_and_degenerate_faces():
    single = sketch.Graph(
        symbols=["C", "C"], bonds=[(0, 1, 1.0)], positions=[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)]
    )
    with pytest.raises(ConfigError, match="connected"):
        hapticity.validate_ligand(single, [0, 1])
    missing = single.model_copy(update={"bonds": [(0, 1, 2.0)]})
    with pytest.raises(ConfigError, match="hydrogens"):
        hapticity.validate_ligand(missing, [0, 1])
    allyl = hapticity.prepare("allyl")
    flat = allyl.model_copy(
        update={
            "positions": [(-1.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), *allyl.positions[3:]]
        }
    )
    with pytest.raises(ConfigError, match="well-defined"):
        hapticity.place(_FE, 0, flat, [0, 1, 2], _Z, 1.8)
    ring = hapticity.prepare("benzene")
    coords = np.array(ring.positions)
    coords[:6, 2] = [0.55, -0.55] * 3
    folded = ring.model_copy(update={"positions": [tuple(p) for p in coords.tolist()]})
    with pytest.raises(ConfigError, match="flatter"):
        hapticity.place(_FE, 0, folded, list(range(6)), _Z, 1.7)


@pytest.mark.parametrize(
    ("tilt", "slip", "roll"),
    [(30.0, 0.0, 0.0), (-24.0, 0.4, 90.0), (45.0, 1.5, -120.0), (0.0, 1.5, 270.0)],
)
def test_slip_and_tilt_measured_in_a_local_frame(tilt, slip, roll):
    """Requested offsets yield the same geometry when measured on the assembled graph."""
    ligand = hapticity.prepare("cp")
    atoms = list(range(5))
    height = 1.8
    pose = hapticity.place(_FE, 0, ligand, atoms, _Z, height, roll, flip=True, slip=slip, tilt=tilt)
    twist = math.radians(roll + pose["best_roll"])
    theta = math.radians(tilt)
    np.testing.assert_allclose(
        pose["centroid"], [slip * math.cos(twist), slip * math.sin(twist), height], atol=1e-10
    )
    assert pose["centroid_distance"] == pytest.approx(math.hypot(height, slip))
    assert pose["height"] == pytest.approx(height * math.cos(theta) + slip * math.sin(theta))
    assert pose["slippage"] == pytest.approx(abs(slip * math.cos(theta) - height * math.sin(theta)))
    assert pose["tilt"] == pytest.approx(abs(tilt - math.degrees(math.atan2(slip, height))))
    check = hapticity.measure(_join(_FE, ligand, atoms, pose), 0, list(range(1, 6)))
    for k, v in check.items():
        assert pose[k] == pytest.approx(v, abs=1e-10)
    np.testing.assert_allclose(pdist(ligand.positions), pdist(pose["positions"]), atol=1e-12)


def test_asymmetric_custom_alkene_rigid_placement_keeps_chiral_center():
    mol = sketch.embed(Chem.MolFromSmiles("F[C@H](Br)C=C"))
    ligand = sketch.graph(mol)
    assert mol.GetAtomWithIdx(1).GetChiralTag()
    for flip in (True, False):
        pose = hapticity.place(
            _FE, 0, ligand, [3, 4], (-0.6, 0.8, 0.3), 1.8, roll=49, flip=flip, slip=0.38, tilt=-17
        )
        placed = ligand.model_copy(update={"positions": [tuple(x) for x in pose["positions"]]})
        trial = sketch.build(placed, [])
        assert sketch.valid(trial, [])
        assert mol.GetAtomWithIdx(1).GetChiralTag() == trial.GetAtomWithIdx(1).GetChiralTag()
        assert hapticity.measure(_join(_FE, ligand, [3, 4], pose), 0, [4, 5])[
            "tilt"
        ] == pytest.approx(pose["tilt"])
