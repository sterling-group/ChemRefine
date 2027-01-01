"""Independent geometric checks for shared and spanning, rigid metal bridges."""

from __future__ import annotations

import math

import numpy as np
import pytest
from flask import Flask
from rdkit import Chem
from scipy.spatial.distance import pdist

from chemrefine.errors import ConfigError
from chemrefine.gui import bridging, ligands, sketch


@pytest.fixture(autouse=True)
def session():
    app = Flask("bridge")
    app.extensions["catalog_review_key"] = b"local-test"
    with app.app_context():
        yield


def _host(xyz, symbol="Cu", blocker=None):
    syms = [symbol] * len(xyz)
    if blocker is not None:
        xyz = [*xyz, blocker]
        syms.append("C")
    return sketch.Graph(
        symbols=syms,
        positions=[tuple(p) for p in np.array(xyz).tolist()],
        charges=[2] * len(syms),
        bonds=[],
    )


def _pair(d=2.64, metal="Cu", blocker=None):
    return _host([(-d / 2, 0, 0), (d / 2, 0, 0)], metal, blocker)


def _attach(host, ligand, donors, fit):
    n = len(host.symbols)
    return sketch.Graph(
        symbols=host.symbols + ligand.symbols,
        charges=host.charges + ligand.charges,
        positions=host.positions + [tuple(p) for p in fit["positions"]],
        bonds=host.bonds + [(n + i, n + j, o) for i, j, o in ligand.bonds],
        dative=(host.dative or []) + [(n + d, k) for k, d in enumerate(donors)],
    )


def test_presets_have_one_copy_and_explicit_hydrogens():
    rows = bridging.library()
    assert len({r["id"] for r in rows}) == len(rows)
    for row in rows:
        ligand = bridging.prepare(row["id"])
        donors = row["donors"]
        assert row["shared"] == (donors[0] == donors[1])
        assert len(row["lengths"]) == len(donors) == 2
        ligands.validate_ligand(ligand, sorted(set(donors)))
        data = sketch.report(ligand, [])
        assert data["charge"] == row["charge"] and data["formula"] == row["formula"]
        assert data["approval"] and data["implicit_h"] == 0
        assert bridging.prepare(row["id"]) == ligand
    with pytest.raises(ConfigError):
        bridging.prepare("unknown")


@pytest.mark.parametrize(("metal", "r"), [("Pd", 2.35), ("Ru", 2.4)])
def test_doubly_bridged_chloride_core(metal, r):
    host = _pair(math.sqrt(2) * r, metal)
    lig = bridging.prepare("chloride")
    for sign in (-1, 1):
        before = host.model_dump()
        fit = bridging.fit_bridge(host, [0, 1], lig, [0, 0], [(1, sign, 0), (-1, sign, 0)], [r, r])
        assert fit["bridge_angles"] == pytest.approx([90.0])
        assert fit["angles"] == pytest.approx([0, 0], abs=1e-8)
        assert fit["distances"] == pytest.approx([r, r])
        assert fit["clashes"] == 0 and not fit["cautions"]
        assert host.model_dump() == before
        x, y, z = fit["positions"][0]
        assert (x, y, z) == pytest.approx((0, sign * r / math.sqrt(2), 0))
        host = _attach(host, lig, [0, 0], fit)
    assert host.symbols == [metal, metal, "Cl", "Cl"]
    assert host.dative == [(2, 0), (2, 1), (3, 0), (3, 1)]
    assert sketch.report(host, [])["charge"] == 2
    raw = Chem.MolToMolBlock(sketch.build(host, []), forceV3000=True)
    reread = sketch.graph(Chem.MolFromMolBlock(raw, removeHs=False))
    assert reread.dative == host.dative


def test_paddlewheel_uses_distinct_ordered_oxygens():
    host = _pair()
    lig = bridging.prepare("acetate")
    for ray in [(0, 1, 0), (0, 0, 1), (0, -1, 0), (0, 0, -1)]:
        fit = bridging.fit_bridge(host, [0, 1], lig, [0, 2], [ray, ray], [1.96, 1.96])
        assert not fit["shared"] and fit["bridge_angles"] == []
        assert fit["alternatives"] == 24 and not fit["clashes"]
        xyz = np.asarray(fit["positions"])
        np.testing.assert_allclose(pdist(xyz), pdist(lig.positions), atol=1e-10)
        np.testing.assert_allclose(
            np.linalg.norm(xyz[[0, 2]] - np.array(host.positions[:2]), axis=1), 1.96, atol=1e-10
        )
        assert xyz[3] @ ray > xyz[1] @ ray > 1.96
        assert max(fit["angles"]) < 10
        host = _attach(host, lig, [0, 2], fit)
    rep = sketch.report(host, [])
    assert rep["approval"] and rep["charge"] == 0 and rep["formula"] == "C8H12Cu2O8"
    assert len({d for d, _ in host.dative}) == 8


def test_three_metals_share_one_oxide_and_select_face():
    angles = np.arange(3) * math.tau / 3
    tri = 1.8 * np.column_stack((np.cos(angles), np.sin(angles), np.zeros(3)))
    ligand = bridging.prepare("oxide")
    for height in (0.0, 0.6, -0.6):
        r = math.hypot(1.8, height)
        site = np.array([0.0, 0.0, height]) - tri
        host = _host(tri, "Fe")
        fit = bridging.fit_bridge(host, [0, 1, 2], ligand, [0] * 3, site, [r] * 3)
        np.testing.assert_allclose(fit["positions"], [[0, 0, height]], atol=1e-10)
        assert fit["distances"] == pytest.approx([r] * 3)
        assert fit["bridge_angles"] == pytest.approx(
            [math.degrees(math.acos(1 - 3 * 1.8**2 / (2 * r * r)))] * 3
        )
        result = _attach(host, ligand, [0] * 3, fit)
        assert result.symbols == ["Fe", "Fe", "Fe", "O"]
        assert sum(result.charges) == 4 and sketch.report(result, [])["approval"]
    blocked = _host(tri, "Fe", (0.0, 0.0, 0.7))
    other = bridging.fit_bridge(blocked, [0, 1, 2], ligand, [0] * 3, -tri, [2.0] * 3)
    assert other["positions"][0][2] < 0 and other["strained"] and other["cautions"]
    with pytest.raises(ConfigError, match="common point"):
        bridging.fit_bridge(host, [0, 1, 2], ligand, [0] * 3, -tri, [1.5] * 3)


def test_axial_shared_point_and_symmetric_substituents():
    x = (1.0, 0.0, 0.0)
    inward = [x, (-1.0, 0.0, 0.0)]
    lig = bridging.prepare("hydride")
    result = bridging.fit_bridge(_pair(2), [0, 1], lig, [0, 0], inward, [1.5, 1.5])
    assert result["closest"] is None and result["strained"]
    site = result["positions"][0]
    rerouted = bridging.fit_bridge(_pair(2, blocker=site), [0, 1], lig, [0, 0], inward, [1.5, 1.5])
    assert np.dot(site, rerouted["positions"][0]) < 0
    hydroxyl = bridging.prepare("hydroxide")
    fit = bridging.fit_bridge(_pair(4), [0, 1], hydroxyl, [0, 0], inward, [2, 2])
    np.testing.assert_allclose(fit["positions"][0], [0.0, 0.0, 0.0])
    assert fit["bridge_angles"] == pytest.approx([180.0])
    assert fit["positions"][1][0] == pytest.approx(0.0)
    ammonia = ligands.prepare("ammonia")[0]
    root = math.sqrt(3) / 2
    symmetric = ammonia.model_copy(
        update={"positions": [(0, 0, 0), (1, 0, 0), (-0.5, root, 0), (-0.5, -root, 0)]}
    )
    fit = bridging.fit_bridge(_pair(), [0, 1], symmetric, [0, 0], inward, [2.0, 2.0])
    assert np.isfinite(fit["positions"]).all()


def test_roll_search_and_stereochemical_hand():
    ligand = ligands.prepare("custom", "[O-]C(=O)[C@H](F)C", [0])[0]
    inputs = ([0, 1], ligand, [0, 2], [(0, 1, 0)] * 2, [2, 2])
    host = _pair()
    baseline = bridging.fit_bridge(host, *inputs)
    blocker = baseline["positions"][4]
    occupied = _pair(blocker=blocker)
    best = bridging.fit_bridge(occupied, *inputs)
    manual = bridging.fit_bridge(occupied, *inputs, baseline["best_roll"] - best["best_roll"])
    assert best["score"] < manual["score"] and manual["clashes"] and manual["cautions"]
    assert manual["closest"] < 1e-8
    np.testing.assert_allclose(manual["positions"], baseline["positions"], atol=1e-9)

    def volume(points):
        return np.linalg.det(np.asarray(points)[[1, 4, 5]] - points[3])

    for pose in (manual, best):
        assert volume(pose["positions"]) == pytest.approx(volume(ligand.positions))
        assert abs(volume(ligand.positions)) > 0.5


def test_equal_metal_and_donor_spans():
    lig = bridging.prepare("formate")
    length = math.dist(lig.positions[0], lig.positions[2])
    got = bridging.fit_bridge(_pair(length), [0, 1], lig, [0, 2], [(0, 1, 0)] * 2, [2.0, 2.0])
    assert got["rmsd"] == pytest.approx(0.0, abs=1e-6)
    assert got["distances"] == pytest.approx([2.0, 2.0])
    # Opposed targets still respect the two prescribed distances.
    ab = bridging.fit_bridge(
        _pair(length), [0, 1], lig, [0, 2], [(0, 1, 0), (0, -1, 0)], [2.0, 2.0]
    )
    assert ab["distances"] == pytest.approx([2.0, 2.0])


def test_three_distinct_donors_rigid_alignment():
    lig = ligands.prepare("custom", "N(CCN)(CCN)CCN", [3])[0]
    ids = [3, 6, 9]
    p = np.array(lig.positions)[ids]
    v = p - p.mean(axis=0)
    v /= np.linalg.norm(v, axis=1)[:, None]
    m = p + 2 * v
    exact = bridging.fit_bridge(_host(m), [0, 1, 2], lig, ids, -v, [2] * 3)
    assert exact["rmsd"] < 1e-8
    np.testing.assert_allclose(exact["positions"], lig.positions, atol=1e-8)
    reverse = np.array([-1.0, 1.0, 1.0])
    alternate = bridging.fit_bridge(_host(m * reverse), [0, 1, 2], lig, ids, -v * reverse, [2] * 3)
    converted = np.asarray(alternate["positions"])
    np.testing.assert_allclose(converted[ids], p * reverse, atol=1e-8)
    # Matching the mirrored target triangle keeps all other atoms on the
    # original side of the oriented donor plane.
    sign = np.linalg.det(p - lig.positions[0])
    assert abs(sign) > 0.01 and np.linalg.det(converted[ids] - converted[0]) == pytest.approx(sign)
    with pytest.raises(ConfigError, match="noncollinear"):
        g = _host([(-1, 0, 0), (0, 0, 0), (1, 0, 0)])
        bridging.fit_bridge(g, [0, 1, 2], lig, ids, [(0, 0, 1)] * 3, [2] * 3)
    with pytest.raises(ConfigError, match="stable rigid"):
        bridging.fit_bridge(_host(10 * m), [0, 1, 2], lig, ids, -v, [2] * 3)


def test_invalid_bridge_requests():
    lig = bridging.prepare("chloride")
    rays = [(0, 1, 0)] * 2
    for centers, donors in (([0], [0]), ([0, 0], [0, 0]), ([0, 1], [0, 1]), ([0, 1, 2], [0, 0, 1])):
        with pytest.raises(ConfigError):
            bridging.fit_bridge(_pair(), centers, lig, donors, rays, [2] * 2)
    for bad in ([(0, 0, 0)] * 2, [(1, 2)], [(float("nan"), 1, 1)] * 2, [("q", 2, 3)]):
        with pytest.raises(ConfigError):
            bridging.fit_bridge(_pair(), [0, 1], lig, [0, 0], bad, [2] * 2)
    with pytest.raises(ConfigError, match="coincident metal"):
        bridging.fit_bridge(_pair(0.1), [0, 1], lig, [0, 0], rays, [2] * 2)
    with pytest.raises(ConfigError, match="span"):
        bridging.fit_bridge(_pair(6), [0, 1], lig, [0, 0], rays, [2] * 2)
    with pytest.raises(ConfigError, match="separation"):
        bridging.fit_bridge(_pair(8), [0, 1], bridging.prepare("formate"), [0, 2], rays, [2] * 2)
