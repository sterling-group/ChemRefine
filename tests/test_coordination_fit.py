"""Rigid placement correctness using geometric invariants and real catalyst ligands."""

from __future__ import annotations

import math
from itertools import combinations

import numpy as np
import pytest
from scipy.spatial.distance import pdist

from chemrefine.errors import ConfigError
from chemrefine.gui import ligands
from chemrefine.gui.app import create_app
from chemrefine.gui.coordination_fit import GEOMETRIES, fit_ligand
from chemrefine.gui.sketch import Graph


def _graph(symbols, positions, bonds=()):
    return Graph(
        symbols=list(symbols),
        positions=list(map(tuple, positions)),
        bonds=[(i, j, 1.0) for i, j in bonds],
    )


_X = (1.0, 0.0, 0.0)
_Y = (0.0, 1.0, 0.0)
_Z = (0.0, 0.0, 1.0)
_ORIGIN = (0.0, 0.0, 0.0)
_METAL = _graph(["Fe"], [(3.0, -4.0, 1.0)])
_CL = _graph(["Cl"], [_ORIGIN])
_PAIR = _graph(
    ["N", "N", "C"], [(-1.4, 0.0, 0.0), (1.4, 0.0, 0.0), (0.0, 1.4, 0.0)], [(0, 2), (1, 2)]
)


def test_regular_polyhedra_and_site_order():
    checks = {
        "linear": (2, 1),
        "bent": (2, 1),
        "trigonal-planar": (3, 3),
        "tetrahedral": (4, 6),
        "square-planar": (4, 4),
        "piano-stool": (4, 3),
        "trigonal-bipyramidal": (5, 6),
        "square-pyramidal": (5, 8),
        "octahedral": (6, 12),
        "trigonal-prismatic": (6, 9),
        "pentagonal-bipyramidal": (7, 5),
        "square-antiprismatic": (8, 16),
    }
    assert GEOMETRIES.keys() == checks.keys()
    for name, (n, edges) in checks.items():
        pts = np.array(GEOMETRIES[name])
        assert pts.shape == (n, 3)
        np.testing.assert_allclose(np.linalg.norm(pts, axis=1), 1, atol=1e-12)
        separations = pdist(pts)
        assert np.min(separations) > 1
        assert np.count_nonzero(np.isclose(separations, np.min(separations))) == edges
    for name in ("octahedral", "trigonal-bipyramidal", "pentagonal-bipyramidal"):
        np.testing.assert_allclose(GEOMETRIES[name][-2:], [_Z, (0.0, 0.0, -1.0)])
    assert np.dot(GEOMETRIES["bent"][0], GEOMETRIES["bent"][1]) == pytest.approx(-0.5)
    for a, b in combinations(GEOMETRIES["tetrahedral"], 2):
        assert np.dot(a, b) == pytest.approx(-1 / 3)


def test_monatomic_and_linear_donors_retain_internal_distances():
    attached = fit_ligand(_METAL, 0, _CL, [0], [(2.0, 0.0, 0.0)], [2.4])
    np.testing.assert_allclose(attached["positions"], [[5.4, -4.0, 1.0]])
    assert attached["closest"] is None and attached["direction_errors"] == [None]
    assert attached["clashes"] == 0 and attached["rmsd"] == 0
    co = _graph(["C", "O"], [(0.0, 1.0, 0.8), (0.0, -0.12, 0.8)], [(0, 1)])
    out = fit_ligand(_METAL, 0, co, [0], [_Z], [1.8])
    np.testing.assert_allclose(out["positions"], [[3.0, -4.0, 2.8], [3.0, -4.0, 3.92]])
    assert out["direction_errors"] == [0.0]
    # No defined substituent direction. Use the ligand extent for a stable frame.
    symmetric = _graph("NCF", [_ORIGIN, _X, (-1.0, 0.0, 0.0)], [(0, 1), (0, 2)])
    no_axis = fit_ligand(_METAL, 0, symmetric, [0], [_Y], [2.0])
    assert no_axis["direction_errors"] == [None]
    np.testing.assert_allclose(pdist(no_axis["positions"]), pdist(symmetric.positions))


def test_search_avoids_host_contacts_and_offsets_are_relative_to_best_pose():
    water = _graph("OHH", [_ORIGIN, (0.6, 0.8, 0.0), (0.6, -0.8, 0.0)], [(0, 1), (0, 2)])
    # The unrotated water lies in XY, too close to an existing ligand's hydrogen.
    host = _graph(["H", "Fe"], [(2.6, 2.2, 0.0), _ORIGIN])
    auto = fit_ligand(host, 1, water, [0], [_X], [2.0])
    assert auto["best_roll"] not in (0, 180)
    assert auto["alternatives"] == 24 and auto["orientation"] == 0.0
    forced = fit_ligand(host, 1, water, [0], [_X], [2.0], -auto["best_roll"])
    assert forced["orientation"] == -auto["best_roll"]
    assert forced["score"] > auto["score"] and forced["closest"] == pytest.approx(1.4)
    assert forced["clashes"] > auto["clashes"]
    np.testing.assert_allclose(pdist(auto["positions"]), pdist(forced["positions"]))


def test_bidentate_triangle_preserves_bite_and_flags_a_bad_twist():
    before = _PAIR.model_dump()
    pose = fit_ligand(_METAL, 0, _PAIR, [0, 1], [_X, _Y], [2.0, 2.0])
    assert pose["distances"] == pytest.approx([2.0, 2.0])
    assert pose["ideal_bites"] == pytest.approx([90.0])
    bite = math.degrees(2 * math.asin(2.8 / 4))
    assert pose["bite_angles"] == pytest.approx([bite])
    assert pose["angles"] == pytest.approx([(90 - bite) / 2] * 2)
    assert not pose["clashes"]
    flipped = fit_ligand(_METAL, 0, _PAIR, [0, 1], [_X, _Y], [2.0, 2.0], 180.0)
    assert flipped["score"] > pose["score"] and flipped["clashes"] == 1
    assert flipped["closest"] < 0.1
    np.testing.assert_allclose(flipped["positions"][:2], pose["positions"][:2], atol=1e-12)
    np.testing.assert_allclose(pdist(flipped["positions"]), pdist(_PAIR.positions))
    assert before == _PAIR.model_dump()


@pytest.mark.parametrize(
    ("lengths", "expected"),
    [
        ([2.0, 2.3], [2.0, 2.3]),
        ([1.0, 1.2], [1.3, 1.5]),
        ([4.0, 1.0], [3.9, 1.1]),
        ([1.0, 4.0], [1.1, 3.9]),
    ],
)
def test_asymmetric_and_impossible_donor_distances_report_the_actual_pose(lengths, expected):
    fit = fit_ligand(_METAL, 0, _PAIR, [0, 1], [_X, _Y], lengths)
    assert fit["distances"] == pytest.approx(expected)
    actual = np.array(fit["positions"][:2]) - _METAL.positions[0]
    np.testing.assert_allclose(np.linalg.norm(actual, axis=1), expected)
    assert np.linalg.norm(actual[0] - actual[1]) == pytest.approx(2.8)
    target = np.array([_X, _Y]) * np.array(lengths)[:, None]
    rms = np.sqrt(np.mean(np.sum((actual - target) ** 2, axis=1)))
    assert fit["rmsd"] == pytest.approx(rms)


def test_mirror_fit_respects_handedness_and_detects_mismatch():
    sites = GEOMETRIES["tetrahedral"]
    pos = 2 * np.array(sites)
    ligand = _graph("NNNN", pos)
    proper = fit_ligand(_METAL, 0, ligand, [0, 1, 2, 3], sites, [2.0] * 4)
    assert proper["rmsd"] < 1e-12
    mirrored = fit_ligand(_METAL, 0, ligand, [1, 0, 2, 3], sites, [2.0] * 4)
    assert mirrored["rmsd"] > 1 and mirrored["score"] > proper["score"]
    final = np.array(mirrored["positions"])
    np.testing.assert_allclose(pdist(pos), pdist(final))
    assert np.linalg.det(final[1:] - final[0]) == pytest.approx(np.linalg.det(pos[1:] - pos[0]))


def test_degeneracies_do_not_produce_a_misleading_fit(monkeypatch):
    linear = _graph("NNN", [_ORIGIN, _Y, (0.0, -1.0, 0.0)])
    with pytest.raises(ConfigError, match="single line"):
        fit_ligand(_METAL, 0, linear, [0, 1, 2], [_X, _Y, _Z], [2.0] * 3)
    coincident = _graph("NN", [_X, _X])
    with pytest.raises(ConfigError, match="noncoincident"):
        fit_ligand(_METAL, 0, coincident, [0, 1], [_X, _Y], [2.0, 2.0])
    # A central extra donor on a regular triangle maps directly onto the metal.
    triple = GEOMETRIES["trigonal-planar"]
    planar = _graph("NNNN", [*triple, _ORIGIN])
    with pytest.raises(ConfigError, match="metal center"):
        fit_ligand(
            _METAL, 0, planar, [0, 1, 2, 3], GEOMETRIES["square-planar"], [1.0, 1.0, 1.0, 1.0]
        )

    def fail_svd(*_):
        raise np.linalg.LinAlgError("SVD")

    monkeypatch.setattr(np.linalg, "svd", fail_svd)
    with pytest.raises(ConfigError, match="stable"):
        fit_ligand(_METAL, 0, planar, [0, 1, 2], triple, [2.0] * 3)


@pytest.mark.parametrize(
    ("ids", "rays", "lengths", "roll"),
    [
        ([], [], [], 0.0),
        ([0, 0], [_X, _Y], [2.0, 2.0], 0.0),
        ([0, 1], [_X, _X], [2.0, 2.0], 0.0),
        ([0, 1], [_X, _Y], [2.0], 0.0),
        ([0, 1], [_X, (_X[0],)], [2.0, 2.0], 0.0),
        ([0, 1], [_X, _ORIGIN], [2.0, 2.0], 0.0),
        ([0, 1], [_X, _Y], [2.0, math.inf], 0.0),
        ([0, 2], [_X, _Y], [-2.0, 2.0], 0.0),
        ([0, 1], [_X, _Y], [2.0, 2.0], math.nan),
        ([0, 1, 2], [_X, _Y, _Z], [2.0, 2.0, 2.0], 5.0),
    ],
)
def test_bad_placement_requests(ids, rays, lengths, roll):
    with pytest.raises(ConfigError):
        fit_ligand(_METAL, 0, _PAIR, ids, rays, lengths, roll)


@pytest.mark.parametrize(
    ("ligand", "geometry", "length", "limit"),
    [
        ("chloride", "linear", 2.32, 0.001),
        ("en", "square-planar", 2.05, 0.3),
        ("en", "tetrahedral", 2.05, 0.65),
        ("bpy", "octahedral", 2.05, 0.4),
        ("terpy", "octahedral", 2.05, 0.45),
        ("dppe", "square-planar", 2.3, 0.6),
    ],
)
def test_real_chelate_seeds(ligand, geometry, length, limit):
    with create_app(token="test", desktop=True).app_context():
        row = next(v for v in ligands.library() if v["id"] == ligand)
        donors = row["donors"]
        site = GEOMETRIES[geometry][: len(donors)]
        candidates = ligands.prepare(ligand)
        fits = [fit_ligand(_METAL, 0, g, donors, site, [length] * len(donors)) for g in candidates]
    best = min(range(len(fits)), key=lambda i: fits[i]["score"])
    pose = fits[best]
    assert pose["rmsd"] < limit and pose["clashes"] == 0
    assert all(v < 18 for v in pose["angles"])
    np.testing.assert_allclose(
        pdist(pose["positions"]), pdist(candidates[best].positions), atol=1e-9
    )


@pytest.mark.parametrize("element", ["O", "S", "Se"])
def test_singly_connected_chalcogen_uses_a_bent_guide(element):
    donor = _graph([element, "H"], [_ORIGIN, _X], [(0, 1)])
    fit = fit_ligand(_METAL, 0, donor, [0], [_Z], [2.0], 45.0)
    site, end = np.array(fit["positions"])
    np.testing.assert_allclose(site, [3.0, -4.0, 3.0])
    assert np.dot(end - site, _Z) == pytest.approx(0.5)
    assert fit["direction_errors"][0] == pytest.approx(0.0, abs=1.0e-6)
