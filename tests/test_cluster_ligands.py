"""Integration of compact metal indices, atom IDs, site occupancy and rigid poses."""

from __future__ import annotations

import math

import numpy as np
import pytest
from flask import Flask
from scipy.spatial.distance import pdist

from chemrefine.errors import ConfigError
from chemrefine.gui import bridging, hapticity, sketch
from chemrefine.gui import cluster_ligands as cl
from chemrefine.gui import coordination as co

_ZERO = (0.0, 0.0, 0.0)


@pytest.fixture(autouse=True)
def session():
    app = Flask("cluster")
    app.extensions["catalog_review_key"] = b"local-preview"
    with app.app_context():
        yield


def _host(symbol="Ru", geometry="octahedral", rotation=_ZERO):
    ion = sketch.Graph(symbols=[symbol], charges=[2], positions=[_ZERO], multiplicity=1, bonds=[])
    return ion, co.active([cl.frame(geometry, rotation)], 0)


def _pair():
    host, layout = _host("Cu")
    return cl.add_metal(host, layout, "Cu", 2, "octahedral", (2.64, 0.0, 0.0), _ZERO, 0)[:2]


def test_rotated_frames_bond_updates_and_focused_displacement():
    g, layout = _host("Fe", "square-planar", (0.0, 0.0, 90.0))
    np.testing.assert_allclose(layout.vectors[0], [0, 1, 0], atol=1e-12)
    assert layout.occupied == [None] * 4
    second, g2, notes = cl.add_metal(
        g, layout, "Co", 3, "linear", (-3.0, 0.0, 1.0), (0.0, 90.0, 0.0), 2
    )
    assert not notes and second.multiplicity is None
    assert second.bonds == [(0, 1, 2.0)] and g2.focus == 1 and second.charges == [2, 3]
    np.testing.assert_allclose(g2.vectors[0], [0, 0, -1], atol=1e-12)
    # Removing and replacing metal links never consumes any sphere sites.
    third, g3, notes = cl.add_metal(second, g2, "Fe", 2, "linear", (0.0, 0.0, 1.5), _ZERO, 0)
    assert notes and third.positions[2] == (-3.0, 0.0, 2.5) and g3.focus == 2
    changed = cl.link(third, g3, 0, 1)
    assert sorted(changed.bonds) == [(0, 1, 2.0), (2, 0, 1.0)]
    changed = cl.link(changed, g3, 0, 3)
    assert changed.bonds == [(0, 1, 2.0), (2, 0, 3.0)]
    dropped = cl.link(changed, g3, 0, 0)
    assert dropped.bonds == second.bonds
    report = co.analysis(dropped, g3)
    assert [p["order"] for p in report["pairs"]] == [2, 0, 0]
    assert all(not item["contacts"] for item in report["centers"])
    assert not g.bonds and len(g.symbols) == 1 and g.multiplicity == 1


def test_center_bounds_and_ordered_site_checks():
    g, layout = _host()
    with pytest.raises(ConfigError, match="angles"):
        cl.frame("octahedral", (0.0, 0.0, 361.0))
    for other in (None, 0, 2):
        with pytest.raises(ConfigError):
            cl.link(g, layout, other, 1)
    with pytest.raises(ConfigError, match="transition"):
        cl.add_metal(g, layout, "C", 0, "linear", (2.0, 0.0, 0.0), _ZERO, 0)
    with pytest.raises(ConfigError, match="displacement"):
        cl.add_metal(g, layout, "Fe", 0, "linear", _ZERO, _ZERO, 0)
    g, layout = _pair()
    with pytest.raises(ConfigError, match="overlaps"):
        cl.add_metal(g, layout, "Ru", 0, "linear", (-2.63, 0.0, 0.0), _ZERO, 0)
    for offset in range(6):
        g, layout, _ = cl.add_metal(g, layout, "Ru", offset, "linear", (2.0, 0.0, 0.0), _ZERO, 0)
    with pytest.raises(ConfigError, match="eight"):
        cl.add_metal(g, layout, "Ru", 2, "linear", (2.0, 0.0, 0.0), _ZERO, 0)


def test_auto_search_orders_reproducible_bridges_and_releases_both_sites():
    host, layout = _host("Pd", "square-planar", (0.0, 0.0, 45.0))
    g, layout, _ = cl.add_metal(
        host,
        layout,
        "Pd",
        2,
        "square-planar",
        (math.sqrt(2.0) * 2.35, 0.0, 0.0),
        (0.0, 0.0, 45.0),
        0,
    )
    before = layout.model_dump()
    a, table, f = cl.bridge(g, layout, "chloride", [0], [], [])
    assert f["fits"] == 16 and len(f["choices"]) == 6
    assert f["rmsd"] < 1e-8 and f["kind"] == "bridge"
    assert f["targets"] == [2.35, 2.35] and f["nuclei"] == [1, 0]
    assert f["donors"] == [2, 2]
    other, _, second = cl.bridge(g, layout, "chloride", [0], [], [], rank=1)
    assert f["choices"][1]["sites"] == second["sites"]
    assert f["sites"] != second["sites"] and layout.model_dump() == before
    assert not np.allclose(other.positions[2], a.positions[2])
    b, new, trial = cl.bridge(a, table, "chloride", [0], [], [])
    assert trial["rmsd"] < 1e-8 and not trial["clashes"]
    assert b.dative == [(2, 1), (2, 0), (3, 1), (3, 0)]
    analysis = co.analysis(b, new)
    assert len(analysis["components"]) == len(analysis["bridges"]) == 2
    for group in analysis["bridges"]:
        assert group["angles"][0]["angle"] == pytest.approx(90.0)
        assert group["nuclei"] == [0, 1] and group["charge"] == -1
    deleted, released, mapping = co.drop(b, new, {2})
    assert mapping == [0, 1, None, 2] and deleted.dative == [(2, 1), (2, 0)]
    for k, slot in zip(f["nuclei"], f["sites"], strict=True):
        assert released.ordered()[k].occupied[slot] is None
    assert len(co.analysis(deleted, released)["bridges"]) == 1


def test_ordered_custom_bridge_donors_not_duplicated():
    g, layout = _pair()
    ligand = bridging.prepare("acetate")
    before = ligand.model_dump()
    final, updated, fit = cl.bridge(
        g, layout, "sketch", [0], [1, 1], [1.96], source=ligand, donors=[2, 0], roll=15.0
    )
    assert fit["donors"] == [4, 2] and fit["distances"] == pytest.approx([1.96] * 2)
    assert final.dative == [(4, 1), (2, 0)] and final.positions[:2] == g.positions
    np.testing.assert_allclose(pdist(final.positions[2:]), pdist(ligand.positions), atol=1e-9)
    assert ligand.model_dump() == before
    report = co.analysis(final, updated)
    assert report["bridges"][0]["angles"] == [] and report["bridges"][0]["charge"] == -1
    assert len(final.symbols) == len(ligand.symbols) + 2
    h = bridging.prepare("hydride")
    _, _, single = cl.bridge(g, layout, "sketch", [0], [], [], source=h, donors=[0])
    assert single["donors"] == [2, 2] and single["targets"] == [2.1, 2.1]


def test_three_center_oxide_completes_distinct_shells():
    g, frames = _host("Fe")
    x = 1.9 * math.sqrt(3)
    g, frames, _ = cl.add_metal(g, frames, "Fe", 2, "octahedral", (x, 0.0, 0.0), _ZERO, 0)
    g, frames, _ = cl.add_metal(g, frames, "Fe", 2, "octahedral", (-x / 2, 2.85, 0.0), _ZERO, 0)
    product, layout, fit = cl.bridge(g, frames, "oxide", [1, 0], [], [])
    assert fit["nuclei"] == [2, 1, 0] and fit["fits"] == 24
    assert fit["donors"] == [3, 3, 3] and fit["targets"] == [1.9] * 3
    assert fit["bridge_angles"] == pytest.approx([120] * 3)
    data = co.analysis(product, layout)
    assert len(data["pairs"]) == 3 and len(data["bridges"]) == 1
    assert len(data["bridges"][0]["angles"]) == 3 and product.charges == [2, 2, 2, -2]
    assert all(len(item["contacts"]) == 1 for item in data["centers"])


def test_bridge_invalid_combinations_fail_before_attachment():
    g, frames = _pair()

    def checked(**kw):
        with pytest.raises(ConfigError):
            cl.bridge(
                g, frames, **{"code": "acetate", "partners": [0], "sites": [], "lengths": [], **kw}
            )

    checked(partners=[1])
    checked(sites=[1])
    checked(code="unknown")
    checked(code="sketch", source=bridging.prepare("acetate"), donors=[0, 9])
    checked(code="sketch", source=bridging.prepare("chloride"), donors=[0, 0, 0])
    checked(lengths=[1.0, 2.0, 3.0])
    checked(sites=[9, 2])
    checked(sites=[1, 1], rank=1)
    checked(code="chloride", lengths=[1.0])
    assert not g.dative and all(i is None for s in frames.ordered() for i in s.occupied)


def test_face_before_second_center_keeps_real_atom_indices_on_bridge():
    graph, frames = _host("Ru")
    first, frames, fit = cl.face(graph, frames, "benzene", 5)
    assert fit["kind"] == "pi" and fit["atoms"] == [1, 2, 3, 4, 5, 6]
    assert first.haptic and len(first.symbols) == 13 and first.haptic[0].metal == 0
    pair, frames, _ = cl.add_metal(first, frames, "Cr", 2, "linear", (4.0, 0.0, 0.0), _ZERO, 0)
    assert pair.haptic == first.haptic and co.metals(pair) == [0, 13]
    final, frames, b = cl.bridge(pair, frames, "chloride", [0], [None, 0], [2.35, 2.30])
    assert b["nuclei"] == [1, 0] and b["donors"] == [14, 14]
    assert final.dative == [(14, 13), (14, 0)] and final.haptic == pair.haptic
    assert co.analysis(final, frames)["pairs"][0]["metals"] == [0, 13]


def test_custom_pi_face_detects_nonplanarity_and_neighbor_clash():
    g, frames = _host("Fe", "linear")
    g, frames, _ = cl.add_metal(g, frames, "Fe", 2, "linear", (1.7, 0.0, 0.0), _ZERO, 0)
    source = hapticity.prepare("benzene")
    puckered = source.model_copy(
        update={
            "positions": [(x, y, 0.18 * (-1) ** i) for i, (x, y, _) in enumerate(source.positions)]
        }
    )
    final, updated, fit = cl.face(
        g, frames, "sketch", 1, source=puckered, atoms=list(range(6)), flip=True, roll=16.0
    )
    assert fit["height"] == pytest.approx(1.7) and fit["flip"]
    assert fit["clashes"] and 0.15 < fit["planarity"] < 0.25 and len(fit["cautions"]) == 2
    assert (
        final.haptic and final.haptic[0].metal == 1 and final.haptic[0].atoms == list(range(2, 8))
    )
    assert updated.occupied == [None, 2] and frames.occupied == [None, None]
    with pytest.raises(ConfigError, match="open site"):
        cl.face(final, updated, "cp", 1)
    _, _, auto = cl.face(g, frames, "cp", None, rank=0)
    assert auto["sites"] == [0] and not auto["clashes"] and len(auto["choices"]) == 2


def test_move_only_the_partner_and_its_terminal_ligands():
    g, layout = _pair()
    g, layout, face = cl.face(g, layout, "cp", 4, slip=0.15, tilt=10.0)
    assert face["hapticity"] == 5
    view = co.active(layout.ordered(), 0)
    report = co.analysis(g, view)
    with pytest.raises(ConfigError, match="different metal"):
        cl.position(g, view, 0, (1.5, 0.0, 0.0), report)
    next_g, notes = cl.position(g, view, 1, (5.0, 2.0, 0.4), report)
    assert not notes and next_g.positions[0] == g.positions[0]
    np.testing.assert_allclose(
        np.array(next_g.positions[1:]) - np.array(g.positions[1:]),
        np.tile([5.0 - 2.64, 2.0, 0.4], (11, 1)),
        atol=1e-10,
    )
    assert next_g.haptic == g.haptic
    _, notes = cl.position(g, view, 1, (1.3, 0.0, 0.0), report)
    assert notes
    joined, l2, _ = cl.bridge(g, view, "chloride", [1], [2, 2], [2.35])
    with pytest.raises(ConfigError, match="Detach"):
        cl.position(joined, l2, 1, (3.0, 0.0, 0.0), co.analysis(joined, l2))


def test_translation_rejects_coordinate_overflow_and_overlap():
    g, frames = _pair()
    view = co.active(frames.ordered(), 0)
    shifted = g.model_copy(update={"positions": [(9995.0, 0.0, 0.0), (9997.0, 0.0, 0.0)]})
    with pytest.raises(ConfigError, match="Recenter"):
        cl.position(shifted, view, 1, (10.0, 0.0, 0.0), co.analysis(shifted, view))
    triple, layout, _ = cl.add_metal(g, frames, "Fe", 2, "linear", (2.5, 0.0, 0.0), _ZERO, 0)
    for x in (0.0, 0.5):
        with pytest.raises(ConfigError, match="Overlapping"):
            cl.position(triple, layout, 1, (x - 5.14, 0.0, 0.0), co.analysis(triple, layout))
