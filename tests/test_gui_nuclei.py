"""Exercise real authenticated cluster edits with independent geometry checks."""

from __future__ import annotations

import math
from functools import partial

import numpy as np
import pytest
from test_gui_catalyst import _client, _preview


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CHEMREFINE_HOME", str(tmp_path))
    return partial(_preview, _client())


@pytest.mark.parametrize(
    ("example", "charge", "geometry", "height"),
    [
        ("ferrocene", 0, "linear", 1.65),
        ("bisbenzene", 0, "linear", 1.70),
        ("zeise", -1, "square-planar", 1.80),
        ("arene-dimer", 0, "piano-stool", 1.70),
        ("pd-dimer", -2, "square-planar", None),
        ("paddlewheel", 0, "square-pyramidal", None),
        ("oxo-core", 7, "octahedral", None),
    ],
)
def test_starter_contact_geometry_and_charge(api, example, charge, geometry, height):
    draft = api("example", example=example)
    g, a = draft["graph"], draft["analysis"]
    xyz = np.asarray(g["positions"])
    assert draft["valid"] and draft["coordination_approval"] and draft["charge"] == charge
    assert all(m["geometry"] == geometry for m in a["centers"])
    assert api("inspect", draft)["analysis"] == a
    assert bool(g.get("haptic")) == (height is not None)
    for center in a["centers"]:
        point = xyz[center["center"]]
        for contact in center["contacts"]:
            positions = xyz[contact["atoms"]]
            mean = positions.mean(axis=0)
            assert contact["distance"] == pytest.approx(math.dist(mean, point))
            if contact["kind"] == "pi":
                face = contact["face"]
                assert face["height"] == pytest.approx(height)
                np.testing.assert_allclose(face["centroid"], mean, atol=1e-10)
                np.testing.assert_allclose(
                    face["distances"], np.linalg.norm(positions - point, axis=1)
                )
                assert face["slippage"] < 1e-9
        if geometry == "linear":
            assert center["angles"][0]["angle"] == pytest.approx(180, abs=1e-5)
    for pair in a["pairs"]:
        assert pair["distance"] == pytest.approx(math.dist(*xyz[pair["metals"]]))


def test_mixed_components_preserve_atom_ids_across_bridge_removal(api):
    ion = api("center", metal="Ru", multiplicity=1)
    mono = api("place", ion, ligand="chloride", selected=[1])
    pair = api("add-metal", mono, metal="Pd", offset=[3.3, 0, 0], geometry="square-planar")
    assert pair["graph"]["symbols"] == ["Ru", "Cl", "Pd"]
    assert pair["analysis"]["center"] == 2 and pair["layout"]["focus"] == 1
    assert pair["graph"].get("multiplicity") is None
    bridge = api("bridge", pair, partners=[0], ligand="chloride", rank=1)
    assert bridge["fit"]["sites"] == bridge["fit"]["choices"][1]["sites"]
    assert bridge["graph"]["dative"] == [[1, 0], [3, 2], [3, 0]] and bridge["charge"] == 2
    face = api("pi", bridge, ligand="ethene", roll=30, slip=0.3, tilt=-10, flip=True)
    assert face["fit"]["orientation"] == 30 and face["fit"]["flip"]
    assert face["fit"]["tilt"] == pytest.approx(10 + math.degrees(math.atan2(0.3, 1.8)))
    assert face["graph"]["haptic"] == [{"metal": 2, "atoms": [4, 5]}]
    assert face["analysis"]["contacts"] and len(face["analysis"]["components"]) == 3
    assert face["graph"]["positions"][:4] == bridge["graph"]["positions"]
    original = api("focus", face, target=0)
    assert original["graph"] == face["graph"] and original["layout"]["focus"] == 0
    assert original["coordination_approval"] != face["coordination_approval"]
    api("position", original, target=1, offset=[4, 0, 0], status=400)
    released = api("remove", original, remove_site=bridge["fit"]["sites"][1])
    assert released["mapping"] == [0, 1, 2, None, *range(3, 9)]
    assert released["graph"]["dative"] == [[1, 0]]
    assert released["graph"]["haptic"] == [{"metal": 2, "atoms": [3, 4]}]
    assert not released["analysis"]["bridges"] and released["charge"] == 3
    # A stale peer's binding table cannot be applied to the new graph.
    api("inspect", released, layout=original["layout"], status=400)
    moved = api("position", released, target=1, offset=[5, 1, -2])
    delta = np.subtract(moved["graph"]["positions"], released["graph"]["positions"])
    np.testing.assert_allclose(delta[:2], 0.0)
    np.testing.assert_allclose(delta[2:], np.tile([1.7, 1, -2], (7, 1)), atol=1e-10)
    assert moved["analysis"]["pairs"][0]["distance"] == pytest.approx(math.sqrt(30))


def test_reframe_manual_link_spin_and_drop(api):
    initial = api("center", metal="Fe")
    api("delete-metal", initial, status=400)
    second = api("add-metal", initial, metal="Co", offset=[2.8, 0, 0], order=1)
    turned = api("reframe", second, geometry="square-planar", rotation=[0, 90, 0])
    np.testing.assert_allclose(turned["layout"]["vectors"][0], [0, 0, -1], atol=1e-12)
    assert turned["analysis"]["centers"][0]["geometry"] == "octahedral"
    change = api("metal-link", turned, target=0, order=2)
    assert change["analysis"]["pairs"][0]["order"] == 2
    assert all(not m["contacts"] for m in change["analysis"]["centers"])
    no_link = api("metal-link", change, target=0, order=0)
    assert not no_link["graph"]["bonds"]
    new = api("state", no_link, oxidation=3, multiplicity=1)
    assert new["charge"] == 5 and new["analysis"]["electrons"] == 48
    assert new["graph"]["charges"] == [2, 3] and new["graph"]["multiplicity"] == 1
    assert new["approval"]
    assert not api("state", new, oxidation=3, multiplicity=2)["approval"]
    removed = api("delete-metal", new)
    assert removed["mapping"] == [0, None] and removed["layout"]["focus"] == 0
    assert removed["graph"]["symbols"] == ["Fe"] and removed["graph"].get("multiplicity") is None


def test_reassigning_loaded_center_preserves_geometry(api):
    before = api("example", example="zeise")
    api("reframe", before, rotation=[0, 90, 0], status=400)
    api("reframe", before, geometry="linear", status=400)
    after = api("reframe", before, geometry="octahedral")
    assert after["graph"] == before["graph"]
    assert after["layout"]["geometry"] == "octahedral"
    assert after["layout"]["occupied"].count(None) == 2
    restored = api("restore", graph=before["graph"], geometries=["square-planar"])
    assert restored["graph"] == before["graph"] and len(restored["analysis"]["contacts"]) == 4
    assert restored["analysis"]["angle_rms"] < 1e-6


def test_replace_mixed_contacts_and_reject_stale_requests(api):
    original = api("example", example="arene-dimer")
    a = original["analysis"]
    pi = next(r for r in a["contacts"] if r["kind"] == "pi")
    exchanged = api("pi", original, ligand="cp", remove_site=pi["site"], sites=[pi["site"]])
    assert exchanged["charge"] == -1 and len(exchanged["graph"]["haptic"]) == 2
    assert sum(i is None for i in exchanged["mapping"]) == 12
    first = a["bridges"][0]["bindings"]
    old = first[0]["donor"]
    swapped = api(
        "bridge",
        original,
        ligand="bromide",
        partners=[1],
        sites=[v["site"] for v in first],
        remove_site=first[0]["site"],
    )
    assert swapped["mapping"][old] is None
    assert swapped["graph"]["symbols"][-1] == "Br" and swapped["charge"] == 0
    assert len(swapped["analysis"]["bridges"]) == 2
    for action, invalid in (
        ("focus", {}),
        ("focus", {"target": 2}),
        ("metal-link", {"target": 0}),
        ("delete-metal", {}),
        ("position", {"target": 1}),
        ("bridge", {"ligand": "chloride", "partners": [0]}),
        ("pi", {"ligand": "cp", "sites": [0, 1]}),
        ("pi", {"ligand": "cp", "sites": [pi["site"]]}),
        ("restore", {"geometries": ["octahedral"]}),
    ):
        api(action, original, status=400, **invalid)
    assert api("inspect", original)["graph"] == original["graph"]
