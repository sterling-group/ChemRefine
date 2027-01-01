"""Cross-center edits and evidence exports through the public desktop gate."""

from __future__ import annotations

import csv
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from test_gui_catalyst import _client, _post, _preview


@pytest.fixture
def desktop(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CHEMREFINE_HOME", str(tmp_path))
    return _client()


def test_second_metal_on_reverse_face_preserves_ligand_and_center_counts(desktop, tmp_path):
    base = _preview(desktop, "example", example="ferrocene")
    for bad in [[], [7], [0, 1]]:
        _preview(desktop, "cap-face", base, selected=bad, status=400)
    tilted = deepcopy(base)
    g = tilted["graph"]
    pos = np.array(g["positions"])
    pos[0] = pos[g["haptic"][0]["atoms"]].mean(axis=0) + np.array([0, 0, 2.5])
    g["positions"] = pos.tolist()
    _preview(desktop, "cap-face", tilted, selected=[0], status=400)
    result = _preview(
        desktop,
        "cap-face",
        base,
        selected=[1],
        metal="Ru",
        oxidation=2,
        geometry="piano-stool",
        height=1.7,
        roll=-28,
    )
    graph = result["graph"]
    assert len(graph["symbols"]) == 22 and graph["symbols"][-1] == "Ru"
    assert graph["positions"][:-1] == base["graph"]["positions"]
    assert result["charge"] == 2
    assert graph["haptic"][1]["atoms"] == graph["haptic"][2]["atoms"]
    assert result["layout"]["focus"] == 1 and result["layout"]["occupied"][3] is not None
    assert result["analysis"]["pairs"][0]["distance"] == pytest.approx(3.35)
    (bridge,) = result["analysis"]["bridges"]
    assert bridge["charge"] == -1 and bridge["angles"][0]["angle"] == pytest.approx(180.0)
    _preview(desktop, "cap-face", result, selected=[3], status=400)
    path = _post(
        desktop,
        "/api/sketch/export",
        {"graph": graph, "approval": result["approval"], "confirm": True, "folder": str(tmp_path)},
    )
    sdf = (Path(path["path"]) / "molecule.sdf").read_text()
    loaded = _post(desktop, "/api/sketch/import", {"format": "sdf", "text": sdf})
    assert loaded["graph"]["haptic"] == graph["haptic"]
    assert len(loaded["graph"]["symbols"]) == 22
    restored = _preview(
        desktop, "restore", graph=loaded["graph"], geometries=["linear", "piano-stool"]
    )
    assert len(restored["analysis"]["bridges"]) == 1
    released = _preview(desktop, "remove", result, remove_site=3)
    assert len(released["graph"]["symbols"]) == 12
    assert len(released["graph"]["haptic"]) == 1
    assert released["analysis"]["contacts"] == []
    assert len(released["analysis"]["centers"][0]["contacts"]) == 1


def test_multicenter_export_all_sites_and_cross_center_tampering(desktop, tmp_path):
    key = "arene-dimer"
    result = _preview(desktop, "example", example=key)
    body = {
        "folder": str(tmp_path),
        "confirm": True,
        "graph": result["graph"],
        "layout": result["layout"],
        "approval": result["coordination_approval"],
    }
    export = "/api/catalyst/export"
    wrong = deepcopy(body)
    wrong["layout"]["peers"][0]["occupied"].reverse()
    _post(desktop, export, wrong, 400)
    changed = deepcopy(body)
    changed["graph"]["haptic"][1]["atoms"].reverse()
    _post(desktop, export, changed, 400)
    assert not list(tmp_path.glob("ChemRefine-*"))
    saved = _post(desktop, export, body)
    output = Path(saved["path"])
    meta = json.loads((output / "coordination.json").read_text())
    assert meta["version"] == "chemrefine.coordination/2" and meta["charge"] == 0
    assert "hints" not in meta["graph"] and len(meta["analysis"]["components"]) == 6

    def rows(suffix):
        return list(csv.DictReader((output / ("coordination." + suffix)).read_text().splitlines()))

    contacts = rows("csv")
    assert len(contacts) == 8 and {int(r["metal"]) for r in contacts} == {1, 2}
    faces = [c for c in contacts if c["kind"] == "pi"]
    assert len(faces) == 2
    for f in faces:
        assert len(f["atoms"].split()) == len(f["atom_distances_A"].split()) == 6
        assert float(f["height_A"]) == pytest.approx(1.7)
    assert len(rows("angles.csv")) == 12
    (pair,) = rows("metals.csv")
    assert float(pair["declared_order"]) == 0
    assert float(pair["distance_A"]) == pytest.approx(2.4 * 2**0.5)
    links = rows("bridges.csv")
    assert len(links) == 2
    for link in links:
        assert int(link["charge"]) == -1 and int(link["mu"]) == 2
        assert float(link["metal_donor_metal_deg"]) == pytest.approx(90.0)


def test_restore_selects_shape_from_rays_not_just_contact_count(desktop):
    for example, expected in (
        ("arene-dimer", "piano-stool"),
        ("pd-dimer", "square-planar"),
        ("paddlewheel", "square-planar"),
        ("ferrocene", "linear"),
    ):
        original = _preview(desktop, "example", example=example)
        restored = _preview(desktop, "restore", graph=original["graph"])
        assert all(site["geometry"] == expected for site in restored["analysis"]["centers"])
        assert restored["graph"] == original["graph"]
    shaped = _preview(desktop, "reframe", original, geometry="linear")
    assert shaped["layout"]["labels"] == original["layout"]["labels"]


def test_face_contact_guard_uses_individual_distances(desktop):
    """A reasonable centroid distance alone cannot rule out one near-overlapping carbon."""
    ion = _preview(desktop, "center", metal="Fe", geometry="linear")
    face = _preview(desktop, "pi", ion, ligand="cp", height=1.0, slip=1.0, tilt=-45.0)
    assert min(face["fit"]["distances"]) < 1
    assert any("unusually short" in note for note in face["cautions"])
    _preview(desktop, "cap-face", face, selected=[face["fit"]["sites"][0]], status=400)
