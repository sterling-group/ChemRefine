"""Geometry drafts, archived identity and explicit file exports with no solver process."""

from __future__ import annotations

import base64
import copy
import json
import math
from pathlib import Path
from typing import Any

import pytest
from catalog_samples import manifest
from test_gui_figures import scientific

from chemrefine.catalog import Catalog
from chemrefine.catalog_models import ResultManifest
from chemrefine.errors import ConfigError
from chemrefine.gui import geometry as geo
from chemrefine.gui.app import create_app

SITE = "http://127.0.0.1:30172"
HEAD = {"Origin": SITE, "X-ChemRefine-Token": "local"}
H2O: dict[str, Any] = {
    "symbols": ["O", "H", "H"],
    "positions": [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
    "charge": 0,
    "multiplicity": 1,
}
DRAFT = {
    "source": {"frames": [H2O]},
    "index": 0,
    "title": "H2O draft",
    "rules": [],
    "pitch": 20,
    "yaw": 45,
    "labels": True,
}


@pytest.fixture
def client(monkeypatch, tmp_path):
    """Use private test storage for catalog and Matplotlib metadata."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "config"))
    monkeypatch.setattr(geo, "default_root", lambda: tmp_path / "archive")
    return create_app(token="local", desktop=True).test_client()


def post(client, route, payload, status=200):
    response = client.post("/api/geometry/" + route, base_url=SITE, headers=HEAD, json=payload)
    assert response.status_code == status, response.text[:180]
    assert response.cache_control.no_store
    return response.get_json()


def test_desktop_gate(client):
    raw = {"frames": [H2O]}
    for extra in [
        {},
        {"headers": {"X-ChemRefine-Token": "local"}},
        {"headers": dict(HEAD, Origin="https://external.example")},
        {"headers": HEAD, "query_string": "foo=1"},
    ]:
        r = client.post("/api/geometry/track", json=raw, base_url=SITE, **extra)
        assert r.status_code == (400 if extra else 401)
    post(client, "track", {}, 400)
    post(
        client,
        "track",
        {"frames": [H2O], "pick": {"revision": "0" * 64, "step": 1, "index": 0}},
        400,
    )
    post(client, "track", {"frames": [H2O], "command": "anything"}, 400)


def test_motion_has_reviewed_order_and_does_not_create_files(client, tmp_path):
    changed = copy.deepcopy(H2O)
    changed["positions"][1] = [1.6, 0, 0]
    raw: dict[str, Any] = {"frames": [H2O, changed, H2O]}
    post(client, "track", raw, 400)
    raw["reviewed_order"] = True
    r = post(client, "track", raw)
    assert r["ids"] is None
    assert not r["frames"][0]["changes"]
    assert r["frames"][1]["changes"] == [
        {"rows": [1, 2], "gained": False, "before": 1.0, "after": 1.6}
    ]
    assert r["frames"][2]["changes"] == [
        {"rows": [1, 2], "gained": True, "before": 1.6, "after": 1.0}
    ]
    assert not list(tmp_path.glob("ChemRefine-geometry-*"))
    post(
        client,
        "track",
        {"frames": [H2O, dict(H2O, symbols=["H", "H", "O"])], "reviewed_order": True},
        400,
    )
    for bad in [
        dict(H2O, symbols=["X", "H", "H"]),
        dict(H2O, positions=[[0, 0, 0]] * 3),
        dict(H2O, positions=[[0, 0, 0]]),
    ]:
        post(client, "track", {"frames": [bad]}, 400)


def test_persistent_id_matching_reorders_atoms_and_preserves_original_rows(client):
    db = Catalog(geo.default_root())
    db.initialize()
    first = scientific("a", "e", (0, 1, 2))
    moved = scientific("a", "e", (0, 2, 1))
    second = moved.steps[0].model_copy(update={"number": 2})
    combined = first.model_copy(update={"steps": (first.steps[0], second)})
    value = ResultManifest.model_validate_json(combined.model_dump_json())
    db.ingest(value)
    key = {"pick": {"revision": value.revision, "step": 1, "index": 0}}
    report = post(client, "track", key)
    a, b = report["frames"]
    assert report["ids"] == ["O", "H1", "H2"]
    assert a["positions"] == b["positions"]
    assert a["source_order"] == [1, 2, 3] and b["source_order"] == [1, 3, 2]
    assert not b["changes"]
    key["pick"]["step"] = 2
    assert post(client, "track", key)["start"] == 1
    old = manifest(run_id="b" * 32)
    db.ingest(old)
    key["pick"] = {"revision": old.revision, "step": 1, "index": 0}
    post(client, "track", key, 400)
    assert post(client, "track", dict(key, reviewed_order=True))["ids"] is None


def test_constraint_copy_confirm_and_publication_outputs(client, tmp_path):
    new = dict(DRAFT, rules=[{"rows": [1]}, {"rows": [1, 2], "target": 1.2}])
    r = post(client, "draft", new)
    assert r["constraints"] == "$freeze\nxyz 1\n$set\ndistance 1 2 1.2\n"
    assert r["frame"]["positions"] == [[0, 0, 0], [1.2, 0, 0], [0, 1, 0]]
    assert H2O["positions"][1] == [1, 0, 0]
    target = dict(new, approval=r["approval"], confirm=True, folder=str(tmp_path))
    changes: list[dict[str, Any]] = [
        {"confirm": 1},
        {"confirm": False},
        {"title": "Other"},
        {"rules": []},
        {"folder": "relative"},
        {"yaw": 0},
    ]
    for change in changes:
        post(client, "save", {**target, **change}, 400)
    assert not list(tmp_path.glob("ChemRefine-geometry-*"))
    saved = Path(post(client, "save", target)["path"])
    assert saved.parent == tmp_path
    assert (saved / "geometry.svg").read_bytes() == base64.b64decode(r["image"].split(",")[1])
    assert (saved / "geometry.pdf").read_bytes().startswith(b"%PDF")
    assert (saved / "geometry.png").read_bytes().startswith(b"\x89PNG")
    assert (saved / "geometry.xyz").read_text().splitlines()[0] == "3"
    assert (saved / "constraints.txt").read_text() == r["constraints"]
    assert (saved / "contacts.csv").read_text().startswith("frame,row_a")
    meta = json.loads((saved / "tracking.json").read_text())
    assert meta["settings"]["frame"] == r["frame"] and "approval" not in meta["settings"]
    assert str(tmp_path) not in json.dumps(meta)
    assert post(client, "save", target)["path"] != str(saved)


@pytest.mark.parametrize(
    "rules",
    [
        [{"rows": [2]}, {"rows": [1, 2], "target": 1.5}],
        [{"rows": [1, 2]}, {"rows": [2, 1]}],
        [{"rows": [1, 2, 3], "target": 180}],
        [{"rows": [1, 1]}],
        [{"rows": [4]}],
        [{"rows": [1], "target": 1}],
        [{"rows": [1, 2], "target": 0}],
        [{"rows": [1, 2]}, {"rows": [3, 2], "target": 1.8}],
    ],
)
def test_bad_selection_or_conflicting_rules(client, rules):
    post(client, "draft", dict(DRAFT, rules=rules), 400)


def test_real_angle_and_signed_torsion(client):
    bent = post(client, "draft", dict(DRAFT, rules=[{"rows": [2, 1, 3], "target": 104.5}]))
    assert geo.Frame.model_validate(bent["frame"]).atoms().get_angle(1, 0, 2) == pytest.approx(
        104.5
    )
    f = {"symbols": ["H", "C", "C", "H"], "positions": [[0, 1, 0], [0, 0, 0], [1, 0, 0], [1, 0, 1]]}
    r = post(
        client,
        "draft",
        dict(DRAFT, source={"frames": [f]}, rules=[{"rows": [1, 2, 3, 4], "target": -60}]),
    )
    assert geo.Frame.model_validate(r["frame"]).atoms().get_dihedral(0, 1, 2, 3) == pytest.approx(
        300
    )
    with pytest.raises(ConfigError):
        geo.constrain(
            geo.Frame.model_validate(
                dict(f, positions=[[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]])
            ),
            [geo._Rule(rows=[1, 2, 3, 4], target=45)],
        )
    assert math.isfinite(r["frame"]["positions"][-1][2])
    post(client, "draft", dict(DRAFT, index=4), 400)
    post(client, "draft", dict(DRAFT, title="bad\nname"), 400)
    post(client, "draft", dict(DRAFT, unknown="OTHER"), 400)


def test_archive_limits_and_discontinuous_identity(client, monkeypatch):
    """Do not silently treat unrelated, periodic or reordered atoms as comparable."""
    record = scientific("a", "e", (0, 1, 2))
    base = record.steps[0].observations[0]
    chosen = geo._Source(pick=geo.Pick(revision=record.revision, step=1, index=0))

    def snapshot(rows, anchor=base):
        step = record.steps[0].model_copy(update={"observations": tuple(rows)})
        monkeypatch.setattr(
            geo.Pick,
            "read",
            lambda *args: (record.model_copy(update={"steps": (step,)}), step, anchor),
        )

    other = base.model_copy(update={"structure_id": "foreign"})
    periodic = base.model_copy(update={"pbc": (True, False, False)})
    snapshot(
        [
            base,
            other,
            periodic,
            base.model_copy(update={"atom_ids": ("O", "H1", "D")}),
            base.model_copy(update={"source_rows": (1, 2, 0)}),
            base.model_copy(update={"isotopes": (0, 2, 0)}),
        ]
    )
    report = geo.trajectory(chosen)
    assert report["skipped"] == 4 and len(report["frames"]) == 1
    snapshot([other])
    with pytest.raises(ConfigError, match="correspondence"):
        geo.trajectory(chosen)
    snapshot([periodic], periodic)
    with pytest.raises(ConfigError, match="isolated"):
        geo.trajectory(chosen)
    snapshot([base] * 501)
    with pytest.raises(ConfigError, match="frame limit"):
        geo.trajectory(chosen)


def test_bad_contact_counts_and_inconsistent_measurement(monkeypatch):
    """Avoid unbounded contact lists or silently moving a constrained atom."""
    dense = {"symbols": ["Cs"] * 20, "positions": [[i % 4, i // 4, 0] for i in range(20)]}
    with pytest.raises(ConfigError, match="dense"):
        geo._contacts(dense)
    water = geo.Frame.model_validate(H2O)
    contacts = iter([set(), {(1, i) for i in range(501)}])
    monkeypatch.setattr(geo, "_contacts", lambda row: next(contacts))
    with pytest.raises(ConfigError, match="Too many contacts"):
        geo.trajectory(geo._Source(frames=[water, water], reviewed_order=True))
    monkeypatch.setattr(geo, "_measure", lambda *_: None)
    with pytest.raises(ConfigError, match="Select a distance"):
        geo.constrain(water, [geo._Rule(rows=[1, 2], target=1.34)])


def test_contact_table_in_unconstrained_export(client, tmp_path):
    changed = copy.deepcopy(H2O)
    changed["positions"][1] = [1.6, 0, 0]
    source = {"frames": [H2O, changed, H2O], "reviewed_order": True}
    draft = dict(DRAFT, source=source, labels=False)
    preview = post(client, "draft", draft)
    approved = dict(draft, folder=str(tmp_path), approval=preview["approval"], confirm=True)
    destination = Path(post(client, "save", approved)["path"])
    assert not (destination / "constraints.txt").exists()
    text = (destination / "contacts.csv").read_text()
    assert "2,1,2,lost" in text and "3,1,2,gained" in text
    # Distant hydrogens and a heavy element exercise both label-space limits.
    frame: dict[str, Any] = {
        "symbols": ["H"] * 101 + ["Cs"],
        "positions": [[i * 0.42, 0, 0] for i in range(102)],
    }
    post(client, "draft", dict(DRAFT, source={"frames": [frame]}))
    frame["positions"][-1] = [130, 0, 0]
    post(client, "draft", dict(DRAFT, source={"frames": [frame]}))
