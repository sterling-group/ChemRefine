"""Desktop figure preview and publication with real, disposable catalog revisions."""

from __future__ import annotations

import base64
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from catalog_samples import manifest

from chemrefine import portable_files
from chemrefine.catalog import Catalog
from chemrefine.catalog_models import ResultManifest, SourceFrame
from chemrefine.gui import figures
from chemrefine.gui.app import create_app
from chemrefine.quantities import HARTREE_TO_KCALMOL

_ROUTE = "/api/catalog/figure"
_SITE = "http://127.0.0.1:31405"
_HEADERS = {"X-ChemRefine-Token": "local", "Origin": _SITE}


def client(*, desktop=True):
    return create_app(token="local", desktop=desktop, heartbeat=lambda: None).test_client()


@pytest.fixture
def session(tmp_path, monkeypatch):
    """Start with one immutable cache snapshot and an empty export folder."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    db = Catalog(tmp_path / "archive")
    db.initialize()
    monkeypatch.setattr(figures, "default_root", lambda: db.root)
    water = manifest()
    stage = water.steps[0]
    original = stage.observations[0]
    # The occurrence index, rather than structure_id, distinguishes these observations.
    other = original.model_copy(
        update={"energy_hartree": -76.25, "imaginary_freqs": ((1, -115.0),)}
    )
    last = original.model_copy(
        update={
            "energy_hartree": -76.28,
            "positions_angstrom": ((0.0, 0.0, 0.0), (-0.24, 0.927, 0.0), (1.058, 0.0, 0.0)),
        }
    )
    stage = stage.model_copy(update={"observations": (original, other, last)})
    run = water.model_copy(update={"steps": (stage,)})
    db.ingest(run)
    folder = tmp_path / "Figures for paper"
    folder.mkdir()
    return client(), db, run.revision, folder


def pick(revision, index=0):
    return {"revision": revision, "step": 1, "index": index}


def reaction(revision):
    return {
        "kind": "reaction",
        "title": "Profile",
        "field": "energy_hartree",
        "unit": "kcal",
        "reference": "first",
        "paths": [
            {
                "name": "Path 1",
                "points": [
                    {**pick(revision, i), "label": label, "role": role}
                    for i, (label, role) in enumerate(
                        (("R", "reactant"), ("TS", "ts"), ("P", "product"))
                    )
                ],
            }
        ],
    }


def overlay(revision):
    return {
        "kind": "overlay",
        "title": "Molecular overlay",
        "fixed": pick(revision),
        "mobile": pick(revision, 2),
        "pair": [1, 2],
        "labels": True,
    }


def post(c, body, *, export=False, status=200):
    response = c.post(
        _ROUTE + ("/export" if export else ""), json=body, headers=_HEADERS, base_url=_SITE
    )
    assert response.status_code == status, response.text[:240]
    assert response.cache_control.no_store
    assert "PRIVATE" not in response.text
    return response.get_json()


def publish(spec, preview, folder, fmt="all"):
    return {
        "spec": spec,
        "folder": str(folder),
        "format": fmt,
        "approval": preview["approval"],
        "confirm": True,
    }


@pytest.mark.parametrize("path", [_ROUTE, _ROUTE + "/export"])
def test_desktop_origin_and_payload_guards(session, path):
    c, _, rev, folder = session
    body = {"spec": reaction(rev)}
    assert c.post(path, json=body, base_url=_SITE).status_code == 401
    assert c.get(path, base_url=_SITE, headers=_HEADERS).status_code == 405
    for cli, request_path, changes in (
        (client(desktop=False), path, {}),
        (c, path, {"headers": {"X-ChemRefine-Token": "local"}}),
        (c, path, {"headers": dict(_HEADERS, Origin="https://other.invalid")}),
        (c, path, {"base_url": "http://localhost:31405"}),
        (c, path, {"environ_overrides": {"REMOTE_ADDR": "192.0.2.1"}}),
        (c, path + "?x=1", {}),
        (c, path, {"content_type": "text/plain"}),
        (c, path, {"data": "PRIVATE" * 11000}),
        (c, path, {"data": ""}),
        (c, path, {"data": "{"}),
    ):
        args = {
            "data": json.dumps(body),
            "content_type": "application/json",
            "headers": _HEADERS,
            "base_url": _SITE,
        }
        response = cli.post(request_path, **{**args, **changes})
        assert response.status_code == 400
        assert "PRIVATE" not in response.text
    assert not list(folder.iterdir())


def test_reject_untrusted_payloads_missing_records_and_invalid_selectors(session):
    c, _, rev, folder = session
    spec = reaction(rev)
    bad_inputs: tuple[dict, ...] = (
        {},
        dict(spec, kind="PRIVATE"),
        dict(spec, title="PRIVATE\nline"),
        dict(spec, unit="eV"),
        dict(spec, paths=[]),
        dict(spec, points=[{"value": 12}]),
        dict(spec, folder=str(folder)),
        reaction("f" * 64),
        dict(overlay(rev), mobile=pick(rev, 42)),
        dict(overlay(rev), fixed=dict(pick(rev), step=2)),
        dict(overlay(rev), mapping=[1, True, 3]),
        dict(overlay(rev), positions_angstrom=[]),
    )
    for bad in bad_inputs:
        post(c, {"spec": bad}, status=400)
    assert not list(folder.iterdir())


def test_reaction_export_is_explicit_traceable_and_never_overwrites(session, monkeypatch):
    c, db, rev, folder = session
    spec = reaction(rev)
    before = db.bundle(rev)
    preview = post(c, {"spec": spec})
    assert len(preview["spots"]) == 3
    assert not list(folder.iterdir())
    assert db.bundle(rev) == before
    uri, body = preview["image"].split(",", 1)
    assert uri == "data:image/svg+xml;base64"
    svg = base64.b64decode(body, validate=True)
    assert b"<svg" in svg and b"Profile" in svg
    req = publish(spec, preview, folder)
    exported = post(c, req, export=True)
    path = Path(exported["path"])
    assert path.parent == folder and portable_files.is_private(path, directory=True)
    assert set(exported["files"]) == {
        "reaction." + ext for ext in ("svg", "png", "pdf", "csv", "json")
    }
    assert set(exported["files"]) == {p.name for p in path.iterdir()}
    assert all(portable_files.is_private(p, directory=False) for p in path.iterdir())
    assert (path / "reaction.svg").read_bytes() == svg
    assert (path / "reaction.pdf").read_bytes().startswith(b"%PDF-")
    assert (path / "reaction.png").read_bytes().startswith(b"\x89PNG")
    sidecar = json.loads((path / "reaction.json").read_bytes())
    assert sidecar["version"] == "chemrefine.figure/1"
    assert sidecar["spec"]["paths"] == spec["paths"]
    assert sidecar["result"] == preview["result"]
    assert str(folder) not in str(sidecar) and preview["approval"] not in str(sidecar)
    with (path / "reaction.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [r["role"] for r in rows] == ["reactant", "ts", "product"]
    assert [r["observation_index"] for r in rows] == ["0", "1", "2"]
    assert all(r["revision"] == rev and r["step"] == "1" for r in rows)
    assert float(rows[1]["energy_hartree"]) == -76.25
    assert float(rows[1]["forward_barrier"]) == pytest.approx(0.02 * HARTREE_TO_KCALMOL)
    assert float(rows[2]["net_change"]) == pytest.approx(-0.01 * HARTREE_TO_KCALMOL)
    assert float(rows[2]["relative"]) == pytest.approx(-0.01 * HARTREE_TO_KCALMOL)
    # A collision must leave even an existing file with a matching name untouched.
    marker = path / "reaction.svg"
    marker.write_bytes(b"original")
    collision = path.name.split("-")[-1]
    monkeypatch.setattr(figures, "secrets", SimpleNamespace(token_hex=lambda _: collision))
    post(c, dict(req, format="svg"), export=True, status=400)
    assert marker.read_bytes() == b"original"
    assert db.bundle(rev) == before


def test_export_binds_exact_projection_to_session_and_verified_inputs(session):
    c, _, rev, folder = session
    spec = reaction(rev)
    reviewed = post(c, {"spec": spec})
    req = publish(spec, reviewed, folder, "svg")
    for change in (
        {"spec": dict(spec, title="Renamed")},
        {"spec": dict(spec, unit="kj")},
        {"approval": "7" * 64},
        {"confirm": False},
        {"confirm": 1},
        {"format": "../file"},
        {"folder": "relative"},
        {"folder": str(folder / "missing")},
        {"folder": "bad\0location"},
        {"image": "PRIVATE"},
        {"result": reviewed["result"]},
    ):
        post(c, {**req, **change}, export=True, status=400)
    post(client(), req, export=True, status=400)
    assert not list(folder.iterdir())


def test_manual_mapping_is_explicit_and_exports_real_geometry_deltas(session):
    c, db, rev, folder = session
    spec = overlay(rev)
    post(c, {"spec": spec}, status=400)
    spec.update(mapping=[1, 3, 2])
    post(c, {"spec": spec}, status=400)
    spec.update(confirm_mapping=True)
    post(c, {"spec": dict(spec, mapping=[2, 1, 3])}, status=400)
    preview = post(c, {"spec": spec})
    result = preview["result"]
    assert result["correspondence"] == "reviewed" and not preview["spots"]
    assert result["distance"]["delta"] == pytest.approx(0.1)
    assert result["rmsd"] > 0
    req = publish(spec, preview, folder, "svg")
    post(c, dict(req, spec=dict(spec, yaw=20.0)), export=True, status=400)
    post(c, dict(req, spec=dict(spec, mapping=[1, 2, 3])), export=True, status=400)
    assert not list(folder.iterdir())
    path = Path(post(c, req, export=True)["path"])
    assert {p.name for p in path.iterdir()} == {"overlay.svg", "overlay.json", "overlay.csv"}
    assert (path / "overlay.svg").read_bytes() == base64.b64decode(preview["image"].split(",")[1])
    assert json.loads((path / "overlay.json").read_bytes())["result"] == result
    with (path / "overlay.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [int(r["current_row"]) for r in rows] == [1, 3, 2]
    for i, r in enumerate(rows):
        assert int(r["reference_row"]) == i + 1 and r["element"] == result["symbols"][i]
        assert float(r["shift_angstrom"]) == pytest.approx(result["displacements"][i])
        for j, axis in enumerate("xyz"):
            delta = result["aligned"][i][j] - result["reference"][i][j]
            assert float(r[f"d{axis}_angstrom"]) == pytest.approx(delta)
    assert db.verify()["runs"] == 1


def scientific(key, source, order):
    """A fresh publication retaining atom IDs and its exact original input frame."""
    base = manifest(run_id=key * 32)
    stage = base.steps[0]
    water = stage.observations[0]
    frame = SourceFrame(
        structure_id="0",
        source_digest=source * 64,
        source_index=0,
        atom_ids=("O", "H1", "H2"),
        authored_atom_ids=True,
        symbols=water.symbols,
        positions_angstrom=water.positions_angstrom,
        charge=0,
        multiplicity=1,
    )
    observed = water.model_copy(
        update={
            "atom_ids": tuple(frame.atom_ids[i] for i in order),
            "source_rows": order,
            "positions_angstrom": tuple(frame.positions_angstrom[i] for i in order),
            "evaluation_id": key * 64,
            "xyz_sha256": "1" * 64,
            "output_sha256": "2" * 64,
        }
    )
    final = stage.model_copy(update={"observations": (observed,)})
    model = base.model_copy(
        update={"evidence": "scientific", "frames": (frame,), "steps": (final,)}
    )
    return ResultManifest.model_validate_json(model.model_dump_json())


def test_auto_mapping_needs_the_same_source_not_merely_the_same_ids(session):
    c, db, _, folder = session
    fixed = scientific("b", "f", (0, 1, 2))
    moved = scientific("c", "f", (0, 2, 1))
    other = scientific("d", "e", (0, 2, 1))
    for snapshot in (fixed, moved, other):
        db.ingest(snapshot)
    spec = dict(overlay(fixed.revision), mobile=pick(moved.revision))
    result = post(c, {"spec": spec})["result"]
    assert result["correspondence"] == "source IDs" and result["mapping"] == [1, 3, 2]
    assert result["rmsd"] == pytest.approx(0, abs=1e-12)
    post(c, {"spec": dict(spec, mobile=pick(other.revision))}, status=400)
    assert not list(folder.iterdir())


def test_export_reopens_archive_after_review(session):
    """A signed preview cannot be used as a substitute for the underlying records."""
    c, db, rev, folder = session
    spec = reaction(rev)
    req = publish(spec, post(c, {"spec": spec}), folder, "pdf")
    (db.root / "manifests" / rev).write_text("{}", encoding="utf-8")
    post(c, req, export=True, status=400)
    assert not list(folder.iterdir())
