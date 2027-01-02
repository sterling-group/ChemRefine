"""Real desktop electronic endpoints with deterministic local worker replies."""

from __future__ import annotations

import csv
import json
import xml.etree.ElementTree as ET
from copy import deepcopy
from pathlib import Path

import pytest
from PIL import Image

from chemrefine import portable_files
from chemrefine.gui import electronic_jobs
from chemrefine.gui.app import create_app
from chemrefine.quantities import HARTREE_TO_KCALMOL

_SITE = "http://127.0.0.1:45452"
_HEADERS = {"Origin": _SITE, "X-ChemRefine-Token": "session"}
_H2 = {
    "symbols": ["H", "H"],
    "positions": [[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]],
    "bonds": [[0, 1, 1.0]],
}
_PLAN = {
    "graph": _H2,
    "method": "HF",
    "basis": "STO-3G",
    "mode": "states",
    "multiplicities": [3, 1],
}
_TABLE = "index,occupation,energy_ha,spin\n0,2,-0.51,restricted\n1,0,0.1,restricted\n"


def _client():
    return create_app(token="session", desktop=True).test_client()


def _post(client, action, payload, status=200):
    url = "/api/" + (action if "/" in action else "electronic/" + action)
    r = client.post(url, json=payload, base_url=_SITE, headers=_HEADERS)
    assert r.status_code == status, r.text[:250]
    assert r.cache_control.no_store and "PRIVATE" not in r.text
    return r.get_json()


def _worker(_command, raw, version, _job):
    # Isolate only the numerical engine. Session handling, graph checks, approval,
    # selection, exchange analysis and export are all the application's real code.
    spec = json.loads(raw)
    response = {
        "engine": "Test",
        "engine_version": "1.0",
        "charge": spec["charge"],
        "cores": 2,
        "method": spec["method"],
        "basis": spec["basis"],
        "fmax_tolerance": 0.02,
        "atoms": len(spec["symbols"]),
        "electrons": 2,
        "ao_count": 2,
        "total_electrons": 2,
        "ecp": [],
        "grid_level": None,
        "timeout_s": 90,
        "scf_tolerance": 1e-9,
        "max_cycles": 100,
    }
    if version is None:
        return response
    assert version == "1.0"
    rows = []
    patterns = spec["patterns"]
    for idx, signs in enumerate(patterns or [[] for _ in spec["multiplicities"]]):
        mult = 1 + sum(signs) if signs else spec["multiplicities"][idx]
        positions = deepcopy(spec["positions"])
        trajectory = []
        if spec["relax"]:
            trajectory = [{"positions": deepcopy(positions), "energy": -0.97, "fmax": 0.4}]
            positions[-1][2] = 1.3
        energy = -1.1 + idx * 0.05
        if signs:
            energy = -2.0 + idx * 0.0002
        fmax = 0.01 if trajectory else None
        if trajectory:
            trajectory.append({"positions": positions, "energy": energy, "fmax": fmax})
        rows.append(
            {
                "positions": positions,
                "pattern": signs,
                "multiplicity": mult,
                "s2": (mult**2 - 1) / 4 if not signs else ((mult - 1) / 2) ** 2 + len(signs) / 2,
                "stable": True,
                "energy": energy,
                "fmax": fmax,
                "error": "",
                "populations": signs or [0.0] * len(positions),
                "table": None if signs else _TABLE,
                "trajectory": trajectory,
                "converged": True,
            }
        )
    return {**response, "rows": rows}


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CHEMREFINE_HOME", str(tmp_path))
    monkeypatch.setattr(electronic_jobs, "_command", lambda: ("mock",))
    monkeypatch.setattr(electronic_jobs, "_worker", _worker)
    c = _client()
    yield c
    c.application.extensions["electronic_jobs"].close()


def _run(client, plan=_PLAN):
    review = _post(client, "review", plan)
    msg = {**plan, "confirm": True, "approval": review["approval"]}
    run = _post(client, "start", msg)
    session = client.application.extensions["electronic_jobs"]
    assert session._get(run["id"])[1].done.wait(5)
    assert _post(client, "status", {"id": run["id"]})["phase"] == "complete"
    return {"id": run["id"]}


def _export(client, tmp_path, job):
    payload = {**job, "confirm": True, "folder": str(tmp_path)}
    out = _post(client, "export", payload)
    folder = Path(out["path"])
    assert folder.parent == tmp_path and portable_files.is_private(folder, directory=True)
    assert set(out["files"]) == {f.name for f in folder.iterdir()}
    assert all(portable_files.is_private(p) for p in folder.iterdir())
    return folder


def _figures(dest):
    assert (dest / "electronic.pdf").read_bytes().startswith(b"%PDF")
    assert ET.parse(dest / "electronic.svg").getroot().tag.endswith("svg")
    with Image.open(dest / "electronic.png") as image:
        assert image.width >= 4000 and image.info["dpi"][0] == pytest.approx(600, abs=0.1)
        image.verify()


@pytest.mark.parametrize(
    "action",
    [
        "review",
        "start",
        "recent",
        "status",
        "cancel",
        "results",
        "apply",
        "compare",
        "levels",
        "export",
    ],
)
def test_electronic_gate(client, action):
    url = "/api/electronic/" + action
    assert client.post(url, json={}, base_url=_SITE).status_code == 401
    assert (
        client.post(
            url, json={}, base_url=_SITE, headers={**_HEADERS, "Origin": "https://example.org"}
        ).status_code
        == 400
    )
    _post(client, action, {"file": "PRIVATE"}, 400)


def test_input_checks_precede_any_launch(client, monkeypatch):
    monkeypatch.setattr(electronic_jobs, "_command", lambda: pytest.fail("unexpected launch"))
    for graph in (
        dict(_H2, connectivity="inferred"),
        dict(_H2, positions=[[0, 0, 0], [0, 101, 0]]),
        {"symbols": ["C"], "positions": [[0, 0, 0]], "bonds": []},
        dict(_H2, positions=[[0, 0, 0], [0, 0, 0.1]]),
    ):
        _post(client, "review", dict(_PLAN, graph=graph), 400)
    for changes in (
        {"multiplicities": [1, 1]},
        {"multiplicities": [2]},
        {"centers": [0]},
        {"frozen": [0]},
        {"frozen": [0, 0], "relax": True},
        {"frozen": [2], "relax": True},
        {"frozen": [0, 1], "relax": True},
    ):
        _post(client, "review", _PLAN | changes, 400)
    patch: dict
    for patch in (
        {"relax": True},
        {"multiplicities": [1]},
        {"centers": []},
        {"centers": [0, 0]},
        {"centers": [1, 2]},
        {"spins": [1]},
    ):
        _post(client, "review", _exchange(2) | patch, 400)


def test_deferred_confirmation_and_session_history(client, tmp_path):
    assert _post(client, "recent", {}) == {"jobs": []}
    review = _post(client, "review", _PLAN)
    assert review["spec"]["multiplicities"] == [3, 1] and review["formula"] == "H2"
    assert _post(client, "recent", {}) == {"jobs": []}
    msg = {**_PLAN, "approval": review["approval"], "confirm": True}
    for patch in (
        {"confirm": 1},
        {"confirm": False},
        {"method": "B3LYP"},
        {"graph": dict(_H2, positions=[[0, 0, 0], [0, 0, 1.8]])},
    ):
        _post(client, "start", msg | patch, 400)
    _post(_client(), "start", msg, 400)
    job = _run(client)
    assert _post(client, "recent", {})["jobs"][0]["id"] == job["id"]
    assert _post(client, "cancel", job)["phase"] == "complete"
    _post(_client(), "results", job, 400)
    _post(client, "results", job | {"rows": ["PRIVATE"]}, 400)
    _post(client, "export", job | {"folder": str(tmp_path), "confirm": 1}, 400)
    for _ in range(8):
        _run(client)
    _post(client, "results", job, 400)
    assert len(_post(client, "recent", {})["jobs"]) == 8


def test_vertical_state_review_and_comparison(client, tmp_path):
    first = _run(client)
    other = _run(client, _PLAN | {"method": "PBE0"})
    assert _post(client, "compare", first | {"other": other["id"]})["values"][1][
        "current"
    ] == pytest.approx(0.05 * HARTREE_TO_KCALMOL)
    _post(client, "compare", first | {"other": first["id"]}, 400)
    relaxed = _run(client, _PLAN | {"relax": True})
    _post(client, "compare", first | {"other": relaxed["id"]}, 400)
    rows = _post(client, "results", first)
    assert rows["analysis"]["candidate"] == 3 and rows["rows"][0]["table"] is True
    select = {**first, "row": 1, "graph": _H2}
    data = _post(client, "levels", select)
    assert data["table"] == _TABLE
    diagram = _post(client, "frontier/analyze", {"text": _TABLE, "provenance": data["provenance"]})
    assert diagram["result"]["calculation"]["multiplicity"] == 1
    assert diagram["result"]["calculation"]["positions_angstrom"] == _H2["positions"]
    _post(client, "apply", select | {"row": 3}, 400)
    _post(client, "apply", select | {"graph": dict(_H2, positions=[[0, 0, 0], [0, 0, 2.1]])}, 400)
    dest = _export(client, tmp_path, first)
    _figures(dest)
    assert (dest / "electronic.row-1.orbitals.csv").read_text() == _TABLE
    raw = (dest / "electronic.json").read_text()
    assert "approval" not in raw and "hints" not in raw
    body = json.loads(raw)
    assert body["analysis"] == rows["analysis"]
    assert body["rows"][0]["table"] == _TABLE and body["units"]["energy"] == "hartree"


def test_relaxed_replay_frame_and_export(client, tmp_path, monkeypatch):
    job = _run(client, _PLAN | {"relax": True, "frozen": [0]})
    selected = _post(client, "apply", {**job, "row": 1, "graph": _H2})
    assert selected["changed_contacts"] == [[0, 1]]
    g = selected["report"]["graph"]
    assert g["multiplicity"] == 1 and g["bonds"] == _H2["bonds"]
    assert g["positions"] == [[0, 0, 0], [0, 0, 1.3]]
    dest = _export(client, tmp_path, job)
    _figures(dest)
    assert (dest / "electronic.row-1.xyz").read_text().count("charge=0") == 2
    data = list(csv.DictReader((dest / "electronic.trajectory.csv").read_text().splitlines()))
    assert len(data) == 4 and float(data[-1]["max_force_eV_angstrom"]) == 0.01
    session = client.application.extensions["electronic_jobs"]
    output = session.result(job["id"])
    output["rows"][0].update(converged=False, trajectory=[])
    monkeypatch.setattr(session, "result", lambda _job: output)
    partial = _export(client, tmp_path, job)
    _figures(partial)
    assert not (partial / "electronic.row-1.xyz").exists()


def test_metal_graph_reinspection_and_stale_site_order(client):
    draft = _post(client, "catalyst/preview", {"action": "example", "example": "arene-dimer"})
    plan = _PLAN | {
        "basis": "def2-SVP",
        "graph": draft["graph"],
        "layout": draft["layout"],
        "multiplicities": [1],
    }
    job = _run(client, plan)
    select = {**job, "row": 0, "graph": draft["graph"], "layout": draft["layout"]}
    applied = _post(client, "apply", select)
    assert applied["report"]["analysis"] == draft["analysis"]
    assert applied["report"]["coordination_approval"]
    assert applied["report"]["graph"]["haptic"] == draft["graph"]["haptic"]
    _post(client, "apply", dict(select, layout=None), 400)
    restored = _post(client, "results", job)
    assert "hints" not in restored["source"]["graph"]


def _exchange(n):
    return _PLAN | {
        "mode": "exchange",
        "multiplicities": [],
        "centers": list(range(n)),
        "spins": [1] * n,
        "graph": {
            "symbols": ["H"] * n,
            "positions": [[0.0, 0.0, i] for i in range(n)],
            "bonds": [],
        },
    }


def test_coupling_results_preserve_rows_and_assign_no_bs_projection(client, tmp_path, monkeypatch):
    job = _run(client, _exchange(3))
    other = _run(client, _exchange(3) | {"method": "PBE"})
    compare = _post(client, "compare", job | {"other": other["id"]})
    assert len(compare["values"]) == 3
    rows = _post(client, "results", job)
    assert rows["rows"][0]["table"] is False
    assert rows["analysis"]["exchange"]["rank"] == 4
    _post(client, "apply", job | {"row": 1, "graph": _exchange(3)["graph"]}, 400)
    dest = _export(client, tmp_path, job)
    _figures(dest)
    pairs = list(csv.DictReader((dest / "electronic.exchange.csv").read_text().splitlines()))
    assert len(pairs) == 3 and pairs[0]["atom_i"] == "1" and pairs[0]["atom_j"] == "2"
    levels = list(csv.DictReader((dest / "electronic.levels.csv").read_text().splitlines()))
    assert sum(int(level["degeneracy"]) for level in levels) == 8
    session = client.application.extensions["electronic_jobs"]
    output = session.result(job["id"])
    other_result = session.result(other["id"])
    monkeypatch.setattr(
        session, "result", lambda item: output if item == job["id"] else other_result
    )
    output["rows"][1]["populations"] = [0.0, 0.0, 0.0]
    assert "incomplete" in _post(client, "compare", job | {"other": other["id"]}, 400)["error"]
    bad = _export(client, tmp_path, job)
    _figures(bad)
    assert len((bad / "electronic.exchange.csv").read_text().splitlines()) == 1
    for row in output["rows"]:
        row["converged"] = False
    assert "incomplete" in _post(client, "compare", job | {"other": other["id"]}, 400)["error"]
    no_result = _export(client, tmp_path, job)
    assert not (no_result / "electronic.png").exists()


def test_bad_worker_rows_or_stale_identity_never_apply(client, monkeypatch):
    job = _run(client, _PLAN | {"relax": True, "frozen": [0], "max_steps": 2})
    session = client.application.extensions["electronic_jobs"]
    output = session.result(job["id"])
    stale = {"row": 0, "graph": _H2, **job}
    with monkeypatch.context() as changed:
        changed.setattr(session, "binding_for", lambda _: "0" * 64)
        _post(client, "results", job, 400)
    for key in (
        "positions",
        "trajectory",
        "steps",
        "force",
        "energy",
        "meta",
        "length",
        "singular",
        "missing",
        "unstable",
    ):
        data = deepcopy(output)
        row = data["rows"][0]
        endpoint = "apply"
        if key == "positions":
            row["positions"][0][2] = 0.005
        elif key == "trajectory":
            row["trajectory"] = []
        elif key == "steps":
            row["trajectory"] *= 2
        elif key == "force":
            row["fmax"] = 0.21
        elif key == "energy":
            row["trajectory"][-1]["energy"] -= 0.01
        elif key == "meta":
            data["engine_version"] = "PRIVATE"
        elif key == "length":
            data["rows"].pop()
        elif key == "singular":
            row["positions"][1][2] = row["trajectory"][-1]["positions"][1][2] = 0.1
        elif key == "missing":
            row["table"] = None
            endpoint = "levels"
        else:
            row["stable"] = False
        with monkeypatch.context() as changed:
            changed.setattr(session, "result", lambda _job, d=data: d)
            _post(client, endpoint, stale, 400)


def test_desktop_history_reopens_evidence_without_launch_authority(client, tmp_path, monkeypatch):
    """A new desktop can use an opted-in result even if the original worker is absent."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    assert not _post(client, "research/list", {})["history"]
    _post(client, "research/preference", {"enabled": True})
    job = _run(client)
    before = _post(client, "results", job)
    recent = _post(client, "research/list", {})["history"][0]
    assert recent["persisted"] and recent["id"] == job["id"]
    client.application.extensions["electronic_jobs"].close()
    other = _client()
    monkeypatch.setattr(electronic_jobs, "_command", lambda: pytest.fail("unexpected execution"))
    assert _post(other, "results", job) == before
    assert _post(other, "status", job)["phase"] == "complete"
    assert (tmp_path / "chemrefine/desktop-records-v1/electronic" / (job["id"] + ".json")).is_file()
    _post(other, "research/delete", {**job, "kind": "electronic", "confirm": True})
    _post(other, "results", job, 400)
    other.application.extensions["electronic_jobs"].close()
