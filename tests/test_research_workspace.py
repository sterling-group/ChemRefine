"""Desktop-only recovery, transition-state evidence and reproducible local hydrogen transfer."""

from __future__ import annotations

from copy import deepcopy

import pytest

from chemrefine import paths
from chemrefine.errors import ConfigError
from chemrefine.gui import path_analysis, session_store, transfer_study
from chemrefine.gui.app import create_app

_BASE = "http://127.0.0.1:17950"
_AUTH = {"Origin": _BASE, "X-ChemRefine-Token": "r"}
_GRAPH = {"symbols": ["H", "H"], "positions": [[0, 0, 0], [0.74, 0, 0]], "bonds": [[0, 1, 1.0]]}
_DRAFT = {"name": "H₂", "page": "sketch", "graph": _GRAPH, "pins": [[0, 1]]}


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    app = create_app(token="r", desktop=True)
    yield app.test_client()
    app.extensions["transfer_study"].close()


def post(client, endpoint, body=None, status=200):
    response = client.post(
        "/api/research/" + endpoint, json=body or {}, base_url=_BASE, headers=_AUTH
    )
    assert response.status_code == status, response.text[:300]
    assert response.cache_control.no_store
    return response.get_json()


@pytest.mark.parametrize(
    "endpoint",
    [
        "list",
        "save",
        "restore",
        "delete",
        "preference",
        "transfer",
        "path",
        "review",
        "run",
        "cancel",
        "status",
        "paper",
        "export",
    ],
)
def test_research_requires_desktop_token_and_origin(client, endpoint):
    path = "/api/research/" + endpoint
    assert client.post(path, json={}, base_url=_BASE).status_code == 401
    assert client.post(
        path, json={}, headers={**_AUTH, "Origin": "https://invalid.example"}, base_url=_BASE
    ).status_code in (400, 401, 403)
    post(create_app(token="r").test_client(), endpoint, status=400)


def test_restart_previous_and_conflict(client):
    assert post(client, "list") == {"enabled": False, "drafts": [], "history": [], "runs": []}
    post(client, "preference", {"enabled": True})
    first = post(client, "save", {"draft": _DRAFT, "id": ""})
    second = post(client, "save", {**first, "draft": {**_DRAFT, "name": "new name"}})
    post(client, "save", {**first, "draft": _DRAFT}, 400)
    restart = create_app(token="r", desktop=True).test_client()
    assert post(restart, "list")["enabled"]
    data = post(restart, "restore", second)
    assert data["draft"]["name"] == "new name"
    assert data["draft"]["pins"] == [[0, 1]]
    assert data["draft"]["graph"]["positions"] == _GRAPH["positions"]
    assert data["base"] == second["base"]
    post(restart, "delete", {**first, "kind": "draft", "confirm": True}, 400)
    data = post(restart, "restore", {**second, "previous": True})
    assert data["id"] == "" and data["draft"]["name"] == _DRAFT["name"]
    post(restart, "delete", {**second, "kind": "draft", "confirm": True})
    assert not post(restart, "list")["drafts"]


def test_interrupted_write_and_corruption(client, monkeypatch):
    first = post(client, "save", {"draft": _DRAFT, "id": ""})
    updated = {**first, "draft": {**_DRAFT, "name": "later"}}
    original = session_store.io.atomic_write

    def interrupt(path, *args, **kwargs):
        if path.suffix == ".json":
            raise OSError("disk full")
        return original(path, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(session_store.io, "atomic_write", interrupt)
        post(client, "save", updated, 400)
    assert post(client, "restore", first)["draft"]["name"] == _DRAFT["name"]
    second = post(client, "save", updated)
    base = paths.state_home() / "desktop-records-v1/draft"
    path = base / (first["id"] + ".json")
    assert not path.stat().st_mode & 0o077
    path.write_text("truncated")
    post(client, "restore", second, 400)
    assert post(client, "restore", {**second, "previous": True})["draft"]["pins"] == [[0, 1]]


@pytest.mark.parametrize(
    "fields",
    [
        {"approval": "x"},
        {"paper": {"__proto__": {}}},
        {"pins": [[0, 9]]},
        {"graph": {**_GRAPH, "positions": []}},
        {"studies": {"password": "x"}},
        {"pins": [[0, 0]]},
    ],
)
def test_draft_never_carries_authority(client, fields):
    post(client, "save", {"id": "", "draft": {**_DRAFT, **fields}}, 400)
    post(client, "restore", {"id": "../private"}, 400)
    assert not post(client, "list")["drafts"]


def test_transfer_reference_is_computed_in_input_order(client):
    data = post(client, "transfer", {"id": "example"})
    assert data["barrier"] == pytest.approx(71.65463818, abs=1e-6)
    assert abs(data["deviation"]) < 0.006
    assert data["symmetry_error"] < 1e-8
    assert data["frames"][0]["distances"] == [0.7552, 100]
    assert data["frames"][4]["distances"] == [100, 0.7552]
    assert data["frames"][2]["doublet"]["delta"] == data["barrier"]
    assert post(client, "status") == {"state": "idle"}
    assert not post(client, "list")["runs"]


@pytest.mark.parametrize(
    "defect", ["missing", "order", "occupations", "outside", "overlap", "spin", "nan"]
)
def test_incomplete_science_is_not_replayed(defect):
    frames = deepcopy(transfer_study.inputs()[0]["frames"])
    if defect == "missing":
        frames.pop()
    if defect == "order":
        frames.reverse()
    if defect == "occupations":
        frames[2]["doublet"]["occupations"] = [1, 1, 0]
    if defect == "outside":
        frames[0]["doublet"]["occupations"] = [3, 0, 0]
    if defect == "overlap":
        frames[0]["cation_triplet"]["occupations"] = [-1, 1, 2]
    if defect == "spin":
        frames[0]["cation_singlet"]["spin_square"] = 2
    if defect == "nan":
        frames[1]["doublet"]["energy"] = float("nan")
    with pytest.raises(ConfigError):
        transfer_study.analyze(frames, "mock", "example")


def test_review_is_consumed_once_without_implicit_execution(client, monkeypatch):
    session = client.application.extensions["transfer_study"]
    started = []

    def complete():
        session.info = {"state": "complete"}
        started.append(True)
        transfer_study._SLOT.release()

    monkeypatch.setattr(transfer_study.runtime, "require_execution", lambda: None)
    monkeypatch.setattr(session, "_solve", complete)
    token = post(client, "review")["approval"]
    payload = {"confirm": True, "approval": token}
    post(client, "run", {**payload, "folder": "other"}, 400)
    post(client, "run", {**payload, "confirm": False}, 400)
    assert not started
    post(client, "run", payload)
    session.thread.join(5)
    post(client, "run", payload, 400)
    assert started == [True]


def test_ts_example_warns_and_keeps_atom_rows(client):
    good = post(client, "path", {"kind": "mode", "example": "good"})
    assert good["frequency"] == -312.39
    assert [r["rows"] for r in good["changes"][:2]] == [[6, 20], [7, 18]]
    assert max(sum(x * x for x in row) for row in good["vectors"]) == pytest.approx(0.32**2)
    bad = post(client, "path", {"kind": "mode", "example": "bad"})
    assert len(bad["frequencies"]) == 2 and "Multiple" in bad["verdict"]
    assert bad["frequency"] == -14.08


def test_irc_reference_maps_and_atom_order(client):
    data = post(client, "path", {"kind": "irc", "example": "path"})
    first, last = (
        data["text"][: data["text"].index("3\n", 1)],
        data["text"][data["text"].rindex("3\nIllustration") :],
    )
    assert len(data["changes"]) == 2
    assert {c["gained"] for c in data["changes"]} == {False, True}
    payload = {"kind": "irc", "text": data["text"]}
    assert post(client, "path", {**payload, "targets": first + last})["comparisons"] == [0, 0, 2, 2]
    assert "reverse" in post(client, "path", {**payload, "targets": last + first})["verdict"]
    post(client, "path", {**payload, "targets": last.replace("H ", "C ") + first}, 400)


@pytest.mark.parametrize("token", ["NaN", "1e800", "-0", "0", "100", "-inf"])
def test_displacement_must_be_finite_and_imaginary(token):
    text = f"2\nfrequency_cm1={token}\nH 0 0 0 1 0 0\nH .7 0 0 -1 0 0"
    with pytest.raises(ConfigError):
        path_analysis.review({"text": text, "kind": "mode"})


@pytest.mark.parametrize("header", ['Lattice="10 0 0 0 10 0 0 0 10"', 'PBC="T T T"'])
def test_unwrapped_ircs_only(header):
    text = f"2\n{header}\nH 0 0 0\nH .74 0 0\n"
    with pytest.raises(ConfigError, match="nonperiodic"):
        path_analysis.review({"kind": "irc", "text": text + text})


def test_coincident_atoms_are_not_a_bond():
    with pytest.raises(ConfigError, match="overlap"):
        path_analysis.review({"kind": "irc", "text": "2\n\nH 0 0 0\nH 0 0 0\n" * 2})
