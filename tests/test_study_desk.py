"""Desktop ledger, experiment, local worker and preempted array regression checks."""

from __future__ import annotations

import json
import threading
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
from test_gui_electronic import _H2, _worker

from chemrefine import paths, qualification
from chemrefine.catalog_models import digest
from chemrefine.errors import ConfigError
from chemrefine.gui import batch_array, campaigns, consult, electronic_jobs, session_store
from chemrefine.gui.app import create_app

_HOST = "http://127.0.0.1:8021"
_HEADERS = {"Origin": _HOST, "X-ChemRefine-Token": "test"}
_SEED: dict[str, Any] = {"label": "Hydrogen", "graph": _H2, "spin": 1}


@pytest.fixture
def client(tmp_path, monkeypatch):
    for name in ("HOME", "XDG_STATE_HOME", "XDG_DATA_HOME", "CHEMREFINE_HOME", "XDG_CONFIG_HOME"):
        monkeypatch.setenv(name, str(tmp_path))
    monkeypatch.delenv("CHEMREFINE_SWARM_CLI", raising=False)
    monkeypatch.setattr(electronic_jobs, "_command", lambda: ("mock", __file__))
    monkeypatch.setattr(electronic_jobs, "_worker", _worker)
    app = create_app(token="test", desktop=True)
    yield app.test_client()
    app.extensions["campaign_jobs"].close()


def post(c, route, payload, expect=200):
    r = c.post("/api/hub/" + route, base_url=_HOST, headers=_HEADERS, json=payload)
    assert r.status_code == expect, r.text[:256]
    assert r.cache_control.no_store
    return r.get_json()


def project(c):
    return post(c, "project", {"action": "new", "name": "Study"})


def change(c, p, action="capture", expect=200, **extra):
    return post(
        c, "project", {"action": action, "id": p["id"], "version": p["version"], **extra}, expect
    )


def campaign(c, action="list", expect=200, **extra):
    return post(c, "campaign", {"action": action, **extra}, expect)


def review(c, p, **opts):
    spec = {
        "project": p["id"],
        "seeds": [_SEED],
        "method": "HF",
        "basis": "STO-3G",
        "relax": True,
        "steps": 10,
        "title": "Series",
        "seconds": 60,
    }
    spec.update(opts)
    return campaign(c, "review", plan=spec)


def run(c, ticket):
    job = campaign(c, "start", approval=ticket["approval"], confirm=True)
    t = c.application.extensions["campaign_jobs"].thread
    t.join(6)
    assert not t.is_alive()
    return campaign(c, "status", **job)


@pytest.mark.parametrize(
    "route", ["project", "campaign", "discovery", "audit", "assistant", "receipts", "export"]
)
def test_loopback_and_authentication(client, route):
    target = "/api/hub/" + route
    assert client.post(target, json={}, base_url=_HOST).status_code == 401
    r = client.post(
        target, json={}, headers={**_HEADERS, "Origin": "https://invalid.example"}, base_url=_HOST
    )
    assert r.status_code in (400, 401, 403)
    post(create_app(token="test").test_client(), route, {}, 400)


def test_study_revisions_and_nonreplay(client, tmp_path):
    p = project(client)
    saved = change(client, p, new=_SEED)
    other = deepcopy(_SEED)
    other["graph"]["positions"][0][-1] = 0.4
    second = change(client, saved, new=other)
    assert second["last_structure"] != saved["last_structure"]
    change(client, p, new=_SEED, expect=400)
    item = {
        "kind": "note",
        "label": "Control",
        "data": {"a": 3, "approval": "discard", "token": "discard"},
    }
    annotated = change(client, second, structure=second["last_structure"], items=[item, item])
    assert len(annotated["entries"]) == 1 and "discard" not in json.dumps(annotated)
    assert annotated["entries"][0]["structure"] == second["last_structure"]
    restarted = create_app(token="test", desktop=True).test_client()
    assert post(restarted, "project", {"action": "open", "id": p["id"]}) == annotated
    fresh = change(client, annotated, "recover", confirm=True)
    assert fresh["id"] != p["id"] and not fresh["entries"]
    edited = change(client, annotated, "edit", name="New title", manuscript="Test")
    details = {"id": edited["id"], "version": edited["version"]}
    receipt = post(client, "export", details)
    req = {**details, "action": "save", "folder": str(tmp_path), "confirm": True}
    post(client, "export", {**req, "approval": "0" * 64}, 400)
    files = post(client, "export", {**req, "approval": receipt["approval"]})
    assert "Test" in (Path(files["path"]) / "research.md").read_text()
    assert json.loads((Path(files["path"]) / "research.json").read_text())["project"] == edited
    change(client, edited, new=other, structure="x")
    post(client, "export", {**req, "approval": receipt["approval"]}, 400)


def test_index_rebuilt_from_committed_payload(client):
    p = project(client)
    (paths.state_home() / "desktop-records-v1/investigation" / (p["id"] + ".index")).unlink()
    assert post(client, "project", {"action": "list"})["items"][0]["id"] == p["id"]


def test_order_reuse_and_changed_method(client, monkeypatch):
    observed = []

    def solver(command, raw, version, job):
        if version:
            observed.append(json.loads(raw))
        return _worker(command, raw, version, job)

    monkeypatch.setattr(electronic_jobs, "_worker", solver)
    p = project(client)
    ticket = review(client, p, seeds=[_SEED, _SEED])
    assert len(ticket["stages"]) == 2 and ticket["stages"][1]["depends"] == 0
    assert observed == []
    campaign(client, "start", 400, approval=ticket["approval"], confirm=False)
    actual = run(client, ticket)
    campaign(client, "start", 400, approval=ticket["approval"], confirm=True)
    assert [x["state"] for x in actual["stages"]] == ["complete", "complete"]
    assert observed[1]["positions"][-1][2] == 1.3
    second = run(client, review(client, project(client)))
    assert [s["state"] for s in second["stages"]] == ["reused", "reused"] and len(observed) == 2
    run(client, review(client, p, method="PBE"))
    assert len(observed) == 4
    run(client, review(client, p, reuse=False))
    assert len(observed) == 6
    campaign(client, "resume", 400, id=ticket["id"])
    assert len(campaign(client, project=p["id"])["items"]) == 3


def test_unstable_parent_blocks_energy_and_recovery_clears_old_output(client, monkeypatch):
    def unstable(command, raw, version, job):
        result = _worker(command, raw, version, job)
        if version:
            result["rows"][0]["stable"] = False
        return result

    with monkeypatch.context() as m:
        m.setattr(electronic_jobs, "_worker", unstable)
        result = run(client, review(client, project(client)))
    assert [r["state"] for r in result["stages"]] == ["inspect", "blocked"]
    new = campaign(client, "resume", id=result["id"])
    assert all("positions" not in n and "input" not in n for n in new["stages"])
    assert run(client, new)["state"] == "complete"


def test_pause_cancels_only_active_calculation_and_reuses_finished_nodes(client, monkeypatch):
    waiting = threading.Event()

    def stall(command, raw, version, job):
        if version and not json.loads(raw)["relax"]:
            waiting.set()
            assert job.stop.wait(5)
        return _worker(command, raw, version, job)

    with monkeypatch.context() as m:
        m.setattr(electronic_jobs, "_worker", stall)
        ticket = review(client, project(client))
        job = campaign(client, "start", approval=ticket["approval"], confirm=True)
        assert waiting.wait(5)
        campaign(client, "pause", 400, id="different", confirm=True)
        campaign(client, "pause", **job, confirm=True)
        client.application.extensions["campaign_jobs"].thread.join(5)
    state = campaign(client, "status", **job)
    assert [r["state"] for r in state["stages"]] == ["complete", "paused"]
    state = run(client, campaign(client, "resume", **job))
    assert [r["attempts"] for r in state["stages"]] == [1, 2]
    assert state["state"] == "complete"


def test_bad_cache_never_changes_scientific_outcome(client, monkeypatch):
    original = session_store.store

    def full(kind, *args):
        if kind == "calculation":
            raise OSError("full")
        original(kind, *args)

    monkeypatch.setattr(session_store, "store", full)
    state = run(client, review(client, project(client)))
    assert state["state"] == "complete" and "cache" in state["stages"][0]["error"]


def test_array_preemption_round_trip(client, tmp_path, monkeypatch):
    p = project(client)
    t = review(client, p, seeds=[_SEED, {**_SEED, "spin": 3}])
    result = campaign(client, "bundle", approval=t["approval"], confirm=True, folder=str(tmp_path))
    root = Path(result["path"])
    script = (root / "experiment.sbatch").read_text()
    assert "#SBATCH --partition=cpu-preempt" in script and "#SBATCH --requeue" in script
    assert "#SBATCH --array=0-1%2" in script
    batch = json.loads((root / "experiment.json").read_text())
    tag = digest(batch)
    assert tag == script.split()[-1]
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "559")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "0")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "2")
    monkeypatch.setenv("SLURM_JOB_PARTITION", "priority")
    with pytest.raises(ConfigError):
        batch_array.allocate(root, tag)
    monkeypatch.setenv("SLURM_JOB_PARTITION", "cpu-preempt")
    with pytest.raises(ConfigError):
        batch_array.allocate(root, "0" * 64)
    original = campaigns.Session.solve_stage
    starts = []

    def stop_after_first(self, plan, stage, deadline):
        if stage["index"] == 1:
            raise InterruptedError
        starts.append(stage["index"])
        return original(self, plan, stage, deadline)

    with monkeypatch.context() as m:
        m.setattr(campaigns.Session, "solve_stage", stop_after_first)
        with pytest.raises(InterruptedError):
            batch_array.allocate(root, tag)
    partial = (root / "stage-0.json").read_text()
    assert [s["state"] for s in json.loads(partial)["record"]["results"]] == ["complete", "planned"]
    forged = json.loads(partial)
    forged["record"]["results"][1]["config"] = {"method": "bad"}
    forged["digest"] = digest(forged["record"])
    with pytest.raises(ConfigError):
        batch_array.verify(batch, forged)

    def after_restart(self, plan, stage, deadline):
        starts.append(stage["index"])
        return original(self, plan, stage, deadline)

    monkeypatch.setattr(campaigns.Session, "solve_stage", after_restart)
    batch_array.allocate(root, tag)
    batch_array.allocate(root, tag)
    assert starts == [0, 1]
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "1")
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "560")
    with pytest.raises(ConfigError):
        batch_array.allocate(root, tag)
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "559")
    batch_array.allocate(root, tag)
    files = [x.read_text() for x in root.glob("stage-*.json")]
    job = {"id": result["id"]}
    campaign(client, "collect", **job, records=files, confirm=True)
    campaign(client, "collect", **job, records=files, confirm=True)
    assert campaign(client, "status", **job)["state"] == "complete"
    campaign(client, "collect", 400, **job, records=[partial], confirm=True)
    campaign(client, "resume", 400, **job)


def test_offline_consult_and_import_confirmation(client, tmp_path, monkeypatch):
    p = change(
        client,
        project(client),
        items=[{"kind": "transfer", "label": "Control", "data": {"id": "example"}}],
    )
    req = {
        "id": p["id"],
        "purpose": "diagnose",
        "question": "Job was preempted",
        "external": True,
        "entries": [p["entries"][0]["id"]],
    }
    monkeypatch.setenv("CHEMREFINE_SWARM_CLI", str(tmp_path / "quac-swarm"))
    note = post(client, "assistant", req)
    assert "71.6546" in note["note"] and "checkpoint" in note["note"]
    assert note["plan"]["tasks"][0]["retry"] is False
    post(client, "assistant", {**req, "question": "password"}, 400)
    called = []

    def mock(args, **kwargs):
        called.append(args)
        assert args[1:] == ["plan", "--revision", "0"]
        assert json.loads(kwargs["input"]) == note["plan"]
        return consult.subprocess.CompletedProcess(
            args, 0, json.dumps({"id": note["plan"]["id"], "revision": 1}).encode()
        )

    monkeypatch.setattr(consult.subprocess, "run", mock)
    send = {"action": "send", "request": req, "approval": note["approval"], "confirm": True}
    post(client, "assistant", {**send, "request": {**req, "question": "Changed"}}, 400)
    assert not called
    assert post(client, "assistant", send)["revision"] == 1
    assert len(called) == 1


def test_local_installation_report_regression(client):
    base = paths.data_home() / "validation"
    base.mkdir(exist_ok=True, parents=True)
    for i, value in enumerate((2.0, 2.5)):
        artifact = {
            "schema": qualification.SCHEMA,
            "build": str(i),
            "suite": "core",
            "revision": str(i),
            "target": "machine",
            "version": "1",
            "created": i,
            "reference_sha256": "1" * 64,
            "cases": [
                {
                    "id": "x",
                    "title": "Quantity",
                    "unit": "Ha",
                    "observed": value,
                    "reference": 2,
                    "tolerance": 0.1,
                }
            ],
        }
        f = base / (str(i) * 24 + ".json")
        f.write_text(json.dumps(artifact))
        f.chmod(0o600)
    comparison = post(client, "audit", {"history": True})["comparisons"][0]
    assert comparison["change"] == 0.5 and comparison["regressed"]
