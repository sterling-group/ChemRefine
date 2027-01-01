"""One local portable execution, with a fake child and real isolated receipt trees."""

from __future__ import annotations

import shutil
import subprocess
from unittest.mock import Mock

import pytest

import chemrefine as cr
from chemrefine import compute, io, portable, remote_worker
from chemrefine import remote_wire as wire
from chemrefine.errors import ConfigError, WriteRefusedError


@pytest.fixture
def study(tmp_path, monkeypatch):
    for area in ("CONFIG", "DATA", "STATE"):
        monkeypatch.setenv("XDG_" + area + "_HOME", str(tmp_path / area))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(portable, "preflight_backends", Mock())
    monkeypatch.setattr(portable.socket, "gethostname", lambda: "test-host")
    monkeypatch.setattr(portable.runtime, "require_execution", Mock())
    monkeypatch.setattr(portable.runtime, "python", lambda: "/test/python")
    monkeypatch.setattr(
        compute, "_here", lambda: compute.Target(name="here", kind="local", max_cores=8)
    )
    monkeypatch.setattr(subprocess, "Popen", Mock(side_effect=AssertionError("unexpected spawn")))
    monkeypatch.setattr(
        subprocess,
        "run",
        Mock(return_value=subprocess.CompletedProcess([], 0, stdout=cr.__version__.encode())),
    )
    return cr.water_reference()


def test_local_detached_run_and_receipt_integrity(study, monkeypatch):
    """Use the real local staging, detached launch protocol and checksum checks."""
    assert not cr.jobs()
    plan = cr.plan(study, on="here", min_cpus=4)
    assert plan.route == "run" and plan.cpus_per_job == (4,) and not plan.repeat
    assert cr.plan is portable.plan and plan.destination == "test-host"
    assert plan.files == (
        "input.yaml",
        "step1.xyz",
        "templates/cpu.slurm.header",
        "templates/step1.py",
    )
    start = Mock()
    monkeypatch.setattr(subprocess, "Popen", start)
    job = plan.submit()
    root = wire.directory("worker", job.id)
    assert start.call_args.kwargs["cwd"] == root
    assert start.call_args.kwargs["start_new_session"]
    assert cr.jobs() == (job,) and cr.job(job.id) == job
    assert job.water
    assert job.status()["state"] == "unknown"
    ticket = wire.load(root / "ticket.json", wire.Ticket)
    assert wire.pack(root / "work") == job.payload_sha256
    dest = root / "work/000000"
    assert not (study.parent / "outputs").exists()
    (dest / "outputs").mkdir()
    (dest / "outputs/steps.csv").write_text(
        "Step,Energy type,Energy (Hartree)\n1,electronic,-76.27200096\n"
    )
    (dest / "status").write_text("0\n")
    (dest / "success").touch()
    receipt = wire.Receipt(ticket=ticket, state="complete", checksum=wire.pack(root / "work"))
    wire.save(root / "finished.json", receipt)
    assert cr.job(job.id).result().agrees
    with pytest.raises(ConfigError, match="claimed"):
        plan.submit()
    start.assert_called_once()
    (dest / "status").write_text("1\n")
    with pytest.raises(ConfigError, match="checksum"):
        job.result()
    wire.save(
        root / "finished.json", receipt.model_copy(update={"checksum": wire.pack(root / "work")})
    )
    with pytest.raises(ConfigError, match="success"):
        job.result()
    for key, value in [("workflows", 2), ("payload", "0" * 64), ("run_id", "d" * 20)]:
        wire.save(
            root / "finished.json",
            receipt.model_copy(update={"ticket": ticket.model_copy(update={key: value})}),
        )
        with pytest.raises(ConfigError, match="receipt"):
            job.status()
    (root / "finished.json").write_text("corrupt")
    with pytest.raises(ConfigError, match="Invalid"):
        job.status()


def test_failed_launch_keeps_original_intent_and_does_not_retry(study, monkeypatch):
    plan = cr.plan(study)

    def broken(ticket, stream):
        assert cr.job(ticket.run_id).water
        raise OSError("lost")

    monkeypatch.setattr(remote_worker, "start", broken)
    with pytest.raises(WriteRefusedError, match="lost"):
        plan.submit()
    saved = cr.job(plan.id)
    assert saved.recover()["missing_receipt"]
    with pytest.raises(ConfigError, match="unknown"):
        saved.result()
    with pytest.raises(ConfigError, match="claimed"):
        plan.submit()
    wire.save(
        wire.directory("portable", plan.id) / "intent.json",
        saved.model_copy(update={"id": "e" * 20}),
    )
    with pytest.raises(ConfigError, match="mismatch"):
        cr.job(plan.id)


def test_local_rejections_before_handoff(study, tmp_path, monkeypatch):
    for invalid in ("", "..", "a" * 19):
        with pytest.raises(ConfigError, match="run ID"):
            cr.job(invalid)
    for value in (-1, 0.5, True):
        with pytest.raises(ConfigError, match="CPU minimum"):
            cr.plan(study, min_cpus=value)
    with pytest.raises(ConfigError, match=r"input\.yaml"):
        cr.plan(study.parent / "other.yaml")
    plan = cr.plan(study)
    monkeypatch.setattr(portable.socket, "gethostname", lambda: "g2-l-01")
    with pytest.raises(ConfigError, match="Remote Slurm"):
        plan.submit()
    monkeypatch.setattr(portable.socket, "gethostname", lambda: "test-host")
    with monkeypatch.context() as patch:
        patch.setattr(
            subprocess, "run", Mock(return_value=subprocess.CompletedProcess([], 0, b"old"))
        )
        with pytest.raises(ConfigError, match="matching"):
            plan.submit()
    src = shutil.copytree(study.parent, tmp_path / "other")
    compute.add({"name": "tiny", "kind": "local", "max_cores": 2})
    assert cr.plan(src / "input.yaml", on="tiny").cpus_per_job == (2,)
    with pytest.raises(ConfigError, match="at least 4"):
        cr.plan(src / "input.yaml", on="tiny", min_cpus=4)
    with (study.parent / "step1.xyz").open("a") as handle:
        handle.write("\n")
    with pytest.raises(ConfigError, match="changed"):
        plan.submit()
    assert not cr.jobs()


def test_staging_changed_after_review(study, monkeypatch):
    plan = cr.plan(study)
    monkeypatch.setattr(wire, "pack", lambda *args: "0" * 64)
    with pytest.raises(ConfigError, match="Local input changed"):
        plan.submit()


@pytest.mark.parametrize("field", ["timeout", "poll_interval"])
@pytest.mark.parametrize("invalid", [True, False, "5", 10**500, float("nan"), float("inf")])
def test_invalid_wait_settings_fail_before_polling(monkeypatch, field, invalid):
    job = portable.Job(
        id="a" * 20,
        profile="here",
        route="run",
        digest="b" * 64,
        payload_sha256="c" * 64,
        created=1,
    )
    poll = Mock(side_effect=AssertionError("invalid wait option reached job recovery"))
    monkeypatch.setattr(portable.Job, "recover", poll)
    with pytest.raises(ValueError, match=r"timeout|polling"):
        job.result(**{field: invalid})
    poll.assert_not_called()


@pytest.mark.parametrize("route", ["run", "remote", "cluster", "provider"])
def test_legacy_job_round_trip_without_contact(study, monkeypatch, route):
    import json

    record = {
        "id": "1" * 20,
        "profile": "old",
        "route": route,
        "digest": "2" * 64,
        "payload_sha256": "3" * 64,
        "created": 17,
    }
    path = wire.directory("portable", record["id"], create=True) / "intent.json"
    io.write_tree_file(path, json.dumps(record), mode=0o600)
    guard = Mock(side_effect=AssertionError("reading an intent must stay offline"))
    for name in ("status", "recover", "result", "cancel"):
        monkeypatch.setattr(portable.Job, name, guard)
    saved = portable.job(record["id"])
    assert saved.calculation is None and portable.jobs() == (saved,)
    wire.save(path, saved)
    assert json.loads(path.read_bytes()) == record
    guard.assert_not_called()
