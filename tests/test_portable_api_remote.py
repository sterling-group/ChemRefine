"""Portable API with the real SSH and Slurm clients and in-memory transport doubles."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from chemrefine import (
    __version__,
    cluster,
    compute,
    portable,
    remote,
    slurm_review,
    worker_setup,
    workflows,
)
from chemrefine import remote_wire as wire
from chemrefine.errors import ConfigError


@pytest.fixture
def study(tmp_path, monkeypatch):
    """Isolate the two client stores. No login, engine, or scheduler is available."""
    for key in ("HOME", "XDG_STATE_HOME", "XDG_DATA_HOME", "XDG_CONFIG_HOME"):
        monkeypatch.setenv(key, str(tmp_path / key))
    fail = Mock(side_effect=AssertionError("unexpected external process or local engine check"))
    monkeypatch.setattr(subprocess, "Popen", fail)
    monkeypatch.setattr(portable, "preflight_backends", fail)
    for name, kind, host in (("lab", "ssh", "workstation"), ("school", "cluster", "g2")):
        compute.add({"name": name, "kind": kind, "host": host, "max_cores": 8, "max_gpus": 0})
    return portable.water_reference()


def _finished(tree):
    """Simulate one successful calculation, retaining the exact staged input files."""
    folder = tree / "000000"
    (folder / "success").touch()
    (folder / "status").write_bytes(b"0\n")
    (folder / "outputs").mkdir()
    (folder / "outputs/steps.csv").write_bytes(
        b"Step,Energy type,Energy (Hartree)\n1,electronic,-76.27200096\n"
    )
    return wire.pack(tree)


def test_ssh_lost_reply_reconnects_to_one_worker(study, monkeypatch, tmp_path, capsys):
    tree = tmp_path / "worker"
    requests = []
    tickets = []

    def transport(host, source, response):
        assert host == "workstation"
        request = wire.read(source, wire.Request)
        requests.append(request)
        if request.start:
            assert portable.job(request.run_id).route == "remote"
            tickets.append(request.start)
            wire.unpack(source, tree, request.start.payload)
            raise ConfigError("lost launch acknowledgement")
        assert request.run_id == tickets[0].run_id and not source.read()
        if len(requests) in (2, 3):
            response.write(wire.line(wire.Receipt(ticket=tickets[0], state="running")))
        else:
            result = wire.Receipt(ticket=tickets[0], state="complete", checksum=_finished(tree))
            response.write(wire.line(result))
            wire.pack(tree, response)

    monkeypatch.setattr(remote, "_ssh", transport)
    plan = portable.plan(study, on="lab", min_cpus=4)
    plan.show()
    assert not requests and plan.cpus_per_job == (4,) and not plan.repeat
    assert plan._approval not in capsys.readouterr().out
    run = plan.submit()
    assert run.id == plan.id and run.water and run.status()["state"] == "unknown"
    with pytest.raises(ConfigError, match="claimed"):
        plan.submit()
    assert portable.jobs() == (run,) and len(requests) == 1
    recovered = portable.job(run.id)
    with pytest.raises(TimeoutError, match=run.id):
        recovered.result(timeout=0)
    assert recovered.status()["state"] == "running"
    sleep = Mock()
    monkeypatch.setattr(portable.time, "sleep", sleep)
    result = recovered.result(poll_interval=3)
    sleep.assert_called_once_with(3)
    assert result.agrees and result.energy_hartree == -76.27200096
    assert recovered.result() == result
    assert len(tickets) == 1 and len(requests) == 4


@pytest.fixture
def scheduler(study, monkeypatch):
    """Keep the real Slurm review and native ticket verification, faking site checks."""
    monkeypatch.setattr(slurm_review, "verify_alias", Mock())
    monkeypatch.setattr(worker_setup, "desktop_identity", lambda: ("d" * 40, "e" * 64))
    monkeypatch.setattr(slurm_review, "_pins", lambda _: {"311": ["pyscf"]})
    monkeypatch.setattr(
        cluster,
        "check",
        Mock(
            return_value={
                "version": __version__,
                "ready": True,
                "partitions": ["cpu-preempt"],
                "worker_check_ms": 1,
            }
        ),
    )
    history = {"cursor": "c" * 64, "previous": None, "count": 0, "available_mb": 1024}
    monkeypatch.setattr(cluster, "inspect", Mock(return_value=history))
    return history


@pytest.mark.parametrize("repeat", [False, True])
def test_remote_slurm_reviews_before_one_handoff(
    study, scheduler, monkeypatch, tmp_path, capsys, repeat
):
    if repeat:
        scheduler.update(previous="4421", count=1)
    tree = tmp_path / "allocation"
    actions = []

    def transport(host, command, source, response, *, timeout):
        assert host == "g2" and timeout > 0
        request = wire.read(source, cluster.Request)
        actions.append(request.action)
        ticket = request.ticket
        assert portable.job(ticket.run_id).route == "cluster"
        if request.action == "launch":
            wire.unpack(source, tree, ticket.payload)
            response.write(wire.line(cluster.Reply(ticket=ticket, job_id="590", state="queued")))
        else:
            assert request.action == "recover" and not source.read()
            reply = cluster.Reply(
                ticket=ticket, job_id="590", state="complete", checksum=_finished(tree)
            )
            response.write(wire.line(reply))
            wire.pack(tree, response)

    monkeypatch.setattr(cluster, "_ssh", transport)
    plan = portable.plan(study, on="school", min_cpus=4, partition="cpu-preempt")
    plan.show()
    output = capsys.readouterr().out
    assert plan.repeat is repeat and ("Previous matches" in output) is repeat
    assert plan.cpus_per_job == (4,) and "cpu-preempt" in output
    if repeat:
        with pytest.raises(ConfigError, match="Previous"):
            plan.submit()
    assert not actions and not portable.jobs()
    run = plan.submit(acknowledge_previous=repeat)
    row = portable.job(plan.id).status()
    assert row["job_id"] == "590" and row["state"] == "queued"
    assert (row["cpus"], row["gpus"], row["memory_gb"], row["minutes"]) == (4, 0, 8, 15)
    assert row["water"] and row["scratch"] and actions == ["launch"]
    with pytest.raises(ConfigError, match="Matching job"):
        portable.plan(study, on="school", partition="cpu-preempt")
    assert run.result().agrees
    assert actions == ["launch", "recover"]


def test_custom_slurm_requires_explicit_matching_allocation(study, scheduler, tmp_path):
    folder = shutil.copytree(study.parent, tmp_path / "custom")
    source = folder / "input.yaml"
    allocation = cluster.Allocation(
        name="school", partition="cpu-preempt", cpus=4, gpus=0, memory_gb=8, minutes=15
    )
    for options in (
        {},
        {"partition": "cpu-preempt"},
        {"allocation": allocation.model_copy(update={"name": "other"})},
        {"allocation": allocation, "partition": "other"},
    ):
        with pytest.raises(ConfigError, match="matching Slurm"):
            portable.plan(source, on="school", **options)
    plan = portable.plan(source, on="school", allocation=allocation)
    assert plan.source == folder and plan.route == "cluster" and not plan.repeat
    assert portable.jobs() == ()


def test_ssh_rejects_unsupported_requests_before_sending(study, tmp_path, monkeypatch):
    with pytest.raises(ConfigError, match="Only remote Slurm"):
        portable.plan(study, on="lab", partition="cpu-preempt")
    with pytest.raises(ConfigError, match="at least 5"):
        portable.plan(study, on="lab", min_cpus=5)
    compute.add({"name": "native", "kind": "slurm", "max_cores": 4})
    with pytest.raises(ConfigError, match="remote Slurm profile"):
        portable.plan(study, on="native")
    batch = tmp_path / "batch"
    shutil.copytree(study.parent, batch / "study")
    with pytest.raises(ConfigError, match="Pools"):
        portable.plan(batch / "input.yaml", on="lab")
    monkeypatch.setattr(
        portable.resource_report, "workflow_fit", Mock(return_value={"issues": ["blocked"]})
    )
    with pytest.raises(ConfigError, match="blocked"):
        portable.plan(study, on="lab")
    assert not portable.jobs()


def test_changed_ssh_plan_or_profile_cannot_launch(study):
    plan = portable.plan(study, on="lab")
    with pytest.raises(ConfigError, match="expired"):
        replace(plan, _expires=0).submit()
    with (study.parent / "step1.xyz").open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ConfigError, match="water reference"):
        portable.plan(study, on="lab")
    compute.remove("lab")
    compute.add({"name": "lab", "kind": "local", "max_cores": 4})
    with pytest.raises(ConfigError, match="route changed"):
        plan.submit()
    assert not portable.jobs()


def test_mismatched_receipt_blocks_polling_and_unknown_never_relaunches(study, monkeypatch):
    plan = portable.plan(study, on="lab")
    launch, recover = Mock(), Mock()
    monkeypatch.setattr(remote, "launch", launch)
    monkeypatch.setattr(remote, "recover", recover)
    run = plan.submit()
    row = {
        **run.model_dump(),
        "run_id": run.id,
        "workflows": 1,
        "profile": "wrong",
        "state": "unknown",
    }
    monkeypatch.setattr(remote, "status", Mock(return_value=row))
    with pytest.raises(ConfigError, match="receipt"):
        run.recover()
    recover.assert_not_called()
    row["profile"] = "lab"
    with pytest.raises(ConfigError, match="unknown"):
        run.result()
    recover.assert_called_once_with(run.id)
    launch.assert_called_once_with("lab", str(study.parent), plan._approval)
    assert run.payload_sha256 == workflows.slurm_reference()["payload"]


def test_result_validates_intervals_and_never_sleeps_past_deadline(study, monkeypatch):
    launch, recover = Mock(), Mock()
    monkeypatch.setattr(remote, "launch", launch)
    monkeypatch.setattr(remote, "recover", recover)
    run = portable.plan(study, on="lab").submit()
    status = Mock(
        return_value={**run.model_dump(), "run_id": run.id, "workflows": 1, "state": "running"}
    )
    monkeypatch.setattr(remote, "status", status)
    for interval, timeout in (
        (0, None),
        (-1, None),
        (float("nan"), None),
        (float("inf"), None),
        (1, -1),
        (1, float("nan")),
        (1, float("inf")),
    ):
        with pytest.raises(ValueError, match="polling interval"):
            run.result(timeout=timeout, poll_interval=interval)
    status.assert_not_called()
    recover.assert_not_called()

    clock = SimpleNamespace(monotonic=Mock(side_effect=[10, 10.25, 11]), sleep=Mock())
    monkeypatch.setattr(portable, "time", clock)
    with pytest.raises(TimeoutError, match=run.id):
        run.result(timeout=1, poll_interval=10)
    clock.sleep.assert_called_once_with(0.75)
    assert recover.call_count == 2
    launch.assert_called_once()


def test_standalone_reference_uses_trusted_pin_and_retains_review(study, scheduler, monkeypatch):
    """Standalone Python must verify the same worker, engine pins, history and allocation."""
    monkeypatch.setattr(worker_setup, "desktop_identity", Mock(side_effect=AssertionError))
    monkeypatch.setattr(slurm_review.runtime, "bundled", lambda: False)
    kwargs = {"on": "school", "partition": "cpu-preempt"}
    with pytest.raises(ConfigError, match="checksum"):
        portable.plan(study, worker_sha256="bad", **kwargs)
    cluster.inspect.assert_not_called()
    digest = "f" * 64
    plan = portable.plan(study, worker_sha256=digest, **kwargs)
    checks = cluster.inspect.call_args.args[1]
    assert checks["wheel"] == digest and checks["pins"] and checks["water"]
    assert plan._review.workspace.worker_sha256 == digest
    assert plan._review.workspace.desktop_revision is None
    assert plan._review.workspace.desktop_build == ""
    monkeypatch.setattr(slurm_review.runtime, "bundled", lambda: True)
    with pytest.raises(ConfigError, match="checksum"):
        portable.plan(study, worker_sha256=digest, **kwargs)
