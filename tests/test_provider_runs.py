"""Provider handoff and collection use real job receipts and an in-process fake."""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import replace
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from chemrefine import portable, provider_runs
from chemrefine import remote_wire as wire
from chemrefine.broker import ResourceRequirements
from chemrefine.errors import ConfigError, WriteRefusedError
from chemrefine.provider_plugins import (
    API_VERSION,
    ProviderPlugins,
    Quote,
    QuoteRequest,
    Receipt,
    Submission,
)


def _pack(tree):
    data = BytesIO()
    digest = wire.pack(tree, data)
    return digest, data.getvalue()


class Adapter:
    """An adapter whose replies and transport failures can be controlled independently."""

    api_version = API_VERSION
    identity = "deployment-a"

    def __init__(self, request):
        self.reply = Receipt(
            run_id=request.run_id,
            payload_sha256=request.payload_sha256,
            provider_job_id="attempt-10",
            state="running",
        )
        self.calls = []
        self.lost = False

    def capabilities(self):
        raise AssertionError("no discovery during collection")

    def quote(self, request):
        raise AssertionError("no new quote during collection")

    def submit(self, submission):
        self.calls.append(("submit", submission.request.run_id))
        if self.lost:
            raise TimeoutError("private-provider-error")
        return self.reply

    def status(self, run_id):
        self.calls.append(("status", run_id))
        return self.reply

    def results(self, run_id):
        self.calls.append(("results", run_id))
        return self.body

    def finish(self, tree):
        digest, self.body = _pack(tree)
        self.reply = self.reply.model_copy(update={"state": "complete", "result_sha256": digest})


@pytest.fixture
def case(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setattr(subprocess, "Popen", Mock(side_effect=AssertionError("external launch")))
    registry = ProviderPlugins()
    monkeypatch.setattr(provider_runs, "plugins", registry)
    tree = tmp_path / "snapshot"
    folder = tree / "000000"
    (folder / "templates").mkdir(parents=True)
    (folder / "input.yaml").write_bytes(b"input: test.xyz\n")
    (folder / "test.xyz").write_bytes(b"1\nHydrogen\nH 0 0 0\n")
    (folder / "templates/step1.py").write_bytes(b"# only a fixture\n")
    manifest, payload = _pack(tree)
    job = portable.Job(
        id="a" * 20,
        profile="example",
        route="provider",
        digest="b" * 64,
        payload_sha256=manifest,
        created=1,
    )
    root = wire.directory("portable", job.id, create=True)
    wire.save(root / "intent.json", job)
    request = QuoteRequest(
        run_id=job.id,
        payload_sha256=manifest,
        requirements=ResourceRequirements(cpus=4),
        files=("input.yaml", "test.xyz", "templates/step1.py"),
    )
    quote = Quote(
        run_id=job.id,
        payload_sha256=manifest,
        quote_id="quote-1",
        cost_usd=0,
        expires_at=int(time.time()) + 1000,
    )
    submission = Submission(request, quote, payload)
    adapter = Adapter(request)
    registry.register(job.profile, adapter)
    (folder / "success").touch()
    (folder / "status").write_bytes(b"0\n")
    (folder / "outputs").mkdir()
    (folder / "outputs/steps.csv").write_bytes(b"Energy (Hartree)\n-0.5\n")
    return SimpleNamespace(
        root=root,
        job=job,
        adapter=adapter,
        registry=registry,
        submission=submission,
        submit=lambda: provider_runs.submit(job, submission, adapter),
        tree=tree,
        folder=folder,
    )


def test_lost_reply_commits_intent_and_recovers_once(case):
    case.adapter.lost = True
    case.submit()
    job = portable.job(case.job.id)
    assert job.status()["state"] == "unknown"
    path = case.root / "provider.json"
    data = json.loads(path.read_bytes())
    assert data["identity"] == case.adapter.identity and data["quote"]["quote_id"] == "quote-1"
    assert data["request"]["requirements"]["cpus"] == 4
    assert "private-provider-error" not in path.read_text()
    with pytest.raises(ConfigError, match="claimed"):
        case.submit()
    with pytest.raises(ConfigError, match="active"):
        job.cancel(confirm=True)
    assert job.recover()["provider_job_id"] == "attempt-10"
    case.adapter.finish(case.tree)
    result = job.result(timeout=0)
    assert result.energy_hartree == -0.5
    assert result.folder == case.root / "results/000000"
    case.registry.unregister(job.profile)
    assert job.status()["state"] == "complete" and job.result() == result
    assert case.adapter.calls == [(op, job.id) for op in ("submit", "status", "status", "results")]
    (result.folder / "test.xyz").write_bytes(b"modified")
    with pytest.raises(ConfigError, match="verification"):
        job.recover()


def test_transfer_failure_retries_pinned_snapshot_only(case):
    case.adapter.finish(case.tree)
    case.submit()
    job = case.job
    assert job.status()["state"] == "transfer_pending"
    valid = case.adapter.body
    case.adapter.body += b"unexpected"
    assert job.recover()["state"] == "transfer_failed"
    assert not (case.root / "results").exists()
    original = case.adapter.reply
    case.adapter.reply = original.model_copy(update={"result_sha256": "d" * 64})
    with pytest.raises(ConfigError, match="changed"):
        job.recover()
    case.adapter.reply = original
    case.adapter.body = valid
    assert job.result().energy_hartree == -0.5


@pytest.mark.parametrize(
    "fault", ["extra", "template", "failed", "no_marker", "wrong_type", "unsafe"]
)
def test_unverified_outputs_never_published(case, fault):
    if fault == "extra":
        (case.tree / "additional").write_bytes(b"other")
    elif fault == "template":
        (case.folder / "templates/step1.py").write_bytes(b"# only a FIXTURE\n")
    elif fault == "failed":
        (case.folder / "status").write_bytes(b"1")
    elif fault == "no_marker":
        (case.folder / "success").unlink()
    case.adapter.finish(case.tree)
    if fault == "wrong_type":
        case.adapter.body = "arbitrary path"
    elif fault == "unsafe":
        case.adapter.body = b'["../outside",0]\n[]\n'
    case.submit()
    assert case.job.recover()["state"] == "transfer_failed"
    assert not (case.root / "results").exists()


def test_existing_destination_is_never_overwritten(case):
    case.submit()
    case.adapter.finish(case.tree)
    destination = case.root / "results"
    destination.mkdir()
    (destination / "my-data").write_bytes(b"keep")
    assert case.job.recover()["state"] == "transfer_failed"
    assert (destination / "my-data").read_bytes() == b"keep"


def test_invalid_input_never_submits(case):
    changed = case.submission.request.model_copy(update={"files": ("input.yaml",)})
    with pytest.raises(ConfigError, match="manifest"):
        provider_runs.submit(case.job, replace(case.submission, request=changed), case.adapter)
    assert not case.adapter.calls


def test_replaced_adapter_cannot_claim_another_instances_plan(case):
    other = Adapter(case.submission.request)
    with pytest.raises(ConfigError, match="provider changed"):
        provider_runs.submit(case.job, case.submission, other)
    assert not other.calls


def test_recovery_rejects_rebound_or_incompatible_provider(case):
    case.submit()
    job = case.job
    case.adapter.api_version = "obsolete"
    with pytest.raises(ConfigError, match="incompatible"):
        job.recover()
    case.registry.unregister(job.profile)
    assert job.status()["state"] == "running"
    with pytest.raises(ConfigError, match="Unknown"):
        job.recover()
    other = Adapter(case.submission.request)
    other.identity = "deployment-b"
    case.registry.register(job.profile, other)
    with pytest.raises(ConfigError, match="original provider"):
        job.recover()
    assert not other.calls
    with pytest.raises(ConfigError, match="receipt"):
        job.model_copy(update={"digest": "0" * 64}).status()


def test_cancel_requires_consent_active_identity_and_optional_capability(case):
    case.submit()
    job = case.job
    with pytest.raises(ConfigError, match="confirmation"):
        job.cancel(confirm=1)
    with pytest.raises(ConfigError, match="support cancellation"):
        job.cancel(confirm=True)
    case.adapter.cancel = Mock()
    case.adapter.reply = case.adapter.reply.model_copy(update={"provider_job_id": "other-id"})
    with pytest.raises(ConfigError, match="receipt"):
        job.cancel(confirm=True)
    case.adapter.reply = case.adapter.reply.model_copy(
        update={"provider_job_id": "attempt-10", "state": "failed"}
    )
    with pytest.raises(ConfigError, match="active"):
        job.cancel(confirm=True)
    assert job.recover()["state"] == "failed"
    case.adapter.cancel.assert_not_called()


@pytest.mark.parametrize("lost", [True, False])
def test_cancel_is_never_reissued_after_uncertain_ack(case, lost):
    case.submit()
    job = case.job
    case.adapter.cancel = Mock(return_value=case.adapter.reply)
    if lost:
        case.adapter.cancel.side_effect = TimeoutError("private-stop-url")
        with pytest.raises(ConfigError, match="interrupted"):
            job.cancel(confirm=True)
    else:
        assert job.cancel(confirm=True)["state"] == "cancelling"
    with pytest.raises(ConfigError, match="active"):
        job.cancel(confirm=True)
    case.adapter.reply = case.adapter.reply.model_copy(update={"state": "cancelled"})
    assert job.recover()["state"] == "cancelled"
    case.adapter.cancel.assert_called_once_with(job.id)


def test_competing_update_and_regressed_state_are_rejected(case):
    case.submit()
    with provider_runs._claim(case.job):
        assert case.job.status()["state"] == "running"
        with pytest.raises(ConfigError, match="in progress"):
            case.job.recover()
    case.adapter.reply = case.adapter.reply.model_copy(update={"state": "queued"})
    with pytest.raises(ConfigError, match="changed"):
        case.job.recover()


def test_damaged_submission_and_conflicting_route(case):
    damaged = replace(case.submission, payload=case.submission.payload + b"trailing")
    with pytest.raises(ConfigError, match="input stream"):
        provider_runs.submit(case.job, damaged, case.adapter)
    assert not case.adapter.calls


def test_recover_interrupted_publication_without_redownload(case, monkeypatch):
    case.adapter.finish(case.tree)
    case.submit()
    with pytest.raises(ConfigError, match="receipt"):
        provider_runs.status(case.job.model_copy(update={"route": "cluster"}))
    original = wire.save

    def interrupt(path, record):
        if record.state == "complete":
            raise OSError("receipt update failed")
        original(path, record)

    with monkeypatch.context() as patch:
        patch.setattr(wire, "save", interrupt)
        with pytest.raises(WriteRefusedError, match="receipt update failed"):
            case.job.recover()
    previous = list(case.adapter.calls)
    assert case.job.recover()["state"] == "complete"
    assert case.adapter.calls == previous


def test_unknown_poll_cannot_erase_running_state_or_enable_regression(case):
    case.submit()
    original = case.adapter.reply
    case.adapter.reply = original.model_copy(update={"state": "unknown"})
    with pytest.raises(ConfigError, match="changed"):
        case.job.recover()
    assert case.job.status()["state"] == "running"
    case.adapter.reply = original.model_copy(update={"state": "queued"})
    with pytest.raises(ConfigError, match="changed"):
        case.job.recover()
    case.adapter.finish(case.tree)
    assert case.job.recover()["state"] == "complete"
    assert [op for op, _ in case.adapter.calls].count("submit") == 1


def test_provider_receipt_cannot_relabel_scientific_operation(case):
    from chemrefine import Calculation, Molecule

    science = Calculation(
        operation="gradient",
        molecule=Molecule.from_xyz("1\n\nH 0 0 0\n", charge=0, multiplicity=2),
        engine="pyscf",
        method="HF",
        basis="sto-3g",
    )
    job = case.job.model_copy(update={"calculation": science})
    original = case.submission.request
    with pytest.raises(ConfigError, match="Invalid"):
        provider_runs.submit(job, case.submission, case.adapter)
    assert not case.adapter.calls and not (case.root / "provider.json").exists()
    requirements = ResourceRequirements(engine="pyscf", operation="gradient", cpus=4)
    request = original.model_copy(update={"requirements": requirements})
    provider_runs.submit(job, replace(case.submission, request=request), case.adapter)
    assert job.status()["state"] == "running"
    path = case.root / "provider.json"
    saved = json.loads(path.read_bytes())
    for key, other in (("operation", "energy"), ("engine", "other")):
        row = json.loads(json.dumps(saved))
        row["request"]["requirements"][key] = other
        path.write_text(json.dumps(row))
        with pytest.raises(ConfigError, match="receipt"):
            job.recover()
    assert case.adapter.calls == [("submit", job.id)]


def test_destination_created_during_collection_cannot_be_replaced(case, monkeypatch):
    """A stale absence check must never authorize replacing an empty results directory."""
    case.submit()
    case.adapter.finish(case.tree)
    destination = case.root / "results"
    absent = provider_runs.io.absent
    created = []

    def competing_writer(run_id):
        destination.mkdir()
        created.append(destination.stat())
        return case.adapter.body

    monkeypatch.setattr(case.adapter, "results", competing_writer)
    monkeypatch.setattr(
        provider_runs.io, "absent", lambda path: path == destination or absent(path)
    )
    assert case.job.recover()["state"] == "transfer_failed"
    assert destination.stat().st_ino == created[0].st_ino
    assert list(destination.iterdir()) == []


def test_publication_failure_releases_own_empty_directory_for_recovery(case, monkeypatch):
    case.submit()
    case.adapter.finish(case.tree)
    destination = case.root / "results"
    with monkeypatch.context() as scope:
        scope.setattr(type(destination), "rename", Mock(side_effect=OSError("move failed")))
        assert case.job.recover()["state"] == "transfer_failed"
    assert not destination.exists()
    assert case.job.recover()["state"] == "complete"
    assert case.job.result().energy_hartree == -0.5
    assert [op for op, _ in case.adapter.calls].count("submit") == 1
