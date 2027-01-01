"""Exercise qualification with private native receipts and no running worker."""

import hashlib
import shutil
import socket
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from chemrefine import (
    cloud_plan,
    cluster,
    compute,
    portable,
    remote,
    slurm_results,
    worker_registry,
    workflows,
)
from chemrefine import remote_wire as wire
from chemrefine.errors import ConfigError
from chemrefine.provider_evidence import qualify
from chemrefine.resources import ComputeResource

_WHEEL = "a" * 64
_ENV = "e" * 64
_HOST = hashlib.sha256(b"native.test").hexdigest()
_ID = "7" * 20


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """Any accidental scheduler query, recovery or launch is a test failure."""
    for area in ("CONFIG", "DATA", "STATE"):
        monkeypatch.setenv("XDG_" + area + "_HOME", str(tmp_path / area))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(socket, "gethostname", lambda: "native.test")
    fail = Mock(side_effect=AssertionError("Unexpected live operation"))
    monkeypatch.setattr(portable.Job, "recover", fail)
    monkeypatch.setattr(subprocess, "Popen", fail)
    monkeypatch.setattr(cluster, "inspect", fail)
    yield
    fail.assert_not_called()


def _receipt(
    route,
    *,
    host="native.test",
    verdict="converged SCF energy = -76.2720009616933",
    energy="-76.27200096",
):
    """Construct a minimal result and the actual portable, worker and client records."""
    name = "here"
    if route != "run":
        name = "saved"
        kind, alias = ("cluster", "g2") if route == "cluster" else ("ssh", "private-alias")
        compute.add({"name": name, "kind": kind, "host": alias, "max_cores": 4, "max_gpus": 0})
    resource = compute.get_resource(name)
    ref = workflows.slurm_reference()
    source = portable.water_reference().parent
    side = {"run": "worker", "remote": "client", "cluster": "cluster-client"}[route]
    root = wire.directory(side, _ID, create=True)
    tree = root / ("work" if route == "run" else "results")
    shape = ComputeResource(name=name, cpus=4, gpus=0)
    plan = cloud_plan.transport_plan(shape, source)
    tree.mkdir(mode=0o700)
    cloud_plan.transport_stage(shape, source, tree, plan["digest"])
    assert wire.pack(tree) == ref["payload"]
    ticket = wire.Ticket(
        run_id=_ID, digest=plan["digest"], payload=ref["payload"], nonce="8" * 64, workflows=1
    )
    record = portable.Job(
        id=_ID,
        profile=name,
        route=route,
        digest=ticket.digest,
        payload_sha256=ticket.payload,
        created=1,
    )
    wire.save(wire.directory("portable", _ID, create=True) / "intent.json", record)
    if route != "run":
        shutil.copytree(tree, root / "inputs")
    folder = tree / "000000"
    (folder / "success").touch()
    (folder / "status").write_bytes(b"0\n")
    log = folder / "outputs/step1/0/step1_0.runlog"
    log.parent.mkdir(parents=True)
    log.write_text(
        f"host={host}\nengine=pyscf\noperation=sp\nstep=1\ncores=4\n{verdict}\nexit_code=0\n"
    )
    (folder / "outputs/steps.csv").write_text(
        "Step,Energy type,Energy (Hartree)\n1,electronic," + energy + "\n"
    )
    digest = wire.pack(tree)
    if route == "run":
        (root / "active").touch(mode=0o600)
        wire.save(root / "ticket.json", ticket)
        wire.save(
            root / "finished.json", wire.Receipt(ticket=ticket, state="complete", checksum=digest)
        )
    else:
        binding = hashlib.sha256(compute.get_target(name).model_dump_json().encode()).hexdigest()
        worker_registry.bind(root, ticket, worker_registry.Runtime())
        if route == "remote":
            wire.save(
                root / "run.json",
                remote._Run(
                    profile=name,
                    binding=binding,
                    ticket=ticket,
                    sources=["."],
                    created=1,
                    state="complete",
                    checksum=digest,
                ),
            )
        else:
            allocation = cluster.Allocation(
                name=name, partition="cpu-preempt", cpus=4, gpus=0, memory_gb=8, minutes=15
            )
            workspace = cluster.Workspace(
                scratch=True,
                water=True,
                payload=ticket.payload,
                cursor="b" * 64,
                worker_sha256=_WHEEL,
                desktop_build="",
            )
            wire.save(
                root / "run.json",
                cluster._Run(
                    ticket=ticket,
                    binding=binding,
                    allocation=allocation,
                    workspace=workspace,
                    created=1,
                    sources=["."],
                    job_id="451",
                    state="complete",
                    checksum=digest,
                ),
            )
            wire.save(
                root / "accounting.json",
                slurm_results.Accounting(
                    job_id="451",
                    job_name=f"cr-{_ID}-88888888",
                    partition="cpu-preempt",
                    cluster="g2",
                    cpus="4",
                    state="COMPLETED",
                    exit="0:0",
                    elapsed="00:00:50",
                ),
            )
    return SimpleNamespace(
        root=root, resource=resource, folder=folder, ticket=ticket, digest=digest
    )


def _check(study, **options):
    kwargs = {
        "environment_sha256": _ENV,
        "hostname_sha256": _HOST if study.resource.route == "remote" else None,
        "engine_version": "2.15.1",
        "worker_sha256": _WHEEL if study.resource.kind == "cluster" else None,
    }
    return qualify(study.resource, _ID, **(kwargs | options))


@pytest.mark.parametrize("route", ["run", "remote", "cluster"])
def test_native_evidence_is_scoped_to_one_result(route):
    study = _receipt(route)
    result = _check(study)
    assert result.status == "verified_run" and result.run_id == _ID
    assert (result.scope, result.workflow_version, result.method) == (
        "pyscf-water",
        "1.0.1",
        "PBE/def2-SVP",
    )
    assert result.converged and result.absolute_difference_hartree < result.tolerance_hartree
    assert result.result_sha256 == study.digest and result.payload_sha256 == study.ticket.payload
    assert result.environment_sha256 == _ENV and result.engine_version == "2.15.1"
    if route == "cluster":
        assert result.environment_at_run == "worker_wheel" and result.worker_sha256 == _WHEEL
        assert result.scheduler_job_id == "451"
    else:
        assert result.environment_at_run == "unrecorded" and result.worker_sha256 is None
    public = result.model_dump_json()
    assert all(
        text not in public for text in ("native.test", "private-alias", str(study.root), "saved")
    )


def test_only_current_resource_and_terminal_receipt_are_eligible():
    study = _receipt("run")
    with pytest.raises(ConfigError, match="current resource"):
        qualify(
            ComputeResource(name="other", cpus=4),
            _ID,
            engine_version="2.15.0",
            environment_sha256=_ENV,
        )
    assert _check(study, worker_sha256=_WHEEL).environment_at_run == "unrecorded"
    wire.save(study.root / "ticket.json", study.ticket.model_copy(update={"nonce": "9" * 64}))
    with pytest.raises(ConfigError, match="original ticket"):
        _check(study)
    (study.root / "finished.json").unlink()
    with pytest.raises(ConfigError, match="complete"):
        _check(study)


@pytest.mark.parametrize(
    "host,verdict,energy,reason",
    [
        ("another.host", "converged SCF energy = -76.2720009616933", "-76.27200096", "host"),
        ("native.test", "", "-76.27200096", "SCF"),
        ("native.test", "converged SCF energy = -70", "-70", "agreement"),
    ],
)
def test_receipt_without_matching_scientific_evidence_fails(host, verdict, energy, reason):
    study = _receipt("run", host=host, verdict=verdict, energy=energy)
    with pytest.raises(ConfigError, match=reason):
        _check(study)


def test_ssh_rejects_missing_or_repointed_host_without_disclosing_identity():
    study = _receipt("remote", host="Native.TEST")
    public = _check(study).model_dump_json()
    assert _HOST not in public and "Native.TEST" not in public
    for changed in (None, hashlib.sha256(b"different").hexdigest()):
        with pytest.raises(ConfigError, match="host") as exc:
            _check(study, hostname_sha256=changed)
        assert _HOST not in str(exc.value) and "Native.TEST" not in str(exc.value)


def test_bound_ssh_worker_uses_only_an_original_matching_pin():
    study = _receipt("remote")
    assert _check(study, worker_sha256=_WHEEL).worker_sha256 is None
    runtime = worker_registry.Runtime(wheel=_WHEEL, extra="pyscf")
    worker_registry.remember(compute.get_target("saved"), runtime)
    worker_registry.bind(study.root, study.ticket, runtime)
    with pytest.raises(ConfigError, match="SSH target"):
        _check(study)
    assert _check(study, worker_sha256=_WHEEL).environment_at_run == "worker_wheel"


def test_replacement_ssh_profile_or_modified_snapshot_fails():
    study = _receipt("remote")
    compute.remove("saved")
    compute.add({"name": "saved", "kind": "ssh", "host": "another", "max_cores": 4, "max_gpus": 0})
    with pytest.raises(ConfigError, match="SSH target"):
        _check(study)
    (study.root / "inputs/000000/step1.xyz").write_text("new")
    with pytest.raises(ConfigError, match="inputs"):
        _check(study)


def test_payload_tampering_detected():
    study = _receipt("run")
    (study.folder / "status").write_text("1")
    with pytest.raises(ConfigError, match="checksum"):
        _check(study)


def test_cluster_worker_must_match_and_accounting_must_already_be_collected():
    study = _receipt("cluster")
    with pytest.raises(ConfigError, match="worker"):
        _check(study, worker_sha256="c" * 64)
    with pytest.raises(ConfigError, match="catalog"):
        _check(study, engine_version="2.15.0")
    path = study.root / "accounting.json"
    saved = wire.load(path, slurm_results.Accounting)
    for field, wrong in [
        ("job_name", "other"),
        ("job_id", "88"),
        ("exit", "1:0"),
        ("state", "FAILED"),
        ("cluster", "elsewhere"),
    ]:
        wire.save(path, saved.model_copy(update={field: wrong}))
        with pytest.raises(ConfigError, match="accounting"):
            _check(study)
    path.unlink()
    with pytest.raises(ConfigError):
        _check(study)


def test_no_paths_in_bad_evidence_errors():
    study = _receipt("run")
    with pytest.raises(ConfigError, match="invalid provider") as exc:
        _check(study, engine_version="/private-engine")
    assert "/private-engine" not in str(exc.value)
