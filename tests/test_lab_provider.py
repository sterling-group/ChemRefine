"""Exercise the separate lab package with real sealed staging and fake native jobs."""

from __future__ import annotations

import io
import subprocess
import time
import tomllib
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import chemrefine as cr
from chemrefine import cloud_plan, cluster, providers, runtime, workflows
from chemrefine import provider_sdk as sdk
from chemrefine import remote_wire as wire
from chemrefine.provider_evidence import Qualification

_EXAMPLE = Path(__file__).resolve().parents[1] / "examples/lab_provider"
_EVIDENCE = "1" * 20
_SDK = "2" * 20
_NATIVE = "3" * 20
_PIN = "c" * 64


@pytest.fixture(params=["run", "cluster"])
def lab(request, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(_EXAMPLE))
    for var in ("HOME", "XDG_STATE_HOME", "XDG_DATA_HOME", "XDG_CONFIG_HOME"):
        monkeypatch.setenv(var, str(tmp_path / var))
    monkeypatch.setattr(subprocess, "Popen", Mock(side_effect=AssertionError("no execution")))
    module = import_module("chemrefine_lab")
    is_cluster = request.param == "cluster"
    profile = "school" if is_cluster else "here"
    route = request.param
    resource = sdk.ComputeResource(
        name=profile, kind="cluster" if is_cluster else "local", cpus=4, gpus=0
    )
    observed = sdk.Observation(
        system="Linux",
        architecture="x86_64",
        python_version="3.12.3",
        chemrefine_version=cr.__version__,
        engines=(sdk.Engine(name="pyscf", source="package", package="pyscf", version="2.15.1"),),
        worker_sha256=_PIN if is_cluster else None,
        usable_cpus=None if is_cluster else 4,
        partitions=(
            sdk.Partition(
                name="batch",
                state="up",
                nodes=1,
                node_state="idle",
                cpus_per_node=16,
                memory_mb_per_node=32768,
                max_minutes=60,
            ),
        )
        if is_cluster
        else (),
    )
    ref = workflows.slurm_reference()
    suite = providers.QualificationSuite.water()
    evidence = Qualification(
        scope=suite.scope,
        workflow_version=suite.version,
        engine=suite.engine,
        engine_version="2.15.1",
        environment_sha256=suite.fingerprint(resource, observed),
        environment_at_run="worker_wheel" if is_cluster else "unrecorded",
        worker_sha256=observed.worker_sha256,
        payload_sha256=suite.payload_sha256,
        result_sha256="b" * 64,
        run_id=_EVIDENCE,
        route=route,
        created_ns=1,
        method="PBE/def2-SVP",
        energy_hartree=ref["energy_hartree"],
        reference_hartree=ref["energy_hartree"],
        tolerance_hartree=ref["tolerance_hartree"],
        absolute_difference_hartree=0.0,
        scheduler_job_id="123" if is_cluster else None,
    )
    row = sdk.ProviderCapabilities(
        resource=resource,
        status="observed",
        observed=observed,
        observed_at=int(time.time()),
        qualification=evidence,
    )
    discover = Mock(return_value={profile: row})
    monkeypatch.setattr(providers, "discover", discover)
    monkeypatch.setattr(runtime, "bundled", lambda: False)
    monkeypatch.setattr(
        cluster,
        "result_identity",
        lambda _: ("job", "binding", SimpleNamespace(worker_sha256=_PIN)),
    )
    src = cr.water_reference()
    target = tmp_path / "copy"
    target.mkdir(mode=0o700)
    shape = sdk.ComputeResource(name=profile, cpus=4, gpus=0)
    digest = cloud_plan.transport_plan(shape, src.parent)["digest"]
    cloud_plan.transport_stage(shape, src.parent, target, digest)
    stream = io.BytesIO()
    assert wire.pack(target, stream) == ref["payload"]
    req = sdk.QuoteRequest(
        run_id=_SDK,
        files=tuple(sorted(workflows.water_inputs())),
        requirements=sdk.ResourceRequirements(cpus=4, qualified=True),
        partition="batch" if is_cluster else None,
        payload_sha256=ref["payload"],
    )
    native = SimpleNamespace(
        id=_NATIVE,
        water=True,
        route=route,
        profile=profile,
        payload_sha256=suite.payload_sha256,
        status=Mock(return_value={"state": "pending"}),
        recover=Mock(),
        result=Mock(),
    )
    plan = SimpleNamespace(
        id=_NATIVE,
        route=route,
        payload_sha256=suite.payload_sha256,
        repeat=is_cluster,
        submit=Mock(return_value=native),
    )
    planner = Mock(return_value=plan)
    monkeypatch.setattr(cr, "plan", planner)
    original = SimpleNamespace(id=_EVIDENCE, route=route, profile=profile, water=True)
    history = [SimpleNamespace(route="provider"), original]
    monkeypatch.setattr(cr, "jobs", lambda: tuple(history))
    monkeypatch.setattr(cr, "job", Mock(return_value=native))
    factory = module.demo_slurm if is_cluster else module.demo_local
    return SimpleNamespace(
        module=module,
        provider=factory(),
        factory=factory,
        planner=planner,
        plan=plan,
        history=history,
        native=native,
        request=req,
        payload=stream.getvalue(),
        profile=profile,
        cluster=is_cluster,
        folder=target,
        discover=discover,
        row=row,
    )


def test_entry_points_and_quote_only_review(lab):
    manifest = tomllib.loads((_EXAMPLE / "pyproject.toml").read_text())
    entries = manifest["project"]["entry-points"][sdk.ENTRY_POINT_GROUP]
    assert entries == {
        "demo-local": "chemrefine_lab:demo_local",
        "demo-slurm": "chemrefine_lab:demo_slurm",
    }
    provider = lab.provider
    assert provider.identity.endswith(_EVIDENCE)
    assert isinstance(provider, sdk.ComputeProvider)
    report = sdk.check_provider(provider, lab.request)
    assert report.quote_id == _NATIVE and report.cost_usd is None
    quote = provider.quote(lab.request)
    assert quote.repeat == lab.cluster and quote.expires_at <= time.time() + 600
    assert provider.quote(lab.request) == quote
    lab.planner.assert_called_once()
    assert lab.planner.call_args.kwargs["worker_sha256"] == (_PIN if lab.cluster else None)
    lab.plan.submit.assert_not_called()


def test_one_handoff_reconnect_and_result(lab):
    provider = lab.provider
    quote = provider.quote(lab.request)
    submit = sdk.Submission(lab.request, quote, lab.payload, acknowledge_previous=lab.cluster)

    def launch(*, acknowledge_previous):
        assert acknowledge_previous == lab.cluster
        assert (lab.module._root() / (_SDK + ".json")).is_file()
        return lab.native

    lab.plan.submit.side_effect = launch
    receipt = provider.submit(submit)
    assert receipt.provider_job_id == _NATIVE and receipt.state == "queued"
    lab.history.insert(0, lab.native)
    restored = lab.factory()
    assert restored.identity == provider.identity
    with pytest.raises(sdk.ConfigError, match="ready"):
        restored.results(_SDK)
    lab.native.recover.return_value = {"state": "transfer_failed"}
    assert restored.status(_SDK).state == "unknown"
    cr.job.assert_called_with(_NATIVE)
    done = {"state": "complete", "result_sha256": wire.pack(lab.folder)}
    lab.native.status.return_value = lab.native.recover.return_value = done
    lab.native.result.return_value = SimpleNamespace(
        folder=lab.folder / "000000", converged=True, agrees=True
    )
    assert restored.status(_SDK).result_sha256 == done["result_sha256"]
    assert restored.results(_SDK) == lab.payload
    # A newly issued quote can have a different expiry. Exercise the durable
    # duplicate guard independently of wall-clock boundaries.
    current = restored.quote(lab.request)
    with pytest.raises(sdk.ConfigError, match="Already submitted"):
        restored.submit(replace(submit, quote=current))
    lab.plan.submit.assert_called_once()
    lab.native.result.return_value.agrees = False
    with pytest.raises(sdk.ConfigError, match="verification"):
        restored.results(_SDK)


def test_modified_inputs_quotes_and_identity_fail_closed(lab):
    provider = lab.provider
    req = lab.request
    for change in (
        {"files": ("input.yaml",)},
        {"payload_sha256": "1" * 64},
        {"requirements": sdk.ResourceRequirements(cpus=5)},
    ):
        with pytest.raises(sdk.ConfigError):
            provider.quote(req.model_copy(update=change))
    quote = provider.quote(req)
    with pytest.raises(sdk.ConfigError, match="changed"):
        provider.quote(req.model_copy(update={"files": ("input.yaml",)}))
    bad = quote.model_copy(update={"cost_usd": 0.5})
    with pytest.raises(sdk.ConfigError, match="quote"):
        provider.submit(sdk.Submission(req, bad, lab.payload, True))
    with pytest.raises(ValueError):
        provider.submit(sdk.Submission(req, quote, lab.payload + b"extra", True))
    lab.plan.submit.assert_not_called()
    lab.discover.return_value = {lab.profile: lab.row.model_copy(update={"qualification": None})}
    with pytest.raises(sdk.ConfigError, match="verified"):
        provider.capabilities()
    with pytest.raises(sdk.ConfigError, match="Invalid"):
        provider.status("../invalid")
    lab.history.clear()
    with pytest.raises(sdk.ConfigError, match="native water"):
        lab.factory()


def test_lost_acceptance_is_resolved_by_original_id_only(lab):
    quote = lab.provider.quote(lab.request)
    submission = sdk.Submission(lab.request, quote, lab.payload, lab.cluster)
    lab.plan.submit.side_effect = TimeoutError("lost response")
    with pytest.raises(TimeoutError):
        lab.provider.submit(submission)
    restored = lab.factory()
    lab.native.recover.return_value = {"state": "running"}
    assert restored.status(_SDK).state == "running"
    cr.job.assert_called_once_with(_NATIVE)
    lab.plan.submit.assert_called_once()
    wrong = lab.module.LabProvider(lab.profile, _EVIDENCE, "unexpected")
    with pytest.raises(sdk.ConfigError, match="binding"):
        wrong.status(_SDK)
    lab.native.profile = "changed"
    with pytest.raises(sdk.ConfigError, match="Mismatched"):
        restored.status(_SDK)


def test_expired_offer_and_changed_worker_cannot_launch(lab, monkeypatch):
    provider = lab.provider
    clock = Mock(return_value=12345)
    monkeypatch.setattr(lab.module, "time", SimpleNamespace(time=clock))
    quote = provider.quote(lab.request)
    clock.return_value = quote.expires_at
    with pytest.raises(sdk.ConfigError, match="current"):
        provider.submit(sdk.Submission(lab.request, quote, lab.payload, lab.cluster))
    lab.plan.payload_sha256 = "e" * 64
    with pytest.raises(sdk.ConfigError, match="changed"):
        provider.quote(lab.request)
    if lab.cluster:
        monkeypatch.setattr(cluster, "result_identity", lambda _: ("job", "binding", None))
        with pytest.raises(sdk.ConfigError, match="pin"):
            provider.quote(lab.request)
    lab.plan.submit.assert_not_called()


def test_only_reference_energy_advertised_even_on_a_derivative_worker(lab):
    all_operations = sdk.CalculationCapability(
        engine="pyscf", operations=("energy", "gradient", "optimize", "frequencies")
    )
    lab.discover.return_value = {
        lab.profile: lab.row.model_copy(update={"calculations": (all_operations,)})
    }
    offered = lab.provider.capabilities()
    assert offered.supports("pyscf", "energy")
    assert not offered.supports("pyscf", "gradient")
    assert not offered.supports("pyscf", "frequencies")
    lab.planner.assert_not_called()
