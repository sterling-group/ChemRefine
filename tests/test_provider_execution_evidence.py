"""Offline verification of one completed provider evaluation and its saved environment."""

from __future__ import annotations

import shutil
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import chemrefine as cr
from chemrefine import cloud_plan, portable, provider_plugins, provider_runs
from chemrefine import remote_wire as wire
from chemrefine.broker import ResourceRequirements
from chemrefine.errors import ConfigError
from chemrefine.provider_execution_evidence import external_qualification
from chemrefine.provider_plugins import API_VERSION, ProviderPlugins, Quote, QuoteRequest
from chemrefine.provider_probe import Engine, Observation
from chemrefine.providers import ProviderCapabilities, QualificationSuite
from chemrefine.resources import ComputeResource


@pytest.fixture
def study(tmp_path, monkeypatch):
    """Build receipts directly without quoting, submitting or polling a provider."""
    for area in ("HOME", "XDG_STATE_HOME", "XDG_DATA_HOME", "XDG_CONFIG_HOME"):
        monkeypatch.setenv(area, str(tmp_path / area))
    forbidden = Mock(side_effect=AssertionError("unexpected provider operation"))
    monkeypatch.setattr(portable.Job, "recover", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    registry = ProviderPlugins()
    monkeypatch.setattr(provider_plugins, "plugins", registry)
    provider = SimpleNamespace(
        identity="test-service",
        api_version=API_VERSION,
        capabilities=forbidden,
        quote=forbidden,
        submit=forbidden,
        status=forbidden,
        results=forbidden,
    )
    registry.register("adapter", provider)
    resource = ComputeResource(name="machine", cpus=4, gpus=0)
    observation = Observation(
        system="Linux",
        architecture="x86_64",
        python_version="3.12.3",
        chemrefine_version=cr.__version__,
        engines=(Engine(name="pyscf", source="package", package="pyscf", version="2.15.1"),),
        usable_cpus=4,
    )
    row = ProviderCapabilities(
        resource=resource, observed=observation, observed_at=1, status="observed"
    )
    source = cr.water_reference().parent
    root = wire.directory("portable", "a" * 20, create=True)
    inputs = root / "inputs"
    inputs.mkdir(mode=0o700)
    plan = cloud_plan.transport_plan(resource, source)
    cloud_plan.transport_stage(resource, source, inputs, plan["digest"])
    job = portable.Job(
        id=root.name,
        profile="adapter",
        route="provider",
        digest=plan["digest"],
        payload_sha256=wire.pack(inputs),
        created=1,
    )
    wire.save(root / "intent.json", job)
    results = shutil.copytree(inputs, root / "results")
    folder = results / "000000"
    (folder / "success").touch()
    (folder / "status").write_bytes(b"0\n")
    log = folder / "outputs/step1/0/step1_0.runlog"
    log.parent.mkdir(parents=True)
    log.write_text("converged SCF energy = -76.2720009616933\n")
    table = folder / "outputs/steps.csv"
    table.write_text("Step,Energy type,Energy (Hartree)\n1,electronic,-76.27200096\n")
    request = QuoteRequest(
        run_id=job.id,
        payload_sha256=job.payload_sha256,
        requirements=ResourceRequirements(cpus=4),
        files=tuple(plan["files"]),
    )
    quote = Quote(
        run_id=job.id, payload_sha256=job.payload_sha256, quote_id="old-quote", expires_at=2
    )
    record = provider_runs._Run(
        api_version=API_VERSION,
        identity=provider.identity,
        profile=job.profile,
        digest=job.digest,
        request=request,
        quote=quote,
        acknowledge_previous=False,
        provider_job_id="native-1",
        state="complete",
        result_sha256=wire.pack(results),
        environment_sha256=QualificationSuite.water().fingerprint(resource, observation),
    )

    def save(**changes):
        wire.save(root / "provider.json", record.model_copy(update=changes))

    save()
    yield SimpleNamespace(
        job=job,
        row=row,
        provider=provider,
        folder=folder,
        root=root,
        table=table,
        log=log,
        save=save,
    )
    forbidden.assert_not_called()


def _verify(study):
    return external_qualification(study.job.profile, study.row, study.job.id)


def test_expired_quote_can_still_prove_the_prior_run(study):
    result = _verify(study)
    assert result.route == "provider" and result.run_id == study.job.id
    assert result.scope == "pyscf-water" and result.converged
    assert result.absolute_difference_hartree < result.tolerance_hartree
    assert result.scheduler_job_id is None and result.environment_at_run == "unrecorded"
    assert (
        "native-1" not in result.model_dump_json()
        and str(study.root) not in result.model_dump_json()
    )
    obs = study.row.observed.model_copy(update={"worker_sha256": "e" * 64})
    study.row = study.row.model_copy(update={"observed": obs})
    with pytest.raises(ConfigError):
        _verify(study)
    study.save(environment_sha256=QualificationSuite.water().fingerprint(study.row.resource, obs))
    pinned = _verify(study)
    assert pinned.environment_at_run == "worker_wheel" and pinned.worker_sha256 == "e" * 64


@pytest.mark.parametrize(
    "change",
    [
        {"identity": "different"},
        {"environment_sha256": None},
        {"provider_job_id": None},
        {"state": "transfer_pending"},
        {"result_sha256": "b" * 64},
    ],
)
def test_only_confirmed_identical_deployments_and_collected_results_qualify(study, change):
    study.save(**change)
    with pytest.raises(ConfigError, match="evidence"):
        _verify(study)


def test_wrong_alias_input_or_engine_cannot_qualify(study):
    with pytest.raises(ConfigError):
        external_qualification("other", study.row, study.job.id)
    declared = ProviderCapabilities(resource=study.row.resource, status="declared")
    with pytest.raises(ConfigError):
        external_qualification(study.job.profile, declared, study.job.id)
    empty = study.row.observed.model_copy(update={"engines": ()})
    with pytest.raises(ConfigError):
        external_qualification(
            study.job.profile, study.row.model_copy(update={"observed": empty}), study.job.id
        )
    (study.root / "inputs/000000/input.yaml").write_text("changed")
    with pytest.raises(ConfigError):
        _verify(study)


@pytest.mark.parametrize("problem", ["template", "failed", "unconverged", "energy"])
def test_checks_content_even_with_a_matching_result_digest(study, problem):
    if problem == "template":
        (study.folder / "templates/step1.py").write_bytes(b"changed")
    elif problem == "failed":
        (study.folder / "success").unlink()
    elif problem == "unconverged":
        study.log.write_bytes(b"no evidence\n")
    else:
        study.log.write_bytes(b"converged SCF energy = -75\n")
        study.table.write_bytes(b"Step,Energy type,Energy (Hartree)\n1,electronic,-75\n")
    study.save(result_sha256=wire.pack(study.folder.parent))
    with pytest.raises(ConfigError):
        _verify(study)
