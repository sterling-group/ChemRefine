"""Public provider discovery, explicit contact and scoped execution evidence."""

import json
import runpy
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

import chemrefine as cr
from chemrefine import compute, provider_evidence, provider_probe
from chemrefine.errors import ConfigError
from chemrefine.provider_probe import GPU, Engine, Observation, Partition
from chemrefine.providers import ProviderRegistry, QualificationSuite

RUN = "7" * 20


@pytest.fixture
def profiles(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    compute.add(
        {"kind": "ssh", "name": "lab", "host": "private-host", "max_cores": 4, "max_gpus": 0}
    )
    compute.add({"kind": "cluster", "name": "school", "host": "secret-scheduler", "max_cores": 8})
    compute.add(
        {
            "kind": "elastic",
            "name": "burst",
            "cpus": 4,
            "memory_gb": 8,
            "provider": "aws",
            "region": "us-east-1",
            "max_workers": 1,
            "max_minutes": 15,
            "hourly_usd": 1.5,
            "budget_usd": 50,
            "image_id": "ami-123abcd",
        }
    )
    compute.add(
        {
            "kind": "ibm",
            "name": "device",
            "account": "private-account",
            "instance": "private-instance",
        }
    )
    probe = Mock(side_effect=AssertionError("implicit contact"))
    monkeypatch.setattr(provider_probe, "probe", probe)
    monkeypatch.setattr(
        subprocess, "Popen", Mock(side_effect=AssertionError("unexpected subprocess"))
    )
    return probe


def observation():
    return Observation(
        system="Linux",
        architecture="x86_64",
        python_version="3.12.3",
        chemrefine_version="2.0.0.dev4",
        cpus=32,
        usable_cpus=16,
        memory_mb=64000,
        gpus=(GPU(model="Test GPU"),),
        engines=(Engine(name="pyscf", version="2.15.1", source="package", package="pyscf"),),
    )


def test_offline_and_provisioned_snapshots(profiles, capsys):
    registry = cr.resources.discover()
    registry.show()
    assert {row.name for row in registry.providers} == {"here", "lab", "burst", "school"}
    assert registry["lab"].status == "declared" and registry["lab"].observed is None
    assert registry["lab"].configured_hourly_usd is None
    assert registry["burst"].configured_hourly_usd == 1.5
    assert registry["burst"].status == "on_demand"
    assert registry.qualified_for("pyscf-water") == ()
    output = registry.model_dump_json() + capsys.readouterr().out
    for private in (
        "private-host",
        "secret-scheduler",
        "ami-123abcd",
        "private-account",
        "private-instance",
        "budget_usd",
    ):
        assert private not in output
    assert cr.resources.discover(on="burst", live=True)["burst"].observed is None
    with pytest.raises(ConfigError, match="evidence_rejected"):
        cr.resources.qualify(RUN, on="burst")
    with pytest.raises(KeyError):
        registry["device"]
    profiles.assert_not_called()


@pytest.mark.parametrize(
    "options",
    [
        {"live": True},
        {"live": "yes", "on": "here"},
        {"on": []},
        {"on": ["lab", "lab"]},
        {"on": ["lab", "no-such-target"], "live": True},
        {"on": "private-host", "live": True},
        {"on": "device", "live": True},
        {"on": "here", "runs": {"here": RUN}},
        {"on": "here", "live": True, "runs": {"school": RUN}},
        {"on": "lab", "live": True, "runs": {"lab": "../.."}},
    ],
)
def test_invalid_selection_never_contacts_anything(profiles, options):
    with pytest.raises(ConfigError):
        cr.resources.discover(**options)
    profiles.assert_not_called()


def test_partial_observations_and_rejected_receipts(profiles, monkeypatch, capsys):
    local = observation()
    sched = Observation(
        system="Linux",
        architecture="x86_64",
        python_version="3.11.0",
        chemrefine_version="2.0.0.dev4",
        partitions=(
            Partition(name="cpu-preempt", state="up", node_state="mix", nodes=4, cpus_per_node=96),
        ),
    )
    profiles.side_effect = [ConfigError("secret"), local, sched, local]
    verify = Mock(side_effect=ConfigError("job details"))
    monkeypatch.setattr(provider_evidence, "qualify", verify)
    r = cr.resources.discover(
        on=["lab", "here", "school"], live=True, runs={"here": RUN, "school": RUN}
    )
    assert r["lab"].issue == "probe_failed"
    assert r["here"].status == "observed" and r["here"].issue == "evidence_rejected"
    assert r["school"].issue == "engine_not_observed"
    assert [c.args[0].name for c in profiles.call_args_list] == ["lab", "here", "school"]
    r.show()
    out = capsys.readouterr().out
    assert "cpu-preempt" in out and "Test GPU" in out and "2.15.1" in out
    assert "secret" not in out and "job details" not in out
    verify.assert_called_once()
    assert cr.resources.discover(on="here", live=True)["here"].qualification is None
    with pytest.raises(ConfigError, match="engine"):
        QualificationSuite.water().verify(r["school"].resource, sched, RUN)


def test_matches_are_per_scope_and_snapshots_retain_distinct_names(profiles, monkeypatch):
    def check(
        resource, run_id, *, engine_version, environment_sha256, worker_sha256, hostname_sha256
    ):
        suite = QualificationSuite.water()
        return provider_evidence.Qualification(
            scope=suite.scope,
            workflow_version=suite.version,
            engine=suite.engine,
            engine_version=engine_version,
            environment_sha256=environment_sha256,
            worker_sha256=worker_sha256,
            payload_sha256=suite.payload_sha256,
            result_sha256="d" * 64,
            run_id=run_id,
            route=resource.route,
            created_ns=1,
            method="PBE/def2-SVP",
            energy_hartree=-76.27200096169335,
            reference_hartree=-76.27200096169335,
            tolerance_hartree=1e-6,
            absolute_difference_hartree=0.0,
            environment_at_run="unrecorded",
            scheduler_job_id=None,
        )

    monkeypatch.setattr(provider_evidence, "qualify", check)
    obs = observation()
    profiles.side_effect = [
        obs,
        obs.model_copy(update={"free_disk_mb": 54}),
        obs.model_copy(update={"python_version": "3.12.5"}),
    ]
    wrong = obs.engines[0].model_copy(update={"package": "other"})
    assert (
        QualificationSuite.water().engine_version(obs.model_copy(update={"engines": (wrong,)}))
        is None
    )
    r = cr.resources.discover(on="here", live=True, runs={"here": RUN})
    assert r.qualified_for("pyscf-water") == (r["here"],) and not r.qualified_for("other")
    evidence = cr.resources.qualify(RUN, on="here")
    assert evidence == r["here"].qualification
    assert evidence.environment_sha256 != cr.resources.qualify(RUN).environment_sha256
    other = cr.resources.discover(on="here")
    registry = ProviderRegistry.combine(mac=other, quac=r)
    assert (
        registry["mac:here"].qualification is None
        and registry["quac:here"].qualification == evidence
    )
    assert ProviderRegistry.model_validate_json(registry.model_dump_json()) == registry
    with pytest.raises(ConfigError, match="controller"):
        ProviderRegistry.combine(**{"a:b": r})
    with pytest.raises(ConfigError, match="original"):
        ProviderRegistry.combine(lab=registry)
    with pytest.raises(ValidationError, match="Duplicate"):
        ProviderRegistry(providers=r.providers * 2)
    msg = json.loads(r.model_dump_json())
    for field, value in [
        ("scope", "other"),
        ("tolerance_hartree", 2.0),
        ("environment_sha256", "f" * 64),
    ]:
        altered = json.loads(r.model_dump_json())
        altered["providers"][0]["qualification"][field] = value
        with pytest.raises(ValidationError, match="Inconsistent"):
            ProviderRegistry.model_validate_json(json.dumps(altered))
    msg["providers"][0]["qualification"]["energy_hartree"] = 0
    with pytest.raises(ValidationError, match="Inconsistent"):
        ProviderRegistry.model_validate_json(json.dumps(msg))
    msg["providers"][0]["status"] = "declared"
    with pytest.raises(ValidationError, match="Observation"):
        ProviderRegistry.model_validate_json(json.dumps(msg))


def test_example_starts_offline(profiles, capsys):
    main = runpy.run_path(str(Path(__file__).parents[1] / "examples/provider_discovery.py"))["main"]
    main(["--json"])
    assert ProviderRegistry.model_validate_json(capsys.readouterr().out)["lab"].status == "declared"
    with pytest.raises(SystemExit):
        main(["--run", "lab", RUN])
    profiles.assert_not_called()


def test_package_exposes_resources_lazily(monkeypatch):
    module = cr.resources
    monkeypatch.delattr(cr, "resources")
    assert cr.resources is module
