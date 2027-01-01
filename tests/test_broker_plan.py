"""Exercise broker offers through portable plans with no live worker or scheduler."""

from __future__ import annotations

import shutil
import subprocess
import time
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import chemrefine as cr
from chemrefine import (
    broker,
    cluster,
    compute,
    pool_store,
    portable,
    providers,
    remote,
    runtime,
    slurm_review,
    worker_setup,
    workflows,
)
from chemrefine import remote_wire as wire
from chemrefine.broker import ResourceBroker, ResourceRequirements
from chemrefine.errors import ConfigError
from chemrefine.provider_evidence import Qualification
from chemrefine.provider_probe import Engine, Observation, Partition
from chemrefine.providers import ProviderCapabilities, ProviderRegistry, QualificationSuite

_RUNS = {"here": "1" * 20, "school": "2" * 20, "lab": "3" * 20}
_PIN = "c" * 64


def _provider(name, *, memory=64000, version="2.15.1", checksum="a" * 64, wheel=_PIN):
    """Rebuild a self-consistent observation after any simulated change."""
    resource = compute.get_resource(name)
    scheduler = resource.kind == "cluster"
    obs = Observation(
        system="Linux",
        architecture="x86_64",
        python_version="3.12.3",
        chemrefine_version=cr.__version__,
        engines=(Engine(name="pyscf", source="package", package="pyscf", version=version),),
        hostname_sha256="d" * 64,
        worker_sha256=wheel if scheduler else None,
        usable_cpus=None if scheduler else 8,
        cpus=None if scheduler else 8,
        memory_mb=None if scheduler else memory,
        partitions=(
            Partition(
                name="cpu-preempt",
                state="up",
                node_state="idle",
                nodes=2,
                cpus_per_node=64,
                max_minutes=60,
                memory_mb_per_node=memory,
            ),
        )
        if scheduler
        else (),
    )
    ref = workflows.slurm_reference()
    evidence = Qualification(
        scope=ref["id"],
        workflow_version=ref["version"],
        engine=ref["extra"],
        engine_version=version,
        method="PBE/def2-SVP",
        run_id=_RUNS[name],
        created_ns=1,
        route=resource.route,
        payload_sha256=ref["payload"],
        result_sha256=checksum,
        worker_sha256=obs.worker_sha256,
        scheduler_job_id="791" if scheduler else None,
        environment_sha256=QualificationSuite.water().fingerprint(resource, obs),
        environment_at_run="worker_wheel" if scheduler else "unrecorded",
        energy_hartree=ref["energy_hartree"],
        reference_hartree=ref["energy_hartree"],
        tolerance_hartree=ref["tolerance_hartree"],
        absolute_difference_hartree=0.0,
    )
    return ProviderCapabilities(
        resource=resource,
        status="observed",
        observed=obs,
        observed_at=int(time.time()),
        qualification=evidence,
    )


@pytest.fixture
def site(tmp_path, monkeypatch):
    for key in ("HOME", "XDG_STATE_HOME", "XDG_DATA_HOME", "XDG_CONFIG_HOME"):
        monkeypatch.setenv(key, str(tmp_path / key))
    no_launch = Mock(side_effect=AssertionError("unexpected execution or live service"))
    monkeypatch.setattr(subprocess, "Popen", no_launch)
    monkeypatch.setattr(remote, "_ssh", no_launch)
    monkeypatch.setattr(cluster, "_ssh", no_launch)
    monkeypatch.setattr(portable, "_local_runtime", Mock())
    monkeypatch.setattr(portable, "preflight_backends", Mock())
    monkeypatch.setattr(
        compute, "_here", lambda: compute.Target(name="here", kind="local", max_cores=8, max_gpus=0)
    )
    for name, kind, host in (("school", "cluster", "g2"), ("lab", "ssh", "station")):
        compute.add({"name": name, "kind": kind, "host": host, "max_cores": 8, "max_gpus": 0})
    rows = {name: _provider(name) for name in _RUNS}

    def discover(*, on, live, runs=None):
        assert live is True
        selected = []
        for name in [on] if isinstance(on, str) else on:
            row = rows[name]
            if (runs or {}).get(name) != _RUNS[name]:
                row = row.model_copy(update={"qualification": None})
            selected.append(row)
        return ProviderRegistry(providers=tuple(selected))

    inspect = Mock(side_effect=discover)
    monkeypatch.setattr(providers, "discover", inspect)
    yield SimpleNamespace(rows=rows, discover=inspect, source=cr.water_reference())
    no_launch.assert_not_called()


def _find(*names, qualified=True):
    return cr.resources.find(
        on=list(names),
        runs={n: _RUNS[n] for n in names} if qualified else None,
        engine="pyscf",
        cpus=4,
        memory_gb=8,
        qualified=qualified,
    )


def test_offline_report_cannot_authorize_a_plan(site):
    registry = ProviderRegistry(providers=(site.rows["here"],))
    offers = ResourceBroker(registry).find(ResourceRequirements(engine="pyscf", cpus=4))
    assert offers[0].name == "here"
    with pytest.raises(ConfigError):
        cr.plan(site.source, on=offers[0])
    site.discover.assert_not_called()
    assert not cr.jobs()


def test_selected_reference_offer_preserves_scientific_and_cpu_constraints(site, tmp_path):
    offers = _find("here", "school")
    assert {o.name for o in offers} == {"here", "school"}
    plan = offers.plan(site.source)
    plan.show()
    assert plan.profile == "here" and plan.cpus_per_job == (4,)
    assert plan.payload_sha256 == workflows.slurm_reference()["payload"]
    with pytest.raises(ConfigError):
        cr.plan(site.source, on=offers[0], min_cpus=5)
    custom = shutil.copytree(site.source.parent, tmp_path / "custom")
    with (custom / "step1.xyz").open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ConfigError):
        cr.plan(custom / "input.yaml", on=offers[0])
    offer = _find("here", qualified=False)[0]
    assert cr.plan(custom / "input.yaml", on=offer).profile == "here"
    config = custom / "input.yaml"
    config.write_text(config.read_text().replace("cores: 4", "cores: 2"))
    with pytest.raises(ConfigError):
        cr.plan(config, on=offer)
    assert not cr.jobs()


def test_first_offer_no_longer_fits_does_not_fall_back(site):
    offers = _find("here", "lab")
    site.rows[offers[0].name] = _provider(offers[0].name, memory=1024)
    with pytest.raises(ConfigError):
        offers.plan(site.source)
    assert not cr.jobs()


@pytest.mark.parametrize(
    "change", [{"version": "2.15.0"}, {"checksum": "b" * 64}, {"memory": 1024}]
)
def test_drift_after_review_stops_before_ssh_handoff(site, change):
    plan = cr.plan(site.source, on=_find("lab")[0])
    assert plan.route == "remote"
    site.rows["lab"] = _provider("lab", **change)
    with pytest.raises(ConfigError):
        plan.submit()
    assert not cr.jobs()


@pytest.fixture
def scheduler(site, monkeypatch):
    monkeypatch.setattr(slurm_review, "verify_alias", Mock())
    monkeypatch.setattr(
        cluster,
        "check",
        Mock(
            return_value={
                "version": cr.__version__,
                "ready": True,
                "partitions": ["cpu-preempt"],
                "worker_check_ms": 1,
            }
        ),
    )
    inspect = Mock(
        return_value={"cursor": "a" * 64, "previous": "791", "count": 1, "available_mb": 1024}
    )
    monkeypatch.setattr(cluster, "inspect", inspect)
    return inspect


def test_qualified_schedule_pins_worker_and_recovers_exact_submission(
    site, scheduler, monkeypatch, tmp_path
):
    """A previous qualification does not acknowledge the native scheduler repeat."""
    ledger = []
    tree = tmp_path / "worker"

    def transport(host, command, source, response, *, timeout):
        request = wire.read(source, cluster.Request)
        ledger.append(request)
        ticket = request.ticket
        assert cr.job(ticket.run_id).profile == "school"
        if request.action == "launch":
            wire.unpack(source, tree, ticket.payload)
            response.write(wire.line(cluster.Reply(ticket=ticket, job_id="792", state="queued")))
        else:
            assert request.action == "recover" and ticket == ledger[0].ticket and not source.read()
            folder = tree / "000000"
            (folder / "success").touch()
            (folder / "status").write_bytes(b"0\n")
            (folder / "outputs").mkdir()
            (folder / "outputs/steps.csv").write_bytes(
                b"Step,Energy type,Energy (Hartree)\n1,electronic,-76.27200096\n"
            )
            response.write(
                wire.line(
                    cluster.Reply(
                        ticket=ticket, job_id="792", state="complete", checksum=wire.pack(tree)
                    )
                )
            )
            wire.pack(tree, response)

    monkeypatch.setattr(cluster, "_ssh", transport)
    offer = _find("school")[0]
    assert offer.partitions == ("cpu-preempt",)
    with pytest.raises(ConfigError):
        cr.plan(site.source, on=offer, partition="unlisted")
    with pytest.raises(ConfigError):
        cr.plan(site.source, on=offer, partition="cpu-preempt", worker_sha256="b" * 64)
    plan = cr.plan(site.source, on=offer, partition="cpu-preempt")
    assert scheduler.call_args.args[1]["wheel"] == _PIN
    assert plan.repeat
    with pytest.raises(ConfigError, match="Previous"):
        plan.submit()
    assert not cr.jobs() and not ledger
    job = plan.submit(acknowledge_previous=True)
    assert job.id == plan.id and job.status()["job_id"] == "792"
    assert cr.job(plan.id).result(timeout=0).agrees
    assert [req.action for req in ledger] == ["launch", "recover"]


def test_empty_search_and_unknown_objects_never_create_plans(site):
    offers = cr.resources.find(engine="unseen")
    assert not offers and offers.rejected[0].name == "here"
    with pytest.raises(ConfigError, match="No matching"):
        offers.plan(site.source)
    with pytest.raises(ConfigError, match="profile name"):
        cr.plan(site.source, on=site.rows["here"])
    assert not cr.jobs()


def test_stale_offer_or_repointed_target_rejected_before_live_refresh(site):
    offer = _find("lab")[0]
    site.discover.reset_mock()
    with pytest.raises(ConfigError, match="expired"):
        cr.plan(site.source, on=replace(offer, _expires=0))
    compute.remove("lab")
    compute.add(
        {"name": "lab", "host": "replacement", "kind": "ssh", "max_cores": 8, "max_gpus": 0}
    )
    with pytest.raises(ConfigError, match="profile"):
        cr.plan(site.source, on=offer)
    site.discover.assert_not_called()
    assert not cr.jobs()


def test_full_workflow_must_fit_saved_pool_before_review(site):
    draft: dict = {
        "name": "office",
        "members": [{"profile": "here", "minutes": 15}],
        "policy": {"deadline_minutes": 60, "max_cpus": 2},
    }
    pool_store.save(pool_store.parse(draft))
    selected = cr.resources.find(pool="office", cpus=1)
    with pytest.raises(ConfigError, match="pool limits"):
        selected.plan(site.source)
    pool_store.remove("office")
    draft["policy"]["max_cpus"] = 4
    pool_store.save(pool_store.parse(draft))
    with pytest.raises(ConfigError, match="pool changed"):
        selected.plan(site.source)
    assert cr.resources.find(pool="office", cpus=4).plan(site.source).profile == "here"
    assert not cr.jobs()


@pytest.mark.parametrize(
    "update",
    [
        {"cpus": 2},
        {"memory_gb": 2},
        {"minutes": 30},
        {"partition": "wrong"},
        {"name": "other"},
        {"python": "/other/bin/python"},
        {"memory_gb": 1024},
    ],
)
def test_explicit_slurm_reservation_fits_the_same_offer(site, update):
    offers = cr.resources.find(on="school", cpus=4, memory_gb=8, walltime_minutes=15)
    allocation = cluster.Allocation(
        name="school", partition="cpu-preempt", cpus=4, gpus=0, memory_gb=8, minutes=15
    )
    with pytest.raises(ConfigError, match=r"allocation|RAM"):
        offers.plan(
            site.source, partition="cpu-preempt", allocation=allocation.model_copy(update=update)
        )
    assert not cr.jobs()


def test_bundled_plan_must_match_qualified_worker(site, scheduler, monkeypatch):
    monkeypatch.setattr(runtime, "bundled", lambda: True)
    offer = _find("school")[0]
    monkeypatch.setattr(worker_setup, "desktop_identity", lambda: ("e" * 40, "f" * 64))
    with pytest.raises(ConfigError, match=r"worker|pin"):
        cr.plan(site.source, on=offer)
    scheduler.assert_not_called()
    monkeypatch.setattr(worker_setup, "desktop_identity", lambda: ("e" * 40, _PIN))
    plan = cr.plan(site.source, on=offer)
    assert scheduler.call_args.args[1]["wheel"] == _PIN
    assert plan.profile == "school" and not cr.jobs()


def test_reviewed_partition_disappeared_while_another_still_fits(site, scheduler):
    plan = cr.plan(site.source, on=_find("school")[0])
    school = site.rows["school"]
    other = school.observed.partitions[0].model_copy(update={"name": "different"})
    observed = school.observed.model_copy(update={"partitions": (other,)})
    site.rows["school"] = school.model_copy(update={"observed": observed})
    with pytest.raises(ConfigError, match="partition"):
        plan.submit(acknowledge_previous=True)
    assert not cr.jobs()


def test_named_engine_and_available_software_must_fit_real_step_types(site, tmp_path):
    other = workflows.copy_workflow("first-run", tmp_path / "other")
    with pytest.raises(ConfigError, match="Missing workflow software"):
        cr.resources.find(engine="pyscf").plan(other)
    row = site.rows["here"]
    engines = (*row.observed.engines, Engine(name="orca", source="executable"))
    observed = row.observed.model_copy(update={"engines": engines})
    site.rows["here"] = row.model_copy(update={"observed": observed})
    with pytest.raises(ConfigError, match="does not occur"):
        cr.resources.find(engine="pyscf").plan(other)
    assert cr.resources.find(engine="orca").plan(other).profile == "here"
    assert not cr.jobs()


def test_custom_slurm_review_preserves_user_allocation(site, scheduler, tmp_path):
    source = workflows.copy_workflow("pyscf-water", tmp_path / "study")
    offers = cr.resources.find(on="school", cpus=4, memory_gb=8, walltime_minutes=30)
    allocation = cluster.Allocation(
        name="school", partition="cpu-preempt", cpus=4, gpus=0, memory_gb=16, minutes=30
    )
    plan = offers.plan(source, allocation=allocation)
    assert plan.profile == "school" and plan.cpus_per_job == (4,)
    assert plan._review.job == allocation
    assert scheduler.call_args.args[1]["water"] is False and not cr.jobs()


def test_replacing_the_profile_during_discovery_invalidates_the_offer(site):
    discover = site.discover.side_effect

    def replace_profile(**kwargs):
        result = discover(**kwargs)
        compute.remove("lab")
        compute.add({"name": "lab", "host": "other", "kind": "ssh", "max_cores": 8, "max_gpus": 0})
        return result

    site.discover.side_effect = replace_profile
    with pytest.raises(ConfigError, match="changed during discovery"):
        _find("lab")
    assert not cr.jobs()


def test_offers_preserve_order_and_reject_unknown_software(site, capsys):
    req = ResourceRequirements(engine="pyscf", cpus=4, qualified=True)
    rows = (site.rows["school"], site.rows["here"], site.rows["lab"])
    broker = ResourceBroker(ProviderRegistry(providers=rows))
    offers = broker.find(req)
    assert [x.name for x in offers] == ["school", "here", "lab"]
    assert len(offers) == 3
    offers.show()
    assert "snapshot" in capsys.readouterr().out
    live = _find("lab", "here")
    live.show()
    assert "live" in capsys.readouterr().out
    for options, reason in [
        ({"engine": "missing"}, "not detected"),
        ({"engine_version": "2.0"}, "version"),
        ({"scope": "unverified"}, "Missing verified"),
        ({"gpus": 1}, "no GPUs"),
        ({"cpus": 5}, "four CPU"),
    ]:
        blocked = broker.find(req.model_copy(update=options))
        assert not blocked
        blocked.show()
        assert reason in capsys.readouterr().out
    short = broker.find(ResourceRequirements(qualified=True, memory_gb=10))
    assert [x.name for x in short] == ["here", "lab"]
    assert "15 minutes" in short.rejected[0].reasons[0]
    assert not cr.resources.find(qualified=True)
    with pytest.raises(ValueError, match="version"):
        cr.resources.find(engine_version="2.3.4")
    with pytest.raises(ValueError, match="positive"):
        cr.resources.find(accelerator="gpu")
    previous = site.rows["here"]
    incompatible = previous.observed.model_copy(update={"chemrefine_version": "99.0.0"})
    site.rows["here"] = previous.model_copy(update={"observed": incompatible})
    assert "version" in cr.resources.find().rejected[0].reasons[0]


def test_live_pool_avoids_contacting_paid_targets(site):
    compute.add({"kind": "cloud", "name": "charged", "host": "hidden", "max_cores": 8})
    pool_store.save(
        pool_store.parse(
            {
                "name": "team",
                "members": [
                    {"profile": "lab", "hourly_usd": 2, "minutes": 1},
                    {"profile": "charged", "minutes": 1},
                    {"profile": "here", "minutes": 1},
                ],
                "policy": {"deadline_minutes": 60, "max_cpus": 4},
            }
        )
    )
    with pytest.raises(ConfigError, match="either"):
        cr.resources.find(pool="team", on="here")
    with pytest.raises(ConfigError, match="outside"):
        cr.resources.find(pool="team", runs={"school": _RUNS["school"]})
    assert not cr.resources.find(pool="team", cpus=8)
    site.discover.assert_not_called()
    result = cr.resources.find(pool="team")
    assert [r.name for r in result] == ["here"]
    assert {r.name for r in result.rejected} == {"lab", "charged"}
    assert site.discover.call_args.kwargs["on"] == ("here",)


def test_auto_evidence_and_local_one_time_handoff(site, monkeypatch):
    latest = SimpleNamespace(profile="here", route="run", id=_RUNS["here"], water=True)
    older = SimpleNamespace(profile="here", route="run", id="a" * 20, water=True)
    ignored = SimpleNamespace(profile="school", route="cluster", id="b" * 20, water=False)
    plugin = SimpleNamespace(profile="here", route="provider", id="c" * 20, water=True)
    start = Mock()
    with monkeypatch.context() as patch:
        patch.setattr(portable, "jobs", lambda: (plugin, latest, older, ignored))
        assert not cr.resources.find(qualified=True, runs={"here": older.id})
        match = cr.resources.find(qualified=True)
        assert match[0].provider.qualification.run_id == latest.id
    monkeypatch.setattr(portable.remote_worker, "start", start)
    plan = match.plan(site.source)
    job = plan.submit()
    assert job.id == plan.id
    with pytest.raises(ConfigError, match="claimed"):
        plan.submit()
    assert cr.jobs() == (job,)
    start.assert_called_once()


def test_workflow_needs_more_than_search_floor(site):
    row = site.rows["lab"]
    cramped = row.observed.model_copy(update={"usable_cpus": 2})
    offer = cr.resources.find(on="lab")[0]
    site.rows["lab"] = row.model_copy(update={"observed": cramped})
    with pytest.raises(ConfigError, match="changed"):
        cr.plan(site.source, on=offer)
    with pytest.raises(ConfigError, match="CPU capacity"):
        cr.resources.find(on="lab").plan(site.source)
    site.rows["lab"] = row
    from chemrefine.config import load_config
    from chemrefine.resources import ResourceRequest

    config = load_config(site.source)
    step = ResourceRequest(cpus_per_task=4, memory_mb=50000).model_dump()
    fit = {
        "max_cores": 8,
        "max_gpus": None,
        "steps": [step],
    }
    with pytest.raises(ConfigError, match="memory"):
        offer.check_workflow("fake", fit, config)
    step["gpus"] = 1
    with pytest.raises(ConfigError, match="GPU requirement"):
        offer.check_workflow("fake", fit, config)
    model = replace(offer, requirements=ResourceRequirements(gpus=1, accelerator="GPU"))
    with pytest.MonkeyPatch.context() as patch, pytest.raises(ConfigError, match="inventory only"):
        patch.setattr(type(model), "recheck", lambda self: row)
        cr.plan(site.source, on=model)
    pool = pool_store.parse(
        {
            "name": "team",
            "members": [{"profile": "lab", "minutes": 2}],
            "policy": {"max_cpus": 8, "max_gpus": 1, "deadline_minutes": 15},
        }
    )
    with pytest.raises(ConfigError, match="explicit concurrent"):
        replace(model, _pool=pool).check_workflow("fake", fit, config)


def test_capacity_drifts_after_offer(site):
    choice = _find("school")[0]
    prev = site.rows["school"]
    group = prev.observed.partitions[0].model_copy(update={"state": "down"})
    obs = prev.observed.model_copy(update={"partitions": (group,)})
    site.rows["school"] = prev.model_copy(update={"observed": obs})
    with pytest.raises(ConfigError, match="capacity"):
        choice.recheck()
    assert not cr.jobs()


def test_offer_expiring_during_live_refresh_is_refused(site, monkeypatch):
    clock = Mock(return_value=200.0)
    monkeypatch.setattr(broker, "time", SimpleNamespace(monotonic=clock))
    offer = _find("lab")[0]
    discover = site.discover.side_effect

    def slow_refresh(**kwargs):
        clock.return_value += 900
        return discover(**kwargs)

    site.discover.side_effect = slow_refresh
    with pytest.raises(ConfigError, match="expired"):
        offer.recheck()
    assert not cr.jobs()


def test_recheck_preserves_usable_choices_but_rejects_disjoint_partitions(site):
    school = site.rows["school"]
    default = school.observed.partitions[0]
    other = default.model_copy(update={"name": "other"})
    added = default.model_copy(update={"name": "new"})

    def partitions(*groups):
        observed = school.observed.model_copy(update={"partitions": groups})
        site.rows["school"] = school.model_copy(update={"observed": observed})

    partitions(default, other)
    offer = _find("school")[0]
    partitions(other, added)
    assert offer.resolve("other", None, None)[0] == "other"
    with pytest.raises(ConfigError, match="partition"):
        offer.resolve("new", None, None)
    partitions(added)
    with pytest.raises(ConfigError, match="partition"):
        offer.recheck()
    assert not cr.jobs()


def test_pool_limits_changed_during_refresh_require_a_new_offer(site):
    pool = {
        "name": "office",
        "members": [{"profile": "here", "minutes": 2}],
        "policy": {"deadline_minutes": 60, "max_cpus": 4},
    }
    pool_store.save(pool_store.parse(pool))
    offer = cr.resources.find(pool="office", cpus=4)[0]
    discover = site.discover.side_effect

    def lower_limit(**kwargs):
        pool_store.remove("office")
        changed = {**pool, "policy": {"deadline_minutes": 60, "max_cpus": 2}}
        pool_store.save(pool_store.parse(changed))
        return discover(**kwargs)

    site.discover.side_effect = lower_limit
    with pytest.raises(ConfigError, match="pool changed"):
        offer.recheck()
    assert not cr.jobs()
