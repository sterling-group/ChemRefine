"""Public adapter API across quote, single handoff, restart, collection and cancellation."""

from __future__ import annotations

import shutil
import subprocess
import time
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import chemrefine as cr
from chemrefine import provider_plugins, provider_runs, workflows
from chemrefine import provider_sdk as sdk
from chemrefine.errors import ConfigError


class FixtureProvider:
    api_version = sdk.API_VERSION
    identity = "fixture-1"

    def __init__(self, path):
        self.tree = path / "tree"
        self.calls = []
        self.expiry = int(time.time()) + 60
        self.price = 0.0
        self.repeat = False
        self.reply = None
        self.drop = False
        self.changing = False
        self.received = None
        self.row = sdk.ProviderCapabilities(
            resource=sdk.ComputeResource(name="site", cpus=8, gpus=0, kind="ssh"),
            observed=sdk.Observation(
                system="Linux",
                architecture="x86_64",
                python_version="3.12.0",
                chemrefine_version=cr.__version__,
                usable_cpus=8,
                memory_mb=32000,
                engines=(
                    sdk.Engine(name="pyscf", source="package", package="pyscf", version="2.15.1"),
                ),
            ),
            status="observed",
            observed_at=int(time.time()),
        )

    def capabilities(self):
        return self.row

    def quote(self, request):
        self.calls.append("quote")
        if self.changing:
            self.identity = "different"
        return sdk.Quote(
            quote_id="price",
            cost_usd=self.price,
            run_id=request.run_id,
            payload_sha256=request.payload_sha256,
            expires_at=self.expiry,
            repeat=self.repeat,
        )

    def submit(self, submission):
        self.calls.append("submit")
        self.received = submission
        req = submission.request
        assert cr.job(req.run_id).status()["state"] == "unknown"
        sdk.unpack_inputs(submission, self.tree)
        self.reply = sdk.Receipt(
            run_id=req.run_id,
            payload_sha256=req.payload_sha256,
            provider_job_id="native",
            state="running",
        )
        if self.drop:
            raise TimeoutError("untrusted message")
        return self.reply

    def status(self, run_id):
        self.calls.append("status")
        assert self.reply.run_id == run_id
        return self.reply

    def results(self, run_id):
        self.calls.append("results")
        assert self.reply.run_id == run_id
        return sdk.pack_results(self.tree)

    def finish(self):
        study = self.tree / "000000"
        (study / "outputs").mkdir()
        (study / "outputs/steps.csv").write_text(
            "Step,Energy type,Energy (Hartree)\n1,electronic,-76.27200096169335\n"
        )
        log = study / "outputs/step1/0/step1_0.runlog"
        log.parent.mkdir(parents=True)
        log.write_text(
            "host=test\ncores=4\nexit_code=0\nconverged SCF energy = -76.27200096169335\n"
        )
        (study / "status").write_text("0\n")
        (study / "success").touch()
        self.reply = self.reply.model_copy(
            update={"state": "complete", "result_sha256": sdk.result_digest(self.tree)}
        )

    def cancel(self, run_id):
        self.calls.append("cancel")
        assert self.reply.run_id == run_id
        self.reply = self.reply.model_copy(update={"state": "cancelled"})
        return self.reply


@pytest.fixture
def site(tmp_path, monkeypatch):
    for var in ("HOME", "XDG_CONFIG_HOME", "XDG_STATE_HOME", "XDG_DATA_HOME"):
        monkeypatch.setenv(var, str(tmp_path / var))
    monkeypatch.setattr(
        subprocess, "Popen", Mock(side_effect=AssertionError("unexpected subprocess"))
    )

    reg = sdk.ProviderPlugins()
    for mod in (sdk, provider_plugins, provider_runs):
        monkeypatch.setattr(mod, "plugins", reg)
    provider = FixtureProvider(tmp_path)
    cr.providers.register("external", provider)
    return provider


def offers():
    return cr.resources.find(provider="external", engine="pyscf", cpus=4)


def plan():
    return offers().plan(cr.water_reference())


def test_entry_point_and_end_to_end_lost_reply(site, monkeypatch, capsys):
    factory = Mock(return_value=site)
    entry = SimpleNamespace(name="from-wheel", load=Mock(return_value=factory))
    monkeypatch.setattr(provider_plugins.metadata, "entry_points", lambda **kwargs: [entry])
    assert cr.providers.available() == ("from-wheel",)
    entry.load.assert_not_called()
    assert cr.providers.load("from-wheel") is site
    assert [o.name for o in cr.resources.find(provider=["external", "from-wheel"])] == [
        "external",
        "from-wheel",
    ]
    reviewed = plan()
    reviewed.show()
    assert "0.0 USD" in capsys.readouterr().out
    assert site.calls == ["quote"] and not cr.jobs()
    assert not hasattr(reviewed.provider_review.request, "payload")
    site.drop = True
    job = reviewed.submit()
    assert job.route == "provider" and job.id == reviewed.id
    assert job.status()["state"] == "unknown" and site.calls.count("submit") == 1
    sdk.plugins.unregister("external")
    with pytest.raises(ConfigError):
        cr.job(job.id).recover()
    cr.providers.register("external", site)
    assert cr.job(job.id).recover()["state"] == "running"
    with pytest.raises(ConfigError, match="claimed"):
        reviewed.submit()
    assert not cr.resources.find(qualified=True, provider="external")
    site.finish()
    assert cr.job(job.id).result(timeout=0).agrees
    sdk.plugins.unregister("external")
    assert (
        cr.job(job.id).result(timeout=0).energy_hartree
        == workflows.slurm_reference()["energy_hartree"]
    )
    assert site.calls.count("submit") == site.calls.count("results") == 1


def test_explicit_charge_unknown_cost_and_repeat_guards(site, capsys):
    site.price = None
    site.repeat = True
    proposal = plan()
    proposal.show()
    assert "unknown" in capsys.readouterr().out and proposal.repeat
    with pytest.raises(ConfigError, match="previous match"):
        proposal.submit()
    with pytest.raises(ConfigError, match="Unknown cost"):
        proposal.submit(acknowledge_previous=True)
    with pytest.raises(ConfigError, match="Unknown cost"):
        proposal.submit(acknowledge_previous=True, accept_unknown_cost=True, max_cost_usd=10)
    assert not cr.jobs()
    j = proposal.submit(acknowledge_previous=True, accept_unknown_cost=True)
    assert site.received.acknowledge_previous
    with pytest.raises(ConfigError, match="confirmation"):
        j.cancel()
    assert j.cancel(confirm=True)["state"] == "cancelled"
    assert site.calls.count("cancel") == 1


def test_pay_only_approved_unchanged_terms(site):
    site.price = 3.25
    p = plan()
    for bad in (-1, True, float("nan"), float("inf")):
        with pytest.raises(ConfigError, match="ceiling"):
            p.submit(max_cost_usd=bad)
    with pytest.raises(ConfigError, match="charge"):
        p.submit(max_cost_usd=3.24)
    site.price = 2
    with pytest.raises(ConfigError, match="changed"):
        p.submit(max_cost_usd=5)
    assert not cr.jobs()
    assert plan().submit(max_cost_usd=2).status()["state"] == "running"


def test_reject_stale_or_misbound_offer_and_bad_inputs(site, tmp_path):
    with pytest.raises(ConfigError, match="distinct"):
        cr.resources.find(provider=["external", "external"])
    with pytest.raises(ConfigError, match="separately"):
        cr.resources.find(provider="external", on="here")
    with pytest.raises(ConfigError, match=r"requirements|count"):
        cr.plan(cr.water_reference(), on=offers()[0], min_cpus=8)
    with pytest.raises(ConfigError, match="override"):
        cr.plan(cr.water_reference(), on=offers()[0], worker_sha256="a" * 64)
    with pytest.raises(ConfigError, match="partition"):
        cr.plan(cr.water_reference(), on=offers()[0], partition="cpu")
    shutil.copytree(cr.water_reference().parent, tmp_path / "batch" / "one")
    with pytest.raises(ConfigError, match="one self-contained"):
        cr.plan(tmp_path / "batch" / "input.yaml", on=offers()[0])
    p = plan()
    with pytest.raises(ConfigError, match="changed"):
        replace(p, id="e" * 20).submit()
    with pytest.raises(ConfigError, match="changed"):
        with (p.source / "step1.xyz").open("a") as handle:
            handle.write("\n")
        p.submit()
    assert not cr.jobs()


def test_stale_provider_or_missing_qualification_rejected(site, monkeypatch):
    with pytest.raises(ConfigError, match="changed"):
        sdk.refresh("external", "different")
    original = site.row
    site.row = site.row.model_copy(update={"observed_at": 1})
    assert not offers()
    site.row = original.model_copy(update={"qualification": None})
    assert not cr.resources.find(provider="external", cpus=9)
    site.quote = Mock(side_effect=ValueError("secret"))
    with pytest.raises(ConfigError, match="could not quote") as e:
        plan()
    assert "secret" not in str(e.value)
    assert not cr.jobs()


def test_identity_drifts_in_quote(site):
    site.changing = True
    with pytest.raises(ConfigError, match=r"identity|changed"):
        plan()
    assert not cr.jobs()


def test_invalid_native_options(site):
    p = plan()
    native = replace(p, provider_review=None)
    with pytest.raises(ConfigError, match="Cost"):
        native.submit(max_cost_usd=0)
    j = cr.portable.Job(
        id="0" * 20,
        profile="here",
        route="run",
        digest="a" * 64,
        payload_sha256="d" * 64,
        created=1,
    )
    with pytest.raises(ConfigError, match="native"):
        j.cancel(confirm=True)


def test_withdrawn_operation_stops_offer_before_quote(site):
    def advertise(*operations):
        cap = sdk.CalculationCapability(engine="pyscf", operations=operations)
        return site.row.model_copy(update={"calculations": (cap,)})

    site.row = advertise("energy", "gradient")
    (offer,) = cr.resources.find(provider="external", engine="pyscf", operation="gradient")
    site.row = advertise("energy")
    assert offer.provider.supports("pyscf", "gradient")
    with pytest.raises(ConfigError, match="changed"):
        offer.recheck()
    assert not site.calls and not cr.jobs()


def test_water_reference_qualifies_only_energy_even_if_derivatives_are_advertised(site):
    capabilities = sdk.CalculationCapability(
        engine="pyscf", operations=("energy", "gradient", "optimize", "frequencies")
    )
    site.row = site.row.model_copy(update={"calculations": (capabilities,)})
    job = plan().submit()
    site.finish()
    assert job.result(timeout=0).agrees
    options = {"provider": "external", "engine": "pyscf", "runs": {"external": job.id}}
    assert cr.resources.find(**options, operation="energy", qualified=True)
    for operation in ("gradient", "optimize", "frequencies"):
        assert cr.resources.find(**options, operation=operation)
        rejected = cr.resources.find(**options, operation=operation, qualified=True)
        assert not rejected
        assert "The reference qualifies only an energy calculation." in rejected.rejected[0].reasons
    assert site.calls.count("submit") == 1


def test_verified_provider_run_is_specific_to_this_adapter_and_environment(site):
    job = plan().submit()
    options = {"provider": "external", "runs": {"external": job.id}, "qualified": True}
    assert not cr.resources.find(**options)
    site.finish()
    assert job.result(timeout=0).converged
    found = cr.resources.find(**options)
    (offer,) = found
    evidence = offer.provider.qualification
    assert evidence.run_id == job.id and evidence.route == "provider"
    assert offer.provider.provider_identity == site.identity
    assert offer.recheck().qualification == evidence
    assert offer.provider.qualification.result_sha256 == job.status()["result_sha256"]
    assert found.plan(cr.water_reference()).id != job.id
    with pytest.raises(ConfigError, match="portable ID"):
        cr.resources.find(provider="external", runs={"elsewhere": job.id})
    with pytest.raises(ValueError, match="registered deployment"):
        sdk.ProviderCapabilities.model_validate_json(
            offer.provider.model_dump_json(exclude={"provider_identity"})
        )
    unqualified = site.row
    site.row = offer.provider
    # Self-reporting an old verified job cannot replace a controller-supplied run ID.
    assert not cr.resources.find(provider="external", qualified=True)
    site.row = unqualified.model_copy(
        update={"observed": unqualified.observed.model_copy(update={"python_version": "3.13.0"})}
    )
    assert not cr.resources.find(**options)
    assert site.calls.count("submit") == 1


def test_sealed_reference_must_not_be_edited_even_without_qualified_flag(site):
    src = cr.water_reference()
    with (src.parent / "step1.xyz").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ConfigError, match="sealed water"):
        offers().plan(src)
    assert site.calls == []


def test_provider_cluster_uses_actual_layout_for_its_quote(site, capsys):
    group = sdk.Partition(
        name="cpu",
        state="up",
        node_state="mix",
        nodes=3,
        cpus_per_node=2,
        memory_mb_per_node=16384,
        max_minutes=60,
    )
    resource = sdk.ComputeResource(name="cluster", kind="cluster", cpus=8, gpus=0)
    obs = site.row.observed.model_copy(
        update={"partitions": (group,), "usable_cpus": None, "memory_mb": None}
    )
    site.row = site.row.model_copy(update={"observed": obs, "resource": resource})
    source = cr.water_reference()
    initial = cr.resources.find(provider="external")
    assert initial
    with pytest.raises(ConfigError, match="effective workflow"):
        initial.plan(source)
    assert not site.calls
    larger = group.model_copy(update={"cpus_per_node": 8})
    site.row = site.row.model_copy(
        update={"observed": obs.model_copy(update={"partitions": (larger,)})}
    )
    live = cr.resources.find(provider="external")
    with pytest.raises(ConfigError, match="partition"):
        live.plan(source, partition="other")
    p = live.plan(source)
    p.show()
    assert "Partition cpu" in capsys.readouterr().out
    assert p.provider_review.request.requirements.cpus == 4
    site.row = site.row.model_copy(update={"observed": obs})
    with pytest.raises(ConfigError, match="effective workflow"):
        p.submit()
    assert not cr.jobs()


@pytest.mark.parametrize("where", ["review", "refresh", "quote"])
def test_rebind_before_contact_or_release_of_bytes(site, monkeypatch, tmp_path, where):
    offer = offers()[0]
    new = FixtureProvider(tmp_path)

    def change():
        sdk.plugins.unregister("external")
        sdk.plugins.register("external", new)

    previous = site.capabilities

    def swap():
        change()
        return previous()

    if where == "review":
        site.capabilities = swap
        with pytest.raises(ConfigError, match="changed"):
            cr.plan(cr.water_reference(), on=offer)
    else:
        p = cr.plan(cr.water_reference(), on=offer)
        if where == "refresh":
            site.capabilities = swap
        else:
            old_quote = site.quote

            def quote(req):
                change()
                return old_quote(req)

            site.quote = quote
        with pytest.raises(ConfigError, match="changed"):
            p.submit()
    assert not cr.jobs() and not new.calls and not site.received


def test_provider_rejects_manifest_changed_in_staging(site, monkeypatch):
    p = plan()
    monkeypatch.setattr(sdk.wire, "pack", lambda *args: "e" * 64)
    with pytest.raises(ConfigError, match="changed"):
        p.submit()
    assert not cr.jobs()


def test_replacement_during_initial_quote_invalidates_the_plan(site, tmp_path):
    original_quote = site.quote
    replacement = FixtureProvider(tmp_path)

    def swap_during_quote(request):
        response = original_quote(request)
        sdk.plugins.unregister("external")
        sdk.plugins.register("external", replacement)
        return response

    site.quote = swap_during_quote
    with pytest.raises(ConfigError, match="changed during quote"):
        plan()
    assert not cr.jobs() and not replacement.calls and site.calls == ["quote"]
