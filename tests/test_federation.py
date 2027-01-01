"""Exercise both ends of institutional sharing without a connection or native launch."""

from __future__ import annotations

import io
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import chemrefine as cr
from chemrefine import cloud_plan, compute, portable, provider_plugins, provider_runs
from chemrefine import federation as fed
from chemrefine import provider_sdk as sdk
from chemrefine import remote_wire as wire
from chemrefine.errors import ConfigError

_MEMBER = "private-member"
_PROFILE = "private-profile"
_ORIGINAL = "a" * 20
_LIMITS = fed.Limits(concurrent=1, total_jobs=2, cpu_minutes=120, submit=True, results=True)


class Link:
    """Serialize application messages between the same endpoints used after a reconnect."""

    def __init__(self, site, member=_MEMBER):
        self.handle = site.session(member)
        self.requests = []
        self.replies = []
        self.drop = False

    def call(self, request):
        self.requests.append(request)
        reply = self.handle(json.loads(json.dumps(request)))
        self.replies.append(reply)
        if self.drop and request["action"] == "submit":
            raise TimeoutError("lost acknowledgement after admission")
        return json.loads(json.dumps(reply))


def _native(source, run_id, profile):
    """Create private synthetic receipts and reports with fields that must stay local."""
    resource = sdk.ComputeResource(name=profile, cpus=4, gpus=0)
    summary = cloud_plan.transport_plan(resource, source.parent)
    root = wire.directory("worker", run_id, create=True)
    work = root / "work"
    work.mkdir(mode=0o700)
    cloud_plan.transport_stage(resource, source.parent, work, summary["digest"])
    job = portable.Job(
        id=run_id,
        profile=profile,
        route="run",
        digest=summary["digest"],
        payload_sha256=wire.pack(work),
        created=1,
    )
    wire.save(wire.directory("portable", job.id, create=True) / "intent.json", job)
    ticket = wire.Ticket(
        run_id=job.id, workflows=1, payload=job.payload_sha256, digest=job.digest, nonce="b" * 64
    )
    wire.save(root / "ticket.json", ticket)
    (root / "active").touch(mode=0o600)
    folder = work / "000000"
    (folder / "success").write_bytes(b"private-member")
    (folder / "status").write_bytes(b"0\n")
    log = folder / "outputs/step1/0/step1_0.runlog"
    log.parent.mkdir(parents=True)
    log.write_bytes(b"host=private-host\nconverged SCF energy = -76.2720009616933\n")
    (folder / "outputs/steps.csv").write_bytes(
        b"Step,Conformer,Energy type,Energy (Hartree)\n"
        b"1,private-label,electronic,-76.27200096169327\n"
    )
    (folder / "private.bin").write_bytes(b"private-operator-output")
    wire.save(
        root / "finished.json",
        wire.Receipt(ticket=ticket, state="complete", checksum=wire.pack(work)),
    )
    return job


@pytest.fixture
def lab(tmp_path, monkeypatch):
    for var in ("HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME"):
        monkeypatch.setenv(var, str(tmp_path / var))
    forbid = Mock(side_effect=AssertionError("unexpected external operation"))
    monkeypatch.setattr(subprocess, "Popen", forbid)
    registry = sdk.ProviderPlugins()
    for module in (sdk, provider_plugins, provider_runs):
        monkeypatch.setattr(module, "plugins", registry)
    compute.add({"name": _PROFILE, "kind": "local", "max_cores": 4, "max_gpus": 0})
    source = cr.water_reference()
    _native(source, _ORIGINAL, _PROFILE)
    publication = fed.Publication.water("water", _ORIGINAL)
    ledger = fed.Ledger(tmp_path / "ledger")
    ledger.initialize()
    site = fed.Institution("lab", ledger, (publication,), allow_submit=True)
    for member in (None, _MEMBER):
        site.grant(member, "water", _LIMITS)
    engines = tuple(
        sdk.Engine(name=n, source="package", package=n, version="2.15.1")
        for n in (publication.engine, "private-engine")
    )
    observed = sdk.Observation(
        system="Linux",
        architecture="x86_64",
        python_version="3.12.3",
        chemrefine_version=cr.__version__,
        engines=engines,
        cpus=32,
        usable_cpus=32,
        memory_mb=64000,
        free_disk_mb=12000,
        hostname_sha256="b" * 64,
    )
    offer = SimpleNamespace(provider=SimpleNamespace(observed=observed))
    find = Mock(return_value=(offer,))
    monkeypatch.setattr(fed, "find", find)
    state = SimpleNamespace(
        site=site,
        study=publication,
        offer=offer,
        find=find,
        repeat=False,
        launches=[],
        plans=[],
        registry=registry,
        cpus=(4,),
        fail=False,
    )
    client_plan = portable.plan

    def review(path, *, on, **options):
        if on is not offer:
            return client_plan(path, on=on, **options)
        service = next(p for p in site.services.values() if p.source == path)
        native_id = f"{len(state.plans) + 1:020x}"
        state.plans.append((native_id, options))

        def dispatch(*, acknowledge_previous):
            state.launches.append((native_id, acknowledge_previous))
            if state.fail:
                raise ConfigError("private operator failure")
            return _native(path, native_id, service.profile)

        return SimpleNamespace(
            id=native_id,
            cpus_per_job=state.cpus,
            payload_sha256=service.payload_sha256,
            repeat=state.repeat,
            submit=dispatch,
        )

    monkeypatch.setattr(portable, "plan", review)
    yield state
    forbid.assert_not_called()


def _connect(lab, service="water"):
    link = Link(lab.site)
    adapter = fed.Partner("lab", link).provider(service)
    cr.providers.register("partner", adapter)
    return link, adapter


def _review(source):
    offers = cr.resources.find(provider="partner", engine="pyscf", cpus=4, memory_gb=8)
    assert len(offers) == 1
    return cr.plan(source, on=offers[0])


def _request(p, run_id="f" * 20):
    return sdk.QuoteRequest(
        run_id=run_id,
        payload_sha256=p.payload_sha256,
        files=("input.yaml",),
        requirements=sdk.ResourceRequirements(engine=p.engine, cpus=4, memory_gb=8),
    )


def test_review_lost_ack_reconnect_and_private_water_release(lab):
    first, adapter = _connect(lab)
    first.drop = True
    reviewed = _review(lab.study.source)
    assert len(lab.plans) == 1 and not lab.launches
    assert lab.find.call_args.kwargs["runs"] == {_PROFILE: _ORIGINAL}
    with pytest.raises(ConfigError, match="Unknown cost"):
        reviewed.submit()
    job = reviewed.submit(accept_unknown_cost=True)
    assert job.status()["state"] == "unknown"
    assert len(lab.launches) == len(lab.plans) == 1
    native_id, _ = lab.launches[0]
    assert job.id != native_id
    lab.registry.unregister("partner")
    second, rebound = _connect(lab)
    assert rebound.identity == adapter.identity
    result = cr.job(job.id).result(timeout=0)
    assert result.converged and result.agrees and result.energy_hartree == -76.27200096169327
    assert job.result() == result
    assert not (result.folder / "private.bin").exists()
    assert b"private" not in sdk.pack_results(result.folder.parent)
    assert [r["action"] for r in second.requests] == ["list", "status", "results"]
    wire_text = json.dumps(first.requests + first.replies + second.requests + second.replies)
    for private in (
        "private",
        str(lab.study.source),
        native_id,
        _ORIGINAL,
        "step1.xyz",
        "input.yaml",
    ):
        assert private not in wire_text
    assert job.status()["provider_job_id"] == job.id
    lab.site.grant("other", "water", _LIMITS)
    other = fed.Partner("lab", Link(lab.site, "other")).provider("water")
    with pytest.raises(ConfigError):
        other.status(job.id)
    with pytest.raises(ConfigError):
        other.results(job.id)
    assert lab.site.usage(_MEMBER, "water") == fed.Usage(concurrent=0, total_jobs=1, cpu_minutes=60)
    assert lab.site.usage(None, "water") == lab.site.usage(_MEMBER, "water")
    with pytest.raises(ConfigError, match="registration changed"):
        reviewed.submit(accept_unknown_cost=True)
    assert len(lab.launches) == 1


def test_review_only_and_unlisted_members(lab, capsys):
    lab.site.allow_submit = False
    stranger = fed.Partner("lab", Link(lab.site, "stranger"))
    assert not stranger.catalog()
    with pytest.raises(ConfigError):
        stranger.provider("water")
    link, adapter = _connect(lab)
    assert not adapter.listing.allow_submit and adapter.listing.allow_results
    plan = _review(lab.study.source)
    assert plan.provider_review.quote.review_only
    plan.show()
    assert "Review only" in capsys.readouterr().out
    with pytest.raises(ValueError, match="Review-only"):
        sdk.Submission(plan.provider_review.request, plan.provider_review.quote, b"")
    with pytest.raises(ConfigError, match="review only"):
        plan.submit(accept_unknown_cost=True)
    with pytest.raises(ConfigError):
        adapter.submit(Mock())
    assert "submit" not in [r["action"] for r in link.requests]
    # A caller skipping all client checks still cannot turn this review into a launch.
    with pytest.raises(ConfigError):
        link.handle(
            {
                "action": "submit",
                "service": "water",
                "binding": adapter.identity,
                "run_id": plan.id,
                "quote_id": plan.provider_review.quote.quote_id,
                "acknowledge_previous": True,
            }
        )
    assert not lab.launches and not lab.site.usage(None, "water").total_jobs


def test_session_scopes_repeated_quotes_and_refuses_replay(lab):
    lab.repeat = True
    link, adapter = _connect(lab)
    request = _request(lab.study)
    quote = adapter.quote(request)
    assert adapter.quote(request) == quote and quote.repeat and len(lab.plans) == 1
    body = {
        "action": "submit",
        "service": "water",
        "binding": adapter.identity,
        "run_id": request.run_id,
        "quote_id": quote.quote_id,
        "acknowledge_previous": True,
    }
    for attempt in (dict(body, acknowledge_previous=False), dict(body, quote_id="changed")):
        with pytest.raises(ConfigError):
            link.call(attempt)
    with pytest.raises(ConfigError):
        Link(lab.site).call(body)
    assert not lab.launches
    assert link.call(body)["state"] == "complete"
    assert lab.launches == [(lab.plans[0][0], True)]
    with pytest.raises(ConfigError):
        link.call(body)
    reconnected = Link(lab.site)
    token = reconnected.call(link.requests[1])["quote_id"]
    with pytest.raises(ConfigError):
        reconnected.call(dict(body, quote_id=token))
    assert len(lab.launches) == 1 and lab.site.usage(None, "water").total_jobs == 1


def test_quota_and_revocation_preserve_a_hold_after_lost_native_reply(lab):
    link, adapter = _connect(lab)
    lab.fail = True
    job = _review(lab.study.source).submit(accept_unknown_cost=True)
    assert job.status()["state"] == "unknown"
    assert lab.site.usage(None, "water") == fed.Usage(concurrent=1, total_jobs=1, cpu_minutes=60)
    with pytest.raises(ConfigError, match="quota"):
        adapter.quote(_request(lab.study))
    lab.site.grant(_MEMBER, "water", None)
    assert not fed.Partner("lab", link).catalog()
    with pytest.raises(ConfigError):
        adapter.status(job.id)
    lab.site.grant(_MEMBER, "water", _LIMITS)
    with pytest.raises(ConfigError):
        adapter.status(job.id)
    assert lab.site.usage(None, "water").concurrent == 1 and len(lab.launches) == 1


def test_raw_authority_upload_and_cross_member_requests_refused(lab):
    link, adapter = _connect(lab)
    msg = {
        "action": "quote",
        "service": "water",
        "binding": adapter.identity,
        "run_id": "f" * 20,
        "payload_sha256": lab.study.payload_sha256,
    }
    for field in ("principal", "identity", "path", "payload", "native_id", "token"):
        with pytest.raises(ValueError):
            link.handle({**msg, field: "private"})
    with pytest.raises(ValueError):
        link.handle({"action": "shell"})
    with pytest.raises(ConfigError):
        link.handle(dict(msg, payload_sha256="e" * 64))
    lab.site.grant("other", "water", _LIMITS)
    other = fed.Partner("lab", Link(lab.site, "other")).provider("water")
    assert other.identity != adapter.identity
    with pytest.raises(ConfigError):
        other.connection.call(msg)
    assert not lab.plans


def test_member_resource_and_workflow_mismatch_stay_local(lab):
    link, adapter = _connect(lab)
    request = _request(lab.study)
    with pytest.raises(ConfigError):
        adapter.quote(request.model_copy(update={"payload_sha256": "1" * 64}))
    for changes in (
        {"cpus": 5},
        {"memory_gb": 9},
        {"engine": "other"},
        {"partition": "cpu"},
        {"gpus": 1},
        {"walltime_minutes": 10},
    ):
        with pytest.raises(ConfigError):
            adapter.quote(
                request.model_copy(
                    update={"requirements": request.requirements.model_copy(update=changes)}
                )
            )
    assert link.requests == [{"action": "list"}]
    assert not lab.plans


def test_changed_catalog_permissions_and_replies_are_rejected(lab):
    link, adapter = _connect(lab)
    entry = adapter.listing.model_dump()
    for data in (
        {"institution": "other", "services": []},
        {"institution": "lab", "services": [entry, entry]},
        {"institution": "lab", "services": [dict(entry, institution="other")]},
    ):
        with pytest.raises(ConfigError):
            fed.Partner("lab", Mock(call=Mock(return_value=data))).catalog()
    stale = fed.FederatedProvider(link, adapter.listing.model_copy(update={"expires_at": 1}))
    with pytest.raises(ConfigError, match="expired"):
        stale.capabilities()
    row = adapter.capabilities().model_dump(mode="json")
    row["resource"]["cpus"] = 3
    bogus = fed.FederatedProvider(Mock(call=Mock(return_value=row)), adapter.listing)
    with pytest.raises(ConfigError):
        bogus.capabilities()
    request = _request(lab.study)
    terms = adapter.quote(request).model_dump()
    terms["cost_usd"] = 1.0
    bogus = fed.FederatedProvider(Mock(call=Mock(return_value=terms)), adapter.listing)
    with pytest.raises(ConfigError):
        bogus.quote(request)
    lab.site.grant(_MEMBER, "water", _LIMITS.model_copy(update={"results": False}))
    restricted = fed.Partner("lab", link).provider("water")
    with pytest.raises(ConfigError):
        restricted.results(request.run_id)


def test_published_reference_scope_and_eligibility(lab, monkeypatch):
    values = lab.study.model_dump()
    for changes in (
        {"source": Path("input.yaml")},
        {"reference_run": None},
        {"cpus": 1},
        {"payload_sha256": "b" * 64},
    ):
        with pytest.raises(ValueError):
            fed.Publication.model_validate({**values, **changes})
    with pytest.raises(ConfigError):
        fed.Institution("lab", lab.site.ledger, (lab.study, lab.study))
    monkeypatch.setattr(
        portable,
        "job",
        Mock(
            return_value=SimpleNamespace(
                status=lambda: {"state": "failed"}, water=True, route="run"
            )
        ),
    )
    with pytest.raises(ConfigError):
        fed.Publication.water("water", _ORIGINAL)
    lab.find.return_value = ()
    with pytest.raises(ConfigError):
        fed._offer(lab.study)
    lab.find.return_value = (lab.offer,)
    lab.offer.provider.observed = None
    with pytest.raises(ConfigError):
        fed._advertise(lab.study)
    lab.cpus = (2,)
    with pytest.raises(ConfigError):
        fed._plan(lab.study)
    lab.site.services["water"] = lab.study.model_copy(update={"partition": "cpu"})
    with pytest.raises(ConfigError):
        lab.site.key("water")


def test_custom_single_point_table_and_cluster_allocation(lab, tmp_path):
    source = shutil.copytree(lab.study.source.parent, tmp_path / "custom")
    seed = source / "step1.xyz"
    seed.write_bytes(seed.read_bytes().replace(b"0.1173", b"0.1174"))
    sample = _native(source / "input.yaml", "c" * 20, _PROFILE)
    assert not sample.water
    custom = fed.Publication(
        name="custom",
        profile=_PROFILE,
        source=source / "input.yaml",
        payload_sha256=sample.payload_sha256,
        engine=lab.study.engine,
        cpus=4,
        memory_gb=8,
        minutes=15,
    )
    lab.site.services["custom"] = custom
    for member in (None, _MEMBER):
        lab.site.grant(member, "custom", _LIMITS)
    _connect(lab, "custom")
    result = _review(custom.source).submit(accept_unknown_cost=True).result(timeout=0)
    assert result.energy_hartree == -76.27200096169327 and result.agrees is None
    assert not (result.folder / "outputs/step1/0/step1_0.runlog").exists()
    compute.add({"name": "school", "kind": "cluster", "host": "private-host", "max_cores": 4})
    fed._plan(custom.model_copy(update={"partition": "cpu", "profile": "school"}))
    allocation = lab.plans[-1][1]["allocation"]
    assert allocation.cpus == 4 and allocation.partition == "cpu" and allocation.name == "school"


def test_bound_session_validates_service_scope_and_review_limit(lab):
    other = lab.study.model_copy(update={"name": "other"})
    lab.site.services[other.name] = other
    for principal in (None, _MEMBER):
        lab.site.grant(principal, other.name, _LIMITS)
    link, adapter = _connect(lab)
    for index in range(32):
        adapter.quote(_request(lab.study, f"{index:020x}"))
    with pytest.raises(ConfigError, match="outstanding"):
        adapter.quote(_request(lab.study))
    other_adapter = fed.Partner("lab", link).provider(other.name)
    with pytest.raises(ConfigError, match="changed"):
        other_adapter.quote(_request(other, "0" * 20))
    with pytest.raises(ConfigError, match="Unknown"):
        link.handle({"action": "inspect", "service": "missing", "binding": adapter.identity})
    assert len(lab.plans) == 32 and not lab.launches


def test_revocation_during_inspection_suppresses_the_reply(lab):
    _, adapter = _connect(lab)

    def change(*args, **kwargs):
        lab.site.grant(_MEMBER, "water", _LIMITS.model_copy(update={"submit": False}))
        return (lab.offer,)

    lab.find.side_effect = change
    with pytest.raises(ConfigError, match="Grant changed"):
        adapter.capabilities()
    assert not lab.plans


def test_only_verified_native_terminal_state_releases_a_hold(lab, monkeypatch):
    _, adapter = _connect(lab)
    key = lab.site.key("water")
    permit = lab.site.ledger.access(_MEMBER, key)
    run_id = "d" * 20
    lab.site.ledger.admit(_MEMBER, key, permit, run_id, "e" * 20, lab.study.payload_sha256)
    native = Mock(profile="other", route="run", payload_sha256=lab.study.payload_sha256)
    native.status.return_value = {"state": "pending"}
    native.recover.side_effect = [
        {"state": state} for state in ("queued", "transfer_failed", "running", "failed")
    ]
    monkeypatch.setattr(portable, "job", Mock(return_value=native))
    with pytest.raises(ConfigError, match="identity"):
        adapter.status(run_id)
    native.recover.assert_not_called()
    native.profile = _PROFILE
    assert adapter.status(run_id).state == "queued"
    assert adapter.status(run_id).state == "unknown"
    with pytest.raises(ConfigError, match="unavailable"):
        adapter.results(run_id)
    assert lab.site.usage(_MEMBER, "water").concurrent == 1
    assert adapter.status(run_id).state == "failed"
    assert lab.site.usage(_MEMBER, "water").concurrent == 0


def test_serve_uses_operator_identity_and_sanitizes_errors(lab, monkeypatch):
    def frame(index, request):
        return (
            json.dumps(
                {"protocol": "chemrefine.federation/1", "id": f"{index:032x}", "request": request}
            ).encode()
            + b"\n"
        )

    incoming = io.BytesIO(
        frame(1, {"action": "list"})
        + frame(2, {"action": "list", "principal": "other"})
        + frame(3, {"action": "unknown", "details": "private"})
    )
    outgoing = io.BytesIO()
    monkeypatch.setattr(
        fed,
        "sys",
        SimpleNamespace(
            stdin=SimpleNamespace(buffer=incoming), stdout=SimpleNamespace(buffer=outgoing)
        ),
    )
    lab.site.serve(_MEMBER)
    catalog, denied, invalid = [
        json.loads(raw)["response"] for raw in outgoing.getvalue().splitlines()
    ]
    assert [item["service"] for item in catalog["services"]] == ["water"]
    assert denied is invalid is None
    assert b"private" not in outgoing.getvalue()


def test_catalog_rejects_other_shapes_before_native_review(lab, monkeypatch, tmp_path):
    """Never charge an allocation for an incompatible result contract."""
    study = shutil.copytree(lab.study.source.parent, tmp_path / "single")
    seed = study / "step1.xyz"
    seed.write_bytes(seed.read_bytes() * 2)
    two = _native(study / "input.yaml", "7" * 20, _PROFILE)
    entry = lab.study.model_copy(
        update={
            "source": study / "input.yaml",
            "reference_run": None,
            "payload_sha256": two.payload_sha256,
        }
    )
    with pytest.raises(ConfigError, match="one geometry"):
        fed._plan(entry)
    with pytest.raises(ConfigError, match="inputs changed"):
        fed._plan(entry.model_copy(update={"payload_sha256": "0" * 64}))
    batch = tmp_path / "batch"
    shutil.copytree(study, batch / "one")
    with pytest.raises(ConfigError, match="one CPU workflow"):
        fed._plan(entry.model_copy(update={"source": batch / "input.yaml"}))
    lab.find.assert_not_called()
    assert not lab.launches


def test_expiry_inside_admission_and_missing_native_record(lab):
    _, adapter = _connect(lab)
    key = lab.site.key("water")
    ledger = lab.site.ledger
    request = _request(lab.study)
    args = (
        _MEMBER,
        key,
        ledger.access(_MEMBER, key),
        request.run_id,
        "b" * 20,
        lab.study.payload_sha256,
    )
    with pytest.raises(ConfigError, match="expired"):
        ledger.admit(*args, quote_expires_at=1)
    assert not ledger.usage(_MEMBER, key).total_jobs
    ledger.admit(*args)
    assert adapter.status(request.run_id).state == "unknown"
    with pytest.raises(ConfigError, match="unavailable"):
        adapter.results(request.run_id)
    assert ledger.usage(None, key).concurrent == 1 and not lab.launches


def test_grant_revoked_while_reading_status(lab, monkeypatch):
    _, adapter = _connect(lab)
    key = lab.site.key("water")
    ledger = lab.site.ledger
    rid = "d" * 20
    ledger.admit(_MEMBER, key, ledger.access(_MEMBER, key), rid, "b" * 20, lab.study.payload_sha256)
    native = Mock(profile=_PROFILE, route="run", payload_sha256=lab.study.payload_sha256)
    native.status.return_value = {"state": "running"}

    def lost_grant():
        lab.site.grant(_MEMBER, "water", None)
        return {"state": "running"}

    native.recover.side_effect = lost_grant
    monkeypatch.setattr(portable, "job", lambda _: native)
    with pytest.raises(ConfigError):
        adapter.status(rid)
    assert ledger.usage(None, key).concurrent == 1 and not lab.launches


def test_energy_convenience_requires_consent_for_the_exact_published_geometry(lab, tmp_path):
    """An energy request can share one published result only after explicit quote review."""
    link = Link(lab.site)
    cr.providers.register("approved-labs", fed.Partner("lab", link).provider("water"))
    seed = cr.water_reference().with_name("step1.xyz")
    spec = {
        "engine": "pyscf",
        "method": "PBE",
        "basis": "def2-SVP",
        "charge": 0,
        "multiplicity": 1,
        "provider": "approved-labs",
    }

    changed = tmp_path / "changed.xyz"
    changed.write_bytes(seed.read_bytes().replace(b"0.1173", b"0.1174"))
    with pytest.raises(ConfigError, match="quote"):
        cr.plan_energy(molecule=changed, **spec)
    assert not lab.plans and all(msg["action"] != "quote" for msg in link.requests)

    with pytest.raises(ConfigError, match="Unknown cost"):
        cr.energy(molecule=seed, **spec)
    assert not lab.launches and lab.site.usage(_MEMBER, "water").total_jobs == 0

    plan = cr.plan_energy(molecule=seed, **spec)
    assert plan.route == "provider" and plan.profile == "approved-labs"
    assert plan.payload_sha256 == lab.study.payload_sha256 and plan.cpus_per_job == (4,)
    assert plan.provider_review is not None and plan.provider_review.quote.cost_usd is None
    assert not lab.launches
    job = plan.submit(accept_unknown_cost=True)
    result = cr.job(job.id).result(timeout=0)
    assert job.water and result.converged and result.agrees
    assert result.energy_hartree == -76.27200096169327
    assert len(lab.launches) == 1
    assert [msg["run_id"] for msg in link.requests if msg["action"] == "submit"] == [plan.id]
    assert lab.site.usage(_MEMBER, "water") == fed.Usage(concurrent=0, total_jobs=1, cpu_minutes=60)


@pytest.mark.parametrize("scope", [None, _MEMBER])
def test_revoking_either_grant_hides_service_until_regranted(lab, scope):
    link = Link(lab.site)
    partner = fed.Partner("lab", link)
    assert len(partner.catalog()) == 1
    lab.site.grant(scope, "water", None)
    assert not partner.catalog()
    lab.site.grant(scope, "water", _LIMITS)
    assert len(partner.catalog()) == 1
    assert not lab.launches
