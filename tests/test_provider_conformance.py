"""Read-only conformance with synthetic provider replies and real broker selection."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import chemrefine as cr
from chemrefine import provider_conformance as checks
from chemrefine import workflows
from chemrefine.broker import ResourceRequirements
from chemrefine.errors import ConfigError
from chemrefine.provider_evidence import Qualification
from chemrefine.provider_plugins import API_VERSION, Quote, QuoteRequest, Receipt
from chemrefine.provider_probe import Engine, Observation, Partition
from chemrefine.providers import ProviderCapabilities, QualificationSuite
from chemrefine.resources import ComputeResource

_NOW = 2_000_000_000
_RUN = "a" * 20
_DIGEST = "b" * 64
_HIDDEN = "c" * 64


def _request(partition=None, **requirements):
    return QuoteRequest(
        run_id=_RUN,
        payload_sha256=_DIGEST,
        requirements=ResourceRequirements(**requirements),
        files=("input.yaml", "private-structure.xyz"),
        partition=partition,
    )


def _capabilities(*, cluster=False):
    resource = ComputeResource(
        name="lab", kind="cluster" if cluster else "ssh", host="private-host", cpus=8
    )
    observed = Observation(
        system="Linux",
        architecture="x86_64",
        python_version="3.12.0",
        chemrefine_version=cr.__version__,
        hostname_sha256=_HIDDEN,
        engines=(Engine(name="pyscf", package="pyscf", source="package", version="2.15.1"),),
        usable_cpus=None if cluster else 8,
        memory_mb=None if cluster else 64000,
        partitions=(
            Partition(name="cpu", state="up", node_state="mix", nodes=2, cpus_per_node=16),
            Partition(name="small", state="up", node_state="idle", nodes=1, cpus_per_node=2),
        )
        if cluster
        else (),
    )
    return ProviderCapabilities(
        resource=resource, observed=observed, observed_at=_NOW, status="observed"
    )


@pytest.fixture
def provider(monkeypatch):
    """Forbid every operational method, including optional cancellation."""
    monkeypatch.setattr(checks, "time", SimpleNamespace(time=lambda: float(_NOW)))
    forbidden = Mock(side_effect=AssertionError("unexpected job operation"))
    quote = Quote(
        run_id=_RUN, payload_sha256=_DIGEST, quote_id="q-1", cost_usd=0.75, expires_at=_NOW + 60
    )
    adapter = SimpleNamespace(
        api_version=API_VERSION,
        identity="vendor-1",
        capabilities=Mock(return_value=_capabilities()),
        quote=Mock(return_value=quote),
        submit=forbidden,
        status=forbidden,
        results=forbidden,
        cancel=forbidden,
    )
    yield adapter
    forbidden.assert_not_called()


@pytest.mark.parametrize("price", [0.75, 0.0, None])
def test_one_quote_without_private_data_or_execution(provider, price):
    request = _request(cpus=8, engine="pyscf")
    provider.quote.return_value = provider.quote.return_value.model_copy(update={"cost_usd": price})
    report = checks.check_provider(provider, request)
    provider.capabilities.assert_called_once_with()
    provider.quote.assert_called_once_with(request)
    assert report.api_version == API_VERSION and report.identity == "vendor-1"
    assert report.provider_name == "lab" and report.capabilities_status == "observed"
    assert report.quote_id == "q-1" and report.expires_at == _NOW + 60 and report.cost_usd == price
    assert report.partitions == () and report.currency == "USD"
    assert not any(s in report.model_dump_json() for s in ("private", _HIDDEN, _DIGEST, _RUN))


def test_scheduler_requires_one_matching_partition_before_a_quote(provider):
    provider.capabilities.return_value = _capabilities(cluster=True)
    for partition in (None, "small", "absent"):
        with pytest.raises(ConfigError, match="partition"):
            checks.check_provider(provider, _request(partition, cpus=4))
    provider.quote.assert_not_called()
    request = _request("cpu", cpus=4)
    assert checks.check_provider(provider, request).partitions == ("cpu",)
    provider.quote.assert_called_once_with(request)


def test_broker_rejections_do_not_get_quotes(provider):
    for request in (
        _request(cpus=9),
        _request(engine="missing"),
        _request(qualified=True),
        _request("cpu"),
    ):
        with pytest.raises(ConfigError):
            checks.check_provider(provider, request)
    provider.quote.assert_not_called()


def _qualified(row):
    ref = workflows.slurm_reference()
    evidence = Qualification(
        scope=ref["id"],
        workflow_version=ref["version"],
        engine=ref["extra"],
        engine_version="2.15.1",
        method="PBE/def2-SVP",
        run_id="d" * 20,
        created_ns=42,
        route=row.resource.route,
        payload_sha256=ref["payload"],
        result_sha256="e" * 64,
        worker_sha256=None,
        scheduler_job_id=None,
        environment_at_run="unrecorded",
        environment_sha256=QualificationSuite.water().fingerprint(row.resource, row.observed),
        energy_hartree=ref["energy_hartree"],
        reference_hartree=ref["energy_hartree"],
        tolerance_hartree=ref["tolerance_hartree"],
        absolute_difference_hartree=0.0,
    )
    return row.model_copy(update={"qualification": evidence})


def test_qualified_offer_must_match_the_exact_reviewed_payload(provider):
    provider.capabilities.return_value = _qualified(provider.capabilities.return_value)
    with pytest.raises(ConfigError, match="payload"):
        checks.check_provider(provider, _request(qualified=True))
    provider.quote.assert_not_called()


@pytest.mark.parametrize("field", ["identity", "api_version"])
def test_registry_identity_checks_apply_before_discovery(provider, field):
    setattr(provider, field, "/private/token")
    with pytest.raises(ConfigError) as exc:
        checks.check_provider(provider, _request())
    assert "private" not in str(exc.value)
    provider.capabilities.assert_not_called()
    provider.quote.assert_not_called()


@pytest.mark.parametrize("stage", ["capabilities", "quote"])
def test_provider_failures_are_sanitized_and_identity_is_stable(provider, stage):
    method = getattr(provider, stage)
    method.side_effect = RuntimeError("private-token")
    with pytest.raises(ConfigError) as exc:
        checks.check_provider(provider, _request())
    assert "private" not in str(exc.value)

    def changed(*args):
        provider.identity = "new-site"
        return method.return_value

    method.side_effect = changed
    with pytest.raises(ConfigError, match=r"deployment|identity"):
        checks.check_provider(provider, _request())


def test_revalidates_nested_hidden_data_and_unchecked_model_copies(provider):
    row = provider.capabilities.return_value
    clean = checks.validate_capabilities(provider)
    assert clean is not row and clean.resource.host == "private-host"
    assert clean.observed.hostname_sha256 == _HIDDEN
    for update in (
        {"resource": row.resource.model_copy(update={"host": "/private/token"})},
        {"observed": row.observed.model_copy(update={"hostname_sha256": "private-token"})},
        {"observed": row.observed.model_copy(update={"usable_cpus": True})},
        {"controller": "remote"},
        {"credential": "private-token"},
    ):
        provider.capabilities.return_value = row.model_copy(update=update)
        with pytest.raises(ConfigError) as exc:
            checks.check_provider(provider, _request())
        assert "private" not in str(exc.value)
    provider.quote.assert_not_called()


@pytest.mark.parametrize(
    "update",
    [
        {"run_id": "e" * 20},
        {"payload_sha256": "d" * 64},
        {"quote_id": "bad/name"},
        {"expires_at": _NOW},
        {"expires_at": _NOW - 1},
        {"expires_at": str(_NOW + 1)},
        {"currency": "EUR"},
        {"cost_usd": float("nan")},
        {"cost_usd": float("inf")},
        {"cost_usd": -0.01},
        {"cost_usd": True},
        {"cost_usd": 1},
        {"repeat": "yes"},
    ],
)
def test_invalid_quote_is_never_accepted(provider, update):
    provider.quote.return_value = provider.quote.return_value.model_copy(update=update)
    with pytest.raises(ConfigError):
        checks.check_provider(provider, _request())


def test_invalid_request_does_not_reach_provider(provider):
    bad = _request().model_copy(update={"files": ("../secret",)})
    with pytest.raises(ConfigError, match="QuoteRequest"):
        checks.check_provider(provider, bad)
    provider.capabilities.assert_not_called()
    provider.quote.assert_not_called()


def test_receipt_binds_the_run_input_and_provider_attempt():
    request = _request()
    receipt = Receipt(run_id=_RUN, payload_sha256=_DIGEST, provider_job_id="job-2", state="queued")
    assert checks.validate_receipt(request, receipt) == receipt
    done = receipt.model_copy(update={"state": "complete", "result_sha256": "e" * 64})
    assert checks.validate_receipt(request, done, provider_job_id="job-2") == done
    for invalid in (
        receipt.model_dump(),
        receipt.model_copy(update={"provider_job_id": "other"}),
        receipt.model_copy(update={"run_id": "d" * 20}),
        receipt.model_copy(update={"payload_sha256": "e" * 64}),
        receipt.model_copy(update={"state": "complete"}),
        receipt.model_copy(update={"state": "unknown", "result_sha256": "a" * 64}),
    ):
        with pytest.raises(ConfigError):
            checks.validate_receipt(request, invalid, provider_job_id="job-2")


@pytest.mark.parametrize("observed_at", [_NOW - 900, _NOW + 1, 10**400])
def test_conformance_refuses_stale_or_future_capabilities_before_quote(provider, observed_at):
    row = provider.capabilities.return_value
    provider.capabilities.return_value = row.model_copy(update={"observed_at": observed_at})
    with pytest.raises(ConfigError, match="current observation"):
        checks.check_provider(provider, _request())
    provider.quote.assert_not_called()


def test_live_capabilities_accept_recent_observations(provider):
    row = provider.capabilities.return_value
    provider.capabilities.return_value = row.model_copy(update={"observed_at": _NOW - 899})
    assert checks.check_provider(provider, _request()).provider_name == "lab"


def test_qualification_cannot_name_another_deployment(provider):
    row = _qualified(provider.capabilities.return_value)
    evidence = row.qualification.model_copy(update={"route": "provider"})
    provider.capabilities.return_value = row.model_copy(
        update={"qualification": evidence, "provider_identity": "other-deployment"}
    )
    request = _request(qualified=True).model_copy(
        update={"payload_sha256": evidence.payload_sha256}
    )
    provider.quote.return_value = provider.quote.return_value.model_copy(
        update={"payload_sha256": request.payload_sha256}
    )
    with pytest.raises(ConfigError, match="deployment"):
        checks.check_provider(provider, request)
    provider.quote.assert_not_called()
