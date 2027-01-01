"""Offline instance pinning, plan selection and allowance checks for IBM Runtime."""

from __future__ import annotations

import json
import traceback
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from chemrefine import compute, compute_ibm
from chemrefine.engines.qiskit import access
from chemrefine.errors import ConfigError

_OPEN = "crn:v1:bluemix:public:quantum-computing:us-east:a/test-account:aaaa::"
_PAID = "crn:v1:bluemix:public:quantum-computing:eu-de:a/test-account:bbbb::"
_FREE_ROW = {"crn": _OPEN, "name": "lab", "plan": "open"}
_PAID_ROW = {"crn": _PAID, "name": "other", "plan": "pay-as-you-go"}
_CREDIT = {"usage_limit_ru": 10, "usage_consumed_ru": 6.14783, "usage_limit_reached": False}


def _service(*rows, active=_OPEN):
    """Expose discovery and billing data only, without submission APIs."""
    service = Mock(spec_set=["instances", "active_instance", "usage", "backends", "_account"])
    service.instances.return_value = list(rows)
    service._account = SimpleNamespace(
        instance=active, list_instances=Mock(return_value=list(rows))
    )
    service.active_instance.return_value = active
    service.usage.return_value = _CREDIT.copy()
    service.backends.return_value = []
    return service


@pytest.mark.parametrize("name", [None, "", "  ", "REPLACE_WITH_SAVED_ACCOUNT"])
def test_binding_refuses_ambient_profiles(name):
    factory = Mock()
    with pytest.raises(ConfigError, match="account"):
        access.bind_instance(factory, name, _OPEN)
    factory.assert_not_called()


@pytest.mark.parametrize("selector", ["auto", "", "   ", "crn:not-an-instance"])
def test_reject_invalid_instance_before_constructing_a_client(selector):
    factory = Mock()
    with pytest.raises(ConfigError):
        access.bind_instance(factory, "saved", selector)
    factory.assert_not_called()


@pytest.mark.parametrize(
    ("rows", "selector"),
    [
        ([], None),
        ([_FREE_ROW, _PAID_ROW], None),
        ([_FREE_ROW, {**_PAID_ROW, "name": "lab"}], "lab"),
        ([_FREE_ROW, _FREE_ROW], _OPEN),
        ([_FREE_ROW], "unknown-name"),
        ([{**_PAID_ROW, "name": _OPEN}], _OPEN),
        ([{**_FREE_ROW, "crn": "invalid"}], "lab"),
    ],
)
def test_no_guess_on_unavailable_or_ambiguous_instance(rows, selector):
    service = _service(*rows)
    with pytest.raises(ConfigError, match="instance"):
        access.bind_instance(Mock(return_value=service), "saved", selector)
    service.backends.assert_not_called()
    service.usage.assert_not_called()


def test_explicit_crn_is_not_a_display_name():
    """A name collision cannot redirect a request for an exact CRN."""
    service = _service({**_PAID_ROW, "name": _OPEN}, _FREE_ROW)
    factory = Mock(return_value=service)
    owner = access.bind_instance(factory, "saved", _OPEN)
    factory.assert_called_once_with(name="saved", instance=_OPEN)
    assert owner.crn == _OPEN and owner.service is service and owner.plan == "open"
    assert _OPEN not in repr(owner)
    assert owner.usage()["remaining_ru"] == 3.85217


@pytest.mark.parametrize("selector", [None, "lab"])
def test_unique_choice_rebuilds_service_using_exact_crn(selector):
    # The first service is never used for billing or backend selection, even if
    # its current active instance appears correct.
    rows = [_FREE_ROW] if selector is None else [_PAID_ROW, _FREE_ROW]
    resolver = _service(*rows, active=_PAID)
    pinned = _service(*rows)
    backend = SimpleNamespace(name="ibm_demo", service=pinned, _instance=_OPEN)
    pinned.backends.return_value = [backend]
    factory = Mock(side_effect=[resolver, pinned])
    owner = access.bind_instance(factory, "saved", selector)
    assert factory.call_args_list == [
        call(name="saved", instance=selector),
        call(name="saved", instance=_OPEN),
    ]
    assert owner.service is pinned and owner.crn == _OPEN
    assert owner.targets("ibm_demo") == [backend]
    pinned.backends.assert_called_once_with(name="ibm_demo", instance=_OPEN, simulator=False)
    assert owner.usage()["plan"] == "open"
    resolver.backends.assert_not_called()
    resolver.usage.assert_not_called()


def test_resolved_plan_changes_before_rebind():
    factory = Mock(side_effect=[_service(_FREE_ROW), _service({**_FREE_ROW, "plan": "paid"})])
    with pytest.raises(ConfigError, match="plan"):
        access.bind_instance(factory, "saved", "lab")


def test_managed_profile_binds_vault_crn_even_when_other_instances_are_accessible(monkeypatch):
    """Never consult the real keyring. A managed name already has a verified CRN."""
    for key in ("IAM_URL", "QISKIT_FUNCTIONS_EXPERIMENTAL", "SSLKEYLOGFILE"):
        monkeypatch.delenv(key, raising=False)
    selector = "desktop-ibm-" + "a" * 32
    item = SimpleNamespace(account=selector, instance=_OPEN)
    monkeypatch.setattr(compute, "get_service", Mock(return_value=item))
    monkeypatch.setattr(
        compute_ibm,
        "import_module",
        lambda name: SimpleNamespace(read_external_sources=lambda _: {}),
    )
    read = Mock(return_value="private-placeholder")
    monkeypatch.setattr(compute_ibm, "desktop_key", read)
    service = _service(_PAID_ROW, _FREE_ROW)
    factory = Mock(return_value=service)
    owner = access.bind_instance(factory, "chemrefine:lab", None)
    read.assert_called_once_with(selector)
    factory.assert_called_once_with(
        channel="ibm_quantum_platform", token="private-placeholder", instance=_OPEN
    )
    assert owner.crn == _OPEN and owner.plan == "open"
    with pytest.raises(ConfigError, match="exact instance"):
        access.bind_instance(factory, "chemrefine:lab", _PAID)
    assert factory.call_count == 1


def test_reject_wrong_active_instance_before_usage_or_backend_calls():
    service = _service(_FREE_ROW, _PAID_ROW, active=_PAID)
    with pytest.raises(ConfigError, match="active instance"):
        access.bind_instance(Mock(return_value=service), "saved", _OPEN)
    service.usage.assert_not_called()
    service.backends.assert_not_called()


@pytest.mark.parametrize("operation", ["targets", "usage"])
def test_instance_switch_during_discovery_invalidates_result(operation):
    service = _service(_FREE_ROW, _PAID_ROW)
    owner = access.BoundInstance(service, _OPEN, "open")
    service.active_instance.side_effect = [_OPEN, _PAID]
    with pytest.raises(ConfigError, match="active instance"):
        getattr(owner, operation)()


@pytest.mark.parametrize("mismatch", ["foreign service", "foreign instance", "missing instance"])
def test_backend_or_mode_binding_must_match_service_and_crn(mismatch):
    service = _service(_FREE_ROW)
    target = SimpleNamespace(service=service, _instance=_OPEN)
    if mismatch == "foreign service":
        target.service = _service(_FREE_ROW)
    elif mismatch == "foreign instance":
        target._instance = _PAID
    else:
        del target._instance
    service.backends.return_value = [target]
    with pytest.raises(ConfigError, match="verified instance"):
        access.BoundInstance(service, _OPEN, "open").targets()


@pytest.mark.parametrize("mode", ["job", "batch"])
def test_open_checks_current_limit_again_before_each_operation(mode):
    service = _service(_FREE_ROW)
    owner = access.bind_instance(Mock(return_value=service), "saved", _OPEN)
    owner.authorize(free_only=True, mode=mode)
    service.usage.return_value["usage_consumed_ru"] = 10
    with pytest.raises(ConfigError, match="resource units"):
        owner.authorize(free_only=True, mode=mode)
    assert service.usage.call_count == 2


@pytest.mark.parametrize("free_only", [False, True])
def test_open_sessions_refused_even_without_free_only(free_only):
    service = _service(_FREE_ROW)
    owner = access.BoundInstance(service, _OPEN, "open")
    with pytest.raises(ConfigError, match="session"):
        owner.authorize(free_only=free_only, mode="session")


@pytest.mark.parametrize("plan", ["pay-as-you-go", "trial", "Open", "non-open"])
def test_free_only_rejects_non_open_plans_even_with_positive_balance(plan):
    service = _service({**_PAID_ROW, "plan": plan}, active=_PAID)
    owner = access.bind_instance(Mock(return_value=service), "saved", _PAID)
    assert owner.usage()["plan"] == "non-open"
    with pytest.raises(ConfigError, match="Open Plan"):
        owner.authorize(free_only=True, mode="job")


@pytest.mark.parametrize("plan", [None, False, "  ", " Unknown "])
def test_unknown_plan_never_authorizes_chargeable_work(plan):
    service = _service({**_FREE_ROW, "plan": plan})
    owner = access.bind_instance(Mock(return_value=service), "saved", _OPEN)
    assert owner.usage()["plan"] == "unknown"
    for free_only in [True, False]:
        with pytest.raises(ConfigError, match="Open Plan"):
            owner.authorize(free_only=free_only, mode="job")


@pytest.mark.parametrize("instance", [None, "other"])
def test_non_open_requires_an_explicit_crn_even_after_opt_out(instance):
    service = _service(_PAID_ROW, active=_PAID)
    owner = access.bind_instance(Mock(return_value=service), "saved", _PAID)
    with pytest.raises(ConfigError, match="CRN"):
        owner.authorize(free_only=False, mode="job", instance=instance)


def test_explicit_paid_crn_must_equal_the_verified_crn():
    service = _service(_PAID_ROW, active=_PAID)
    owner = access.bind_instance(Mock(return_value=service), "saved", _PAID)
    with pytest.raises(ConfigError, match="CRN"):
        owner.authorize(free_only=False, mode="job", instance=_OPEN)
    service.usage.assert_not_called()


def test_opted_in_non_open_still_honors_provider_limit():
    service = _service(_PAID_ROW, active=_PAID)
    owner = access.bind_instance(Mock(return_value=service), "saved", _PAID)
    owner.authorize(free_only=False, mode="session", instance=_PAID)
    service.usage.return_value["usage_limit_reached"] = True
    with pytest.raises(ConfigError, match="limit"):
        owner.authorize(free_only=False, mode="session", instance=_PAID)


def test_new_plan_at_same_crn_never_inherits_authorization():
    service = _service(_FREE_ROW)
    owner = access.bind_instance(Mock(return_value=service), "saved", _OPEN)
    service._account.list_instances.return_value = [{**_FREE_ROW, "plan": "paid"}]
    with pytest.raises(ConfigError, match="plan changed"):
        owner.authorize(free_only=False, mode="job")
    service.usage.assert_not_called()


def test_usage_unavailable_cannot_authorize_free_submission():
    service = _service(_FREE_ROW)
    service.usage.side_effect = RuntimeError("private diagnostic")
    owner = access.BoundInstance(service, _OPEN, "open")
    assert "private" not in json.dumps(owner.usage())
    with pytest.raises(ConfigError, match="resource units") as err:
        owner.authorize(free_only=True, mode="batch")
    assert "private" not in "".join(traceback.format_exception(err.value))


def test_vendor_diagnostics_and_instance_identifiers_are_redacted():
    service = _service(_FREE_ROW)
    private_name = "private profile"
    service.instances.side_effect = PermissionError(f"{private_name} {_OPEN}")
    with pytest.raises(ConfigError, match="saved account") as err:
        access.bind_instance(Mock(return_value=service), private_name, _OPEN)
    rendered = "".join(traceback.format_exception(err.value))
    assert _OPEN not in rendered and private_name not in rendered


def test_free_only_rejects_unpinned_client_with_apparently_correct_active_instance():
    service = _service(_FREE_ROW)
    bound = access.BoundInstance(service, _OPEN, "open")
    service._account.instance = None
    with pytest.raises(ConfigError, match="pinned"):
        bound.authorize(free_only=True, mode="job")
    service.usage.assert_not_called()


def test_conflicting_pricing_does_not_authorize_open_work():
    service = _service({**_FREE_ROW, "pricing_type": "paid"})
    bound = access.bind_instance(Mock(return_value=service), "saved", _OPEN)
    with pytest.raises(ConfigError, match="Open Plan"):
        bound.authorize(free_only=True, mode="job")
