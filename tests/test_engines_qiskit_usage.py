"""Native IBM resource-unit snapshots and offline checks of the free-only balance gate."""

from __future__ import annotations

import json
from unittest.mock import Mock

import pytest

from chemrefine.engines.qiskit.usage import require_available, usage_snapshot
from chemrefine.errors import ConfigError


def _snapshot(**fields):
    service = Mock(spec_set=["usage"])
    service.usage.return_value = fields
    snapshot = usage_snapshot(service)
    service.usage.assert_called_once_with()
    json.dumps(snapshot, allow_nan=False)
    return snapshot


def test_ru_fields_are_authoritative_and_private_fields_are_not_exposed():
    usage = _snapshot(
        usage_limit_ru=10,
        usage_consumed_ru=6.14783,
        usage_limit_reached=False,
        usage_consumed_seconds=412,
        usage_limit_seconds=600,
        usage_remaining_seconds=188,
        instance_id="private",
        plan_id="private",
    )
    assert usage == {
        "scope": "active_instance",
        "limit_ru": 10,
        "allocation_ru": None,
        "consumed_ru": 6.14783,
        "remaining_ru": 3.85217,
        "limit_reached": False,
    }
    require_available(usage)


@pytest.mark.parametrize("allocation", [None, 0, 0.1, 100])
def test_limit_takes_precedence_and_allocation_does_not_cap_available_units(allocation):
    usage = _snapshot(
        usage_limit_ru=0.3,
        usage_allocation_ru=allocation,
        usage_consumed_ru=0.1,
        usage_remaining_ru=0.3 - 0.1,
        usage_limit_reached=False,
    )
    assert usage["remaining_ru"] == 0.2
    require_available(usage)


def test_allocation_alone_only_informs_the_display():
    usage = _snapshot(usage_allocation_ru=5, usage_consumed_ru=1.25, usage_limit_reached=False)
    assert usage["remaining_ru"] == 3.75
    with pytest.raises(ConfigError, match="Cannot verify"):
        require_available(usage)


@pytest.mark.parametrize("limit,used", [(0, 0), (1.5, 1.5), (5, 6)])
def test_zero_limit_or_exhaustion_refuses_even_if_the_plan_flag_is_false(limit, used):
    usage = _snapshot(
        usage_allocation_ru=40,
        usage_limit_ru=limit,
        usage_consumed_ru=used,
        usage_limit_reached=False,
    )
    assert usage["remaining_ru"] == 0
    with pytest.raises(ConfigError, match="No resource units"):
        require_available(usage)


@pytest.mark.parametrize("used,remaining", [(1, None), (10, 0)])
def test_shared_usage_limit_blocks_even_an_individually_positive_balance(used, remaining):
    usage = _snapshot(usage_limit_ru=10, usage_consumed_ru=used, usage_limit_reached=True)
    assert usage["remaining_ru"] == remaining
    with pytest.raises(ConfigError, match="shared plan"):
        require_available(usage)


@pytest.mark.parametrize(
    "fields",
    [
        {"usage_limit_ru": 10},
        {"usage_limit_ru": 10, "usage_remaining_ru": 10},
        {"usage_consumed_ru": 0, "usage_remaining_ru": 10},
        {"usage_consumed_seconds": 0, "usage_limit_seconds": 600, "usage_remaining_seconds": 600},
        {"usage_limit_ru": 10, "usage_consumed_ru": 1, "usage_remaining_ru": 0},
        {"usage_limit_ru": 10, "usage_consumed_ru": 1, "usage_remaining_ru": 12},
        {"usage_limit_ru": 10, "usage_consumed_ru": 1, "usage_remaining_ru": "9"},
        {"usage_limit_ru": "10", "usage_consumed_ru": 1, "usage_allocation_ru": 10},
    ],
)
def test_incomplete_or_conflicting_numeric_data_do_not_authorize_a_job(fields):
    usage = _snapshot(**fields, usage_limit_reached=False)
    assert usage["remaining_ru"] is None
    with pytest.raises(ConfigError, match="Cannot verify"):
        require_available(usage)


@pytest.mark.parametrize("field", ["usage_limit_ru", "usage_consumed_ru"])
@pytest.mark.parametrize(
    "value", [-1, -0.1, True, False, None, "1", [], {}, float("inf"), float("nan"), 10**400]
)
def test_invalid_numbers_are_unknown(field, value):
    fields = {"usage_limit_ru": 10, "usage_consumed_ru": 1, "usage_limit_reached": False}
    fields[field] = value
    usage = _snapshot(**fields)
    assert usage[field.removeprefix("usage_")] is None
    assert usage["remaining_ru"] is None
    with pytest.raises(ConfigError, match="Cannot verify"):
        require_available(usage)


@pytest.mark.parametrize("flag", [None, 0, 1, "false"])
def test_only_an_explicit_boolean_false_allows_use(flag):
    usage = _snapshot(usage_limit_ru=10, usage_consumed_ru=1, usage_limit_reached=flag)
    assert usage["limit_reached"] is None
    with pytest.raises(ConfigError, match="Cannot verify"):
        require_available(usage)


def test_unavailable_usage_and_offline_results_are_sanitized():
    service = Mock(spec_set=["usage"])
    service.usage.side_effect = PermissionError("private")
    failed = usage_snapshot(service)
    service.usage.side_effect = None
    service.usage.return_value = ["private"]
    assert usage_snapshot(service) == failed == _snapshot()
    assert all(v is None for k, v in failed.items() if k != "scope")
    assert usage_snapshot(None) == {**failed, "scope": "offline"}
    with pytest.raises(ConfigError, match="Cannot verify"):
        require_available(failed)


@pytest.mark.parametrize(
    "patch",
    [{"scope": "offline"}, {"remaining_ru": 8}, {"consumed_ru": True}, {"limit_reached": 0}],
)
def test_guard_revalidates_decoded_and_modified_snapshots(patch):
    usage = _snapshot(usage_limit_ru=10, usage_consumed_ru=1, usage_limit_reached=False)
    with pytest.raises(ConfigError, match="Cannot verify"):
        require_available({**usage, **patch})
