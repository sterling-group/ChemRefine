"""Read native IBM resource units and check a verified Open instance's current balance.

The provider can report a plan-wide block even when an instance has unused
capacity. An allocation can inform the display but cannot verify a hard limit.
A positive balance is a point-in-time check, not a reservation or a price quote.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from decimal import Decimal
from typing import Any

from chemrefine.errors import ConfigError


def _amount(value: object) -> float | None:
    """Accept finite, nonnegative JSON numbers. Never coerce strings or booleans."""
    if type(value) is int and 0 <= value < 2**53:
        return float(value)
    if type(value) is float and math.isfinite(value) and value >= 0:
        return value
    return None


def _balance(bound: float, used: float) -> float:
    """Subtract the reported decimals without showing spurious binary rounding digits."""
    return max(0.0, float(Decimal(str(bound)) - Decimal(str(used))))


def usage_snapshot(service: Any | None) -> dict[str, Any]:
    """Read once and return only sanitized RU values and the provider's usage flag.

    Ignore the old time fields, even if the SDK synthesizes remaining seconds.
    If usage discovery is unavailable, keep device discovery usable and report
    unknown values instead of manufacturing a zero or exposing provider errors.
    """
    data: Mapping[str, Any] = {}
    if service is not None:
        try:
            reported = service.usage()
        except Exception:
            reported = None
        if isinstance(reported, Mapping):
            data = reported
    allocation = _amount(data.get("usage_allocation_ru"))
    limit = _amount(data.get("usage_limit_ru"))
    consumed = _amount(data.get("usage_consumed_ru"))
    flag = data.get("usage_limit_reached")
    reached = flag if isinstance(flag, bool) else None

    bound = allocation if data.get("usage_limit_ru") is None else limit
    remaining = None
    if bound is not None and consumed is not None:
        remaining = _balance(bound, consumed)
        # Only accept a provider-supplied remainder when it corroborates the inputs.
        if "usage_remaining_ru" in data:
            reported_ru = _amount(data["usage_remaining_ru"])
            if reported_ru is None or not math.isclose(remaining, reported_ru, rel_tol=1e-12):
                remaining = None
        if reached and remaining:
            remaining = None
    return {
        "scope": "offline" if service is None else "active_instance",
        "allocation_ru": allocation,
        "limit_ru": limit,
        "consumed_ru": consumed,
        "remaining_ru": remaining,
        "limit_reached": reached,
    }


def require_available(usage: Mapping[str, Any]) -> None:
    """Refuse new jobs unless the provider confirms usable, unexhausted instance RUs."""
    if usage.get("limit_reached") is True:
        raise ConfigError("IBM reports the instance or shared plan usage limit has been reached.")
    limit = _amount(usage.get("limit_ru"))
    consumed = _amount(usage.get("consumed_ru"))
    remaining = _amount(usage.get("remaining_ru"))
    if (
        usage.get("scope") != "active_instance"
        or usage.get("limit_reached") is not False
        or limit is None
        or consumed is None
        or remaining is None
        or remaining != _balance(limit, consumed)
    ):
        raise ConfigError("Cannot verify the active IBM instance's available resource units (RU).")
    if remaining == 0:
        raise ConfigError("No resource units (RU) remain on the active IBM instance.")
