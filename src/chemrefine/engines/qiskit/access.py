"""Bind IBM discovery and every chargeable Runtime operation to one verified instance."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from chemrefine.engines.qiskit.ibm import instance_region, private_sdk, runtime_service
from chemrefine.engines.qiskit.usage import require_available, usage_snapshot
from chemrefine.errors import ConfigError


@contextmanager
def provider_check() -> Iterator[None]:
    """Keep SDK errors and warnings containing account details out of preflight reports."""
    with private_sdk():
        try:
            yield
        except ConfigError:
            raise
        except Exception:
            raise ConfigError(
                "Cannot verify IBM access. Check the saved account, instance, backend and network."
            ) from None


def _resolve(service: Any, requested: str | None, *, refresh: bool = False) -> tuple[str, str]:
    """Refuse duplicate names, missing instances and automatic multi-plan selection."""
    if refresh:
        # Runtime 0.50 caches service.instances() forever. Use its bound
        # account's live listing, never a new client with ambient defaults.
        account = getattr(service, "_account", None)
        if account is None or account.instance != requested:
            raise ConfigError("The IBM client is no longer pinned to the selected instance.")
        instances = account.list_instances()
    else:
        instances = service.instances()
    field = "crn" if instance_region(requested) else "name"
    matches = [item for item in instances if requested is None or requested == item.get(field)]
    if len(matches) != 1 or instance_region(matches[0].get("crn")) is None:
        raise ConfigError("Select one accessible IBM Quantum instance by its exact CRN.")
    plan = matches[0].get("plan")
    # Only provider plan labels, never private instance names, leave discovery.
    label = "open" if plan == "open" else "non-open"
    if not isinstance(plan, str) or plan.strip().lower() in ("", "unknown"):
        label = "unknown"
    if label == "open" and matches[0].get("pricing_type", "free") != "free":
        label = "unknown"
    return matches[0]["crn"], label


@dataclass(frozen=True, repr=False)
class BoundInstance:
    """Local service and identity, never serialized into provider options or journals."""

    service: Any
    crn: str
    plan: str

    @property
    def fingerprint(self) -> str:
        """Identify the exact resolved instance without exporting its private CRN."""
        return hashlib.sha256(self.crn.encode()).hexdigest()

    def check_review(self, expected: str | None) -> None:
        """A GUI grant follows one instance even if its profile has been relinked."""
        if expected is not None and self.fingerprint != expected:
            raise ConfigError("The IBM instance changed. Review the account and balance again.")

    def check_active(self) -> None:
        """Detect SDK instance switches before attributing devices, jobs or usage."""
        if self.service.active_instance() != self.crn:
            raise ConfigError("IBM Runtime changed the active instance. Refusing to continue.")

    def usage(self) -> dict[str, Any]:
        """Read the native RU balance only from the selected instance."""
        with provider_check():
            self.check_active()
            snapshot = usage_snapshot(self.service)
            self.check_active()
            return {**snapshot, "plan": self.plan}

    def check_binding(self, obj: Any) -> None:
        """Runtime 0.50 routes using the backend or mode's instance, even in job mode."""
        if obj.service is not self.service or getattr(obj, "_instance", None) != self.crn:
            raise ConfigError("IBM backend or execution mode does not match the verified instance.")

    def targets(self, name: str | None = None) -> list[Any]:
        """Avoid backend(name)'s fallback search beyond the listed devices."""
        with provider_check():
            self.check_active()
            devices = list(self.service.backends(instance=self.crn, simulator=False, name=name))
            self.check_active()
            for backend in devices:
                self.check_binding(backend)
            return devices

    def authorize(self, *, free_only: bool, mode: str, instance: str | None = None) -> None:
        """Recheck plan binding and live usage before creating any provider work."""
        with provider_check():
            self.check_active()
            if _resolve(self.service, self.crn, refresh=True) != (self.crn, self.plan):
                raise ConfigError("IBM plan changed. Review the instance before continuing.")
            if instance_region(instance) and instance != self.crn:
                raise ConfigError("The selected IBM instance does not match the configured CRN.")
            check_policy(self.usage(), free_only=free_only, mode=mode, instance=instance)


def check_policy(
    usage: Mapping[str, Any], *, free_only: bool, mode: str, instance: str | None
) -> None:
    """Apply the same plan and balance rules to estimates and new requests."""
    plan = usage.get("plan")
    if plan == "open":
        if mode == "session":
            raise ConfigError("IBM Open Plan allows job or batch mode, not sessions.")
        require_available(usage)
    elif plan != "non-open" or free_only is not False:
        raise ConfigError("Free-only execution requires a verified IBM Open Plan instance.")
    elif not instance_region(instance):
        raise ConfigError("Using a non-Open plan requires an explicit instance CRN.")
    elif usage.get("limit_reached") is True:
        raise ConfigError("IBM reports the usage limit has been reached.")


def bind_instance(factory: Any, account_name: str | None, instance: str | None) -> BoundInstance:
    """Use a named account and pin a unique CRN, including for automatic SDK profiles."""
    if not account_name or not account_name.strip() or account_name.startswith("REPLACE_"):
        raise ConfigError("Specify a saved IBM account_name before using hardware.")
    if instance is not None and (
        not instance.strip()
        or instance == "auto"
        or (instance.startswith("crn:") and instance_region(instance) is None)
    ):
        raise ConfigError("Select an explicit IBM instance instead of auto.")
    with provider_check():
        service = runtime_service(factory, name=account_name, instance=instance)
        managed = account_name.startswith("chemrefine:")
        selected = service.active_instance() if managed else instance
        crn, plan = _resolve(service, selected)
        if not managed and instance != crn:
            # A service initialized with auto-selection or a name can re-resolve
            # an executor's backend string using a different instance at run time.
            service = runtime_service(factory, name=account_name, instance=crn)
            if _resolve(service, crn) != (crn, plan):
                raise ConfigError("IBM plan changed while resolving the selected instance.")
        bound = BoundInstance(service, crn, plan)
        bound.check_active()
        return bound
