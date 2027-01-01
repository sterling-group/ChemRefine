"""Resolve a CPU calculation without provisioning or submitting a job."""

from __future__ import annotations

from dataclasses import replace

from chemrefine import compute, pool_store, provider_plugins, resources
from chemrefine.broker import Offer
from chemrefine.calculation_request import Operation
from chemrefine.errors import ConfigError

_SUPPORTED = {"local", "ssh", "cluster"}


def _check(offer: Offer, engine: str, cpus: int) -> Offer:
    """Preserve the exact live offer so portable review can recheck its binding."""
    if not offer.live or offer.provider.controller is not None:
        raise ConfigError("Snapshot offers are read-only. Select a live calculation provider.")
    req = offer.requirements
    resource = offer.provider.resource
    if (
        resource.kind not in _SUPPORTED
        or req.engine not in (None, engine)
        or req.gpus
        or not req.cpus <= cpus <= resource.cpus
    ):
        raise ConfigError("The selected offer does not match this CPU energy request.")
    return offer


def select(
    provider: str | Offer, *, engine: str, cpus: int, operation: Operation | None = None
) -> str | Offer:
    """Resolve one explicit offer, saved profile, saved pool or registered adapter.

    Name lookup is offline. Only a named pool or registered adapter invokes
    live discovery. Never import an installed entry point or switch providers
    if review of the first eligible destination fails.
    """
    if isinstance(provider, Offer):
        checked = _check(provider, engine, cpus)
        if operation is None:
            return checked
        if provider.requirements.operation not in (
            None,
            operation,
        ) or not provider.provider.supports(engine, operation):
            raise ConfigError("The offer does not support this calculation.")
        requirements = checked.requirements.model_copy(
            update={"operation": operation, "engine": engine}
        )
        return replace(checked, requirements=requirements)
    if not isinstance(provider, str):
        raise ConfigError("Choose a provider name or a live offer.")

    inventory = compute.resource_inventory()
    profiles = {row.name: row for row in inventory.resources}
    service = any(item.name == provider for item in inventory.services)
    pool = any(row["name"] == provider for row in pool_store.catalog())
    registered = provider in provider_plugins.plugins.names()
    if sum((provider in profiles, service, pool, registered)) > 1:
        raise ConfigError("Ambiguous calculation provider name. Use a unique name or a live offer.")

    if provider in profiles:
        profile = profiles[provider]
        if profile.kind not in _SUPPORTED:
            raise ConfigError("Choose a local, SSH or remote Slurm profile.")
        if cpus > profile.cpus:
            raise ConfigError("The selected profile has insufficient CPUs.")
        return provider
    if pool:
        offers = resources.find(pool=provider, engine=engine, cpus=cpus, operation=operation)
    elif registered:
        offers = resources.find(provider=provider, engine=engine, cpus=cpus, operation=operation)
    else:
        raise ConfigError(
            "Unknown calculation provider. Choose a saved profile, pool or registered adapter."
        )
    if not offers:
        raise ConfigError("No eligible provider meets this calculation request.")
    return _check(offers[0], engine, cpus)
