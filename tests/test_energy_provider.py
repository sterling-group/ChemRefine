"""CPU energy selection through the real broker and a fully simulated profile catalog."""

from __future__ import annotations

import subprocess
import time
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import chemrefine as cr
from chemrefine import compute, pool_store, provider_plugins, providers
from chemrefine import provider_sdk as sdk
from chemrefine.broker import Offer, ResourceRequirements
from chemrefine.energy_provider import select
from chemrefine.errors import ConfigError


def _capabilities(resource):
    return sdk.ProviderCapabilities(
        resource=resource,
        status="observed",
        observed_at=int(time.time()),
        observed=sdk.Observation(
            system="Linux",
            architecture="x86_64",
            python_version="3.12.4",
            chemrefine_version=cr.__version__,
            usable_cpus=8,
            memory_mb=32000,
            engines=(
                sdk.Engine(name="pyscf", source="package", package="pyscf", version="2.15.1"),
            ),
        ),
    )


@pytest.fixture
def lab(monkeypatch):
    blocked = Mock(side_effect=AssertionError("unexpected process, plugin load or execution"))
    monkeypatch.setattr(subprocess, "Popen", blocked)
    monkeypatch.setattr(provider_plugins.metadata, "entry_points", blocked)
    profiles = {
        name: sdk.ComputeResource(name=name, kind=kind, cpus=cpus)
        for name, kind, cpus in (
            ("here", "local", 8),
            ("school", "cluster", 32),
            ("metered", "ssh", 8),
            ("vm", "cloud", 4),
            ("small", "ssh", 1),
            ("workstation", "ssh", 4),
            ("native", "slurm", 8),
        )
    }
    profiles["elastic"] = sdk.ComputeResource(
        name="elastic", kind="elastic", cpus=8, provider="aws", region="east"
    )
    inventory = compute.ResourceInventory(
        tuple(profiles.values()), (compute.ServiceReference("service", "ibm"),), False
    )
    monkeypatch.setattr(compute, "resource_inventory", lambda: inventory)
    monkeypatch.setattr(compute, "get_resource", profiles.__getitem__)
    monkeypatch.setattr(
        compute,
        "get_target",
        lambda name: compute.Target(
            name=name,
            kind=profiles[name].kind,
            max_cores=profiles[name].cpus,
            host=None if name == "here" else "alias",
        ),
    )
    group = pool_store.parse(
        {
            "name": "approved-labs",
            "policy": {"max_cpus": 8, "deadline_minutes": 60, "allow_cloud": True},
            "members": [
                {"profile": name, "minutes": 1, "hourly_usd": 2 if name == "metered" else 0}
                for name in ("metered", "vm", "elastic", "small", "workstation", "here")
            ],
        }
    )
    catalog = [group.model_dump(mode="json")]
    monkeypatch.setattr(pool_store, "catalog", lambda: catalog)
    monkeypatch.setattr(pool_store, "load", lambda name: group)

    def inspect(*, on, live, runs=None):
        assert live and not runs
        return sdk.ProviderRegistry(providers=tuple(_capabilities(profiles[name]) for name in on))

    discovery = Mock(side_effect=inspect)
    monkeypatch.setattr(providers, "discover", discovery)
    registry = sdk.ProviderPlugins()
    for mod in (provider_plugins, sdk):
        monkeypatch.setattr(mod, "plugins", registry)
    adapter = SimpleNamespace(
        identity="site-a",
        api_version=sdk.API_VERSION,
        capabilities=Mock(return_value=_capabilities(profiles["workstation"])),
        quote=blocked,
        submit=blocked,
        results=blocked,
        status=blocked,
    )
    registry.register("partner", adapter)
    yield SimpleNamespace(
        profiles=profiles, registry=registry, adapter=adapter, catalog=catalog, discovery=discovery
    )
    blocked.assert_not_called()


def _select(provider):
    return select(provider, engine="pyscf", cpus=4)


def test_saved_names_are_offline_and_unknown_targets_fail_closed(lab):
    for name in ("here", "school", "workstation"):
        assert _select(name) == name
    for invalid in ("service", "native", "small", "vm", "elastic", "missing", "", None):
        with pytest.raises(ConfigError):
            _select(invalid)
    lab.discovery.assert_not_called()
    lab.adapter.capabilities.assert_not_called()


def test_duplicate_names_are_ambiguous_before_discovery(lab):
    for name in ("here", "workstation", "service", "approved-labs"):
        lab.registry.register(name, lab.adapter)
        with pytest.raises(ConfigError, match="Ambiguous"):
            _select(name)
    lab.discovery.assert_not_called()
    lab.adapter.capabilities.assert_not_called()


def test_pool_preserves_order_and_excludes_metered_and_cloud_before_contact(lab):
    chosen = _select("approved-labs")
    assert chosen.live and chosen.name == "workstation"
    assert chosen.requirements == ResourceRequirements(engine="pyscf", cpus=4)
    assert lab.discovery.call_args.kwargs["on"] == ("small", "workstation", "here")
    assert _select(chosen) is chosen
    lab.discovery.assert_called_once()
    lab.profiles["workstation"] = lab.profiles["workstation"].model_copy(update={"cpus": 2})
    with pytest.raises(ConfigError, match="changed"):
        chosen.recheck()
    lab.discovery.assert_called_once()
    with pytest.raises(ConfigError, match="No eligible"):
        select("approved-labs", engine="pyscf", cpus=9)


def test_registered_provider_discovery_checks_capabilities_only(lab):
    offer = _select("partner")
    assert offer.name == "partner" and offer.plugin == "partner"
    assert offer.provider.name == "workstation"
    assert _select(offer) is offer
    lab.discovery.assert_not_called()
    lab.adapter.capabilities.assert_called_once_with()
    lab.adapter.capabilities.side_effect = RuntimeError("private")
    with pytest.raises(ConfigError, match="No eligible"):
        _select("partner")


def test_rejects_snapshot_and_incompatible_offers_without_new_search(lab):
    row = _capabilities(lab.profiles["workstation"])
    snapshot = Offer(row, ResourceRequirements(), ())
    with pytest.raises(ConfigError, match="read-only"):
        _select(snapshot)
    live = snapshot.for_plugin("partner", "site-a")
    for request in (
        ResourceRequirements(engine="other"),
        ResourceRequirements(gpus=1),
        ResourceRequirements(cpus=5),
    ):
        with pytest.raises(ConfigError, match="CPU energy"):
            _select(replace(live, requirements=request))
    lab.adapter.capabilities.assert_not_called()
    lab.discovery.assert_not_called()
