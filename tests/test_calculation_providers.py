"""Operation-aware selection, immutable publication and preflight refusal."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import ValidationError
from test_calculation_api import lab as lab
from test_providers import observation

import chemrefine as cr
from chemrefine import federation, provider_probe, providers
from chemrefine import provider_sdk as sdk
from chemrefine.broker import ResourceBroker, ResourceRequirements
from chemrefine.errors import ConfigError

SCIENCE = {"engine": "pyscf", "method": "PBE", "basis": "def2-SVP"}


def test_find_filters_operations_and_binds_the_selected_offer(lab, monkeypatch):
    monkeypatch.setattr(
        provider_probe,
        "probe",
        lambda _: observation().model_copy(update={"chemrefine_version": cr.__version__}),
    )
    req = cr.calculation("gradient", lab.molecule, **SCIENCE)
    (offer,) = req.find()
    assert offer.provider.supports("pyscf", "gradient")
    assert offer.requirements.operation == "gradient"
    assert offer.provider.calculations[0].operations == cr.calculation_sdk.capabilities()["pyscf"]
    assert not cr.resources.find(engine="pyscf", operation="gradient", qualified=True)
    assert not cr.resources.find(engine="missing", operation="gradient")
    with pytest.raises(ValidationError, match="operation requires"):
        cr.resources.find(operation="gradient")
    plan = req.plan(provider=offer)
    assert plan.calculation == req
    other = cr.calculation("optimize", lab.molecule, **SCIENCE)
    with pytest.raises(ConfigError, match="offer"):
        other.plan(provider=offer)
    with pytest.raises(ConfigError, match="operation"):
        cr.plan(other.study(), on=offer)
    anonymous = replace(offer, provider=offer.provider.model_copy(update={"calculations": ()}))
    with pytest.raises(ConfigError, match="support"):
        req.plan(provider=anonymous)
    with pytest.raises(ConfigError, match="changed"):
        anonymous.recheck()
    lab.start.assert_not_called()


def test_compatibility_and_provider_capabilities(lab, monkeypatch):
    monkeypatch.setattr(
        provider_probe,
        "probe",
        lambda _: observation().model_copy(update={"chemrefine_version": cr.__version__}),
    )
    row = cr.resources.discover(on="here", live=True)["here"]
    data = row.model_dump()
    cap = sdk.CalculationCapability(engine="pyscf", operations=("gradient",))
    new = providers.ProviderCapabilities.model_validate({**data, "calculations": (cap,)})
    broker = ResourceBroker(providers.ProviderRegistry(providers=(new,)))
    assert broker.find(ResourceRequirements(engine="pyscf", operation="gradient"))
    assert not broker.find(ResourceRequirements(engine="pyscf", operation="frequencies"))
    for items in (
        (cap, cap),
        (cap, sdk.CalculationCapability(engine="pyscf", operations=("energy",))),
        (sdk.CalculationCapability(engine="orca", operations=("energy",)),),
        (sdk.CalculationCapability(engine="pyscf", operations=("energy", "energy")),),
    ):
        with pytest.raises(ValidationError):
            providers.ProviderCapabilities.model_validate({**data, "calculations": items})
    old = row.model_copy(update={"calculations": ()})
    assert "calculations" not in old.model_dump()
    assert "operation" not in ResourceRequirements().model_dump()
    assert not old.supports("pyscf", "frequencies")
    lab.start.assert_not_called()


def test_publication_from_native_recipe_requires_matching_limits(lab):
    request = cr.calculation("gradient", lab.molecule, **SCIENCE)
    plan = request.plan()
    publish = federation.Publication.from_plan
    publication = publish("derivative", plan, memory_gb=8, minutes=15)
    assert publication.operation == "gradient" and publication.payload_sha256 == plan.payload_sha256
    assert publication.source == plan.source / "input.yaml" and publication.partition is None
    for invalid in (replace(plan, calculation=None), replace(plan, route="provider")):
        with pytest.raises(ConfigError, match="native"):
            publish("derivative", invalid, memory_gb=8, minutes=15)
    water = cr.calculation(
        "energy", cr.water_reference().with_name("step1.xyz"), charge=0, multiplicity=1, **SCIENCE
    )
    with pytest.raises(ConfigError, match=r"Publication\.water"):
        publish("water", water.plan(), memory_gb=8, minutes=15)
    review = SimpleNamespace(
        job=SimpleNamespace(cpus=4, gpus=0, minutes=15, memory_gb=8, partition="cpu")
    )
    scheduled = replace(plan, route="cluster", _review=review)
    with pytest.raises(ConfigError, match="allocation"):
        publish("test", scheduled, memory_gb=4, minutes=15)
    assert publish("test", scheduled, memory_gb=8, minutes=15).partition == "cpu"
    lab.start.assert_not_called()


def test_invalid_copy_is_revalidated_before_contact(lab, monkeypatch):
    req = cr.calculation("optimize", lab.molecule, **SCIENCE)
    probe = Mock(side_effect=AssertionError("no contact"))
    monkeypatch.setattr(provider_probe, "probe", probe)
    for forged in (
        req.model_copy(update={"max_steps": 0}),
        req.model_copy(update={"molecule": req.molecule.model_copy(update={"charge": 1})}),
    ):
        for action in (forged.find, forged.study, forged.plan, forged.submit):
            with pytest.raises(ConfigError, match="Invalid scientific request"):
                action()
    probe.assert_not_called()
    lab.start.assert_not_called()
    assert not cr.jobs()


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_coordinates_rejected_before_discovery(lab, monkeypatch, value):
    request = cr.calculation("gradient", lab.molecule, **SCIENCE)
    positions = (lab.molecule.positions_angstrom[0], (0.0, value, 0.74))
    with pytest.raises(ValidationError, match="finite"):
        cr.Molecule.model_validate({**lab.molecule.model_dump(), "positions_angstrom": positions})
    # model_copy(update=...) skips validation, so discovery must recheck the nested geometry.
    forged = lab.molecule.model_copy(update={"positions_angstrom": positions})
    finder = Mock(side_effect=AssertionError("Unexpected discovery"))
    monkeypatch.setattr(cr.resources, "find", finder)
    with pytest.raises(ConfigError, match="Invalid scientific request"):
        request.model_copy(update={"molecule": forged}).find()
    finder.assert_not_called()
    lab.start.assert_not_called()


@pytest.mark.parametrize(
    "header",
    ["net_charge=0 charge=1", "multiplicity=1 multiplicity=1", "multiplicity=1 multiplicity=3"],
)
def test_ambiguous_xyz_header_is_rejected_before_planning(lab, header):
    lab.source.write_text(f"1\n{header}\nHe 0 0 0\n")
    with pytest.raises(ConfigError, match="ambiguous"):
        cr.calculation("energy", lab.source, charge=0, multiplicity=1, **SCIENCE)
    lab.start.assert_not_called()


def test_original_single_point_imports_share_the_unified_api():
    from chemrefine import single_point

    assert single_point.energy is cr.energy
    assert single_point.plan_energy is cr.plan_energy
    assert single_point.EnergyResult is cr.CalculationResult


def test_operation_claims_stay_with_their_engine_after_serialization():
    seen = observation().model_copy(update={"chemrefine_version": cr.__version__})
    (first,) = seen.engines
    second = first.model_copy(update={"name": "other", "package": "other"})
    row = providers.ProviderCapabilities(
        resource=sdk.ComputeResource(name="site", kind="local", cpus=8),
        status="observed",
        observed=seen.model_copy(update={"engines": (first, second)}),
        observed_at=123,
        calculations=(
            sdk.CalculationCapability(engine=first.name, operations=("energy", "gradient")),
            sdk.CalculationCapability(engine=second.name, operations=("optimize", "frequencies")),
        ),
    )
    restored = providers.ProviderCapabilities.model_validate_json(row.model_dump_json())
    broker = ResourceBroker(providers.ProviderRegistry(providers=(restored,)))
    for engine, operations in (
        (first, {"energy", "gradient"}),
        (second, {"optimize", "frequencies"}),
    ):
        for op in ("energy", "gradient", "optimize", "frequencies"):
            request = ResourceRequirements(engine=engine.name, operation=op)
            assert bool(broker.find(request)) == (op in operations)
