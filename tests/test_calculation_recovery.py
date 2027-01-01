"""Verify previously staged scientific inputs independently of the current engine recipe."""

from __future__ import annotations

import json
import subprocess
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

import chemrefine as cr
from chemrefine import calculation_data, cloud_plan, input_tree, portable, workflows
from chemrefine import calculation_sdk as sdk
from chemrefine import remote_wire as wire
from chemrefine.errors import ConfigError
from chemrefine.resources import ComputeResource


@pytest.fixture
def saved(tmp_path, monkeypatch):
    """Make synthetic completed receipts with real normalized input manifests."""
    for name in ("HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_CONFIG_HOME"):
        monkeypatch.setenv(name, str(tmp_path / name))
    monkeypatch.setattr(subprocess, "Popen", Mock(side_effect=AssertionError("external launch")))

    def stage(operation="gradient", *, water=False):
        xyz = (
            workflows.water_inputs()["step1.xyz"]
            if water
            else "2\nsource only\nH 0 0 0\nH 0 0 0.74\n"
        )
        molecule = cr.Molecule.from_xyz(xyz, charge=0, multiplicity=1)
        request = cr.calculation(
            operation, molecule, engine="PySCF", method="PBE" if water else "HF", basis="def2-SVP"
        )
        resource = ComputeResource(name="here", cpus=4, gpus=0)
        source = request.study().parent
        plan = cloud_plan.transport_plan(resource, source)
        root = wire.directory("worker", "b" * 20, create=True)
        work = root / "work"
        work.mkdir(mode=0o700)
        cloud_plan.transport_stage(resource, source, work, plan["digest"])
        ticket = wire.Ticket(
            run_id=root.name,
            workflows=1,
            nonce="c" * 64,
            digest=plan["digest"],
            payload=wire.pack(work),
        )
        job = portable.Job(
            id=ticket.run_id,
            route="run",
            profile="here",
            created=1,
            digest=ticket.digest,
            payload_sha256=ticket.payload,
            calculation=request,
        )
        intent = wire.directory("portable", job.id, create=True) / "intent.json"
        wire.save(intent, job)
        wire.save(root / "ticket.json", ticket)
        (root / "active").touch(mode=0o600)
        folder = work / "000000"
        (folder / "success").touch()
        (folder / "status").write_bytes(b"0\n")
        result = folder / "outputs/step1/0"
        result.mkdir(parents=True)
        energy = -76.27200096169335 if water else -1.1
        (folder / "outputs/steps.csv").write_text(
            f"Step,Energy type,Energy (Hartree)\n1,electronic,{energy}\n"
        )
        if job.water:
            (result / "step1_0.runlog").write_text(f"converged SCF energy = {energy}\n")
        elif operation == "energy":
            (result / "step1_0.result.json").write_text(
                json.dumps({"energy_hartree": energy, "converged": True})
            )
        else:
            values = {
                "operation": operation,
                "symbols": molecule.symbols,
                "positions_angstrom": molecule.positions_angstrom,
                "energy_hartree": energy,
                "gradient_hartree_per_bohr": [[0.0, 0.0, 0.0]] * len(molecule.symbols),
                "engine_version": "2.15.1",
                "converged": True,
            }
            if operation == "optimize":
                values.update(steps=2, positions_angstrom=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.75]])
            (result / "calculation.json").write_text(json.dumps(values))

        def seal():
            wire.save(
                root / "finished.json",
                wire.Receipt(ticket=ticket, state="complete", checksum=wire.pack(work)),
            )

        seal()
        return SimpleNamespace(folder=folder, job=job, intent=intent, seal=seal, request=request)

    return stage


@pytest.mark.parametrize(
    "op,water", [("energy", True), ("energy", False), ("gradient", False), ("optimize", False)]
)
def test_recovery_does_not_depend_on_current_templates(saved, monkeypatch, op, water):
    case = saved(op, water=water)
    before = case.job.result()
    sdk.verify_study(case.folder, op)
    old = sdk.recipe

    def changed(request):
        options, body = old(request)
        return options, body + "\n# updated worker recipe\n"

    monkeypatch.setattr(sdk, "recipe", changed)
    if not water:
        with pytest.raises(ConfigError, match="inputs differ"):
            sdk.verify_study(case.folder, op)
    missing = Mock(side_effect=AssertionError("recovery must not invoke the current recipe"))
    monkeypatch.setattr(sdk, "recipe", missing)
    after = cr.job(case.job.id).result()
    missing.assert_not_called()
    assert before == after and after.request == case.request and after.converged
    assert after.source_sha256 == case.request.molecule.source_sha256
    assert after.agrees is (True if water else None)
    if op == "optimize":
        assert after.positions_angstrom[-1][-1] == 0.75
        assert after.request.molecule.positions_angstrom[-1][-1] == 0.74


@pytest.mark.parametrize(
    "name", ["input.yaml", "step1.xyz", "templates/step1.py", "templates/cpu.slurm.header"]
)
def test_changed_inputs_rejected_even_if_returned_snapshot_was_resealed(saved, name):
    case = saved()
    with (case.folder / name).open("ab") as stream:
        stream.write(b"\n")
    case.seal()
    with pytest.raises(ConfigError, match="inputs differ"):
        cr.job(case.job.id).result()


def test_frequencies_export_preserves_signed_modes_in_their_original_order(saved):
    case = saved("frequencies", water=True)
    # Deliberately unsorted synthetic values distinguish sign changes from reordering.
    frequencies = (3300.25, 0.0, -173.5)
    modes = (
        ((0.0, -0.1, 0.0), (0.3, 0.8, 0.0), (-0.3, 0.8, 0.0)),
        ((0.0, 0.1, 0.0), (0.4, -0.8, 0.0), (-0.4, -0.8, 0.0)),
        ((0.1, 0.0, 0.0), (-0.8, 0.2, 0.0), (-0.8, -0.2, 0.0)),
    )
    path = case.folder / "outputs/step1/0/calculation.json"
    report = json.loads(path.read_bytes())
    report.update(frequencies_cm1=frequencies, normal_modes=modes)
    path.write_text(json.dumps(report))
    case.seal()
    result = cr.job(case.job.id).result()
    assert isinstance(result, cr.CalculationResult)
    encoded = json.dumps(result.to_dict()["data"], allow_nan=False)
    restored = calculation_data.CalculationData.model_validate_json(encoded)
    assert restored == result.data
    assert restored.frequencies_cm1 == frequencies
    assert restored.normal_modes == modes


def test_relabelled_operation_must_match_both_request_and_workflow(saved):
    case = saved("gradient")
    sdk.verify_study(case.folder, "gradient", request=case.request)
    path = case.folder / "input.yaml"
    config = yaml.safe_load(path.read_bytes())
    config["steps"][0]["operation"] = "frequencies"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    for operation in ("gradient", "frequencies"):
        with pytest.raises(ConfigError, match="inputs differ"):
            sdk.verify_study(case.folder, operation, request=case.request)


def test_saved_request_cannot_relabel_approved_science(saved):
    case = saved("optimize")
    values = case.request.model_dump(mode="json")
    molecule = values["molecule"]
    for changes in (
        {"method": "PBE0"},
        {"basis": "STO-3G"},
        {"engine": "other"},
        {"operation": "gradient"},
        {"max_steps": 10},
        {"gradient_tolerance": 0.01},
        {"molecule": dict(molecule, multiplicity=3)},
        {"molecule": dict(molecule, charge=1, multiplicity=2)},
        {"molecule": dict(molecule, positions_angstrom=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.75]])},
    ):
        request = cr.Calculation.model_validate_json(json.dumps({**values, **changes}))
        wire.save(case.intent, case.job.model_copy(update={"calculation": request}))
        with pytest.raises(ConfigError, match="inputs differ"):
            cr.job(case.job.id).result()


def test_water_convergence_and_legacy_result_keep_independent_rules(saved):
    case = saved("energy", water=True)
    (case.folder / "outputs/step1/0/step1_0.runlog").unlink()
    case.seal()
    with pytest.raises(ConfigError, match="convergence"):
        cr.job(case.job.id).result()
    wire.save(case.intent, case.job.model_copy(update={"calculation": None}))
    legacy = cr.job(case.job.id).result()
    assert legacy.agrees and legacy.converged is None
    assert not isinstance(legacy, cr.CalculationResult)


def test_reject_alias_and_disagreement_with_embedded_geometry(saved):
    case = saved()
    path = case.folder / "input.yaml"
    raw = yaml.safe_load(path.read_bytes())
    raw["steps"][0]["options"]["extra"]["geometry_angstrom"][1][1][2] = 0.75
    for altered in (yaml.safe_dump(raw), "a: &x 1\nb: *x\n"):
        path.write_text(altered)
        with pytest.raises(ConfigError, match="inputs differ"):
            sdk.verify_study(case.folder, "gradient")


def test_bounded_reads_and_no_links(saved, tmp_path):
    case = saved()
    for filename, limit in (
        ("input.yaml", 256 * 1024),
        ("step1.xyz", 8 * 1024**2),
        ("templates/step1.py", 8 * 1024**2),
    ):
        source = case.folder / filename
        original = source.read_bytes()
        with source.open("wb") as stream:
            stream.truncate(limit + 1)
        with pytest.raises(ConfigError):
            sdk.verify_study(case.folder, "gradient")
        source.write_bytes(original)
        alias = tmp_path / "linked"
        alias.hardlink_to(source)
        with pytest.raises(ConfigError):
            sdk.verify_study(case.folder, "gradient")
        alias.unlink()
    templates = case.folder / "templates"
    templates.rename(tmp_path / "other")
    templates.symlink_to(tmp_path / "other", target_is_directory=True)
    with pytest.raises(ConfigError):
        sdk.verify_study(case.folder, "gradient")


def test_short_read_fails_closed(saved, monkeypatch):
    case = saved()
    original = input_tree.file

    @contextmanager
    def short(parent, name):
        with original(parent, name) as stream:
            yield SimpleNamespace(fileno=stream.fileno, read=lambda n: b"")

    monkeypatch.setattr(input_tree, "file", short)
    with pytest.raises(ConfigError):
        sdk.verify_study(case.folder, "gradient")
