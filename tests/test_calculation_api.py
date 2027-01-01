"""Scientific API with actual portable input staging and synthetic worker results."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml
from pydantic import ValidationError

import chemrefine as cr
from chemrefine import calculation_result, compute, portable, remote_worker, workflows
from chemrefine import remote_wire as wire
from chemrefine.errors import ConfigError

_XYZ = "2\nprivate comment\nH 0 0 0\nH 0 0 0.7415123456789123\n"
_SCIENCE = {"engine": "pyscf", "method": "PBE", "basis": "def2-SVP"}
_STATE = {"charge": 0, "multiplicity": 1}
_INITIAL = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.7415123456789123))
_FINAL = ((0.0, 0.0, -0.01), (0.0, 0.0, 0.75301234567891))
_MODE = ((0.0, 0.0, -0.7), (0.0, 0.0, 0.7))


def _finish(ticket, stream):
    """Consume the actual staged request without executing the generated program."""
    root = wire.directory("worker", ticket.run_id, create=True)
    wire.unpack(stream, root / "work", ticket.payload)
    wire.save(root / "ticket.json", ticket)
    (root / "active").touch(mode=0o600)
    folder = root / "work/000000"
    (folder / "status").write_text("0\n")
    (folder / "success").touch()
    output = folder / "outputs/step1/0"
    output.mkdir(parents=True)
    (step,) = yaml.safe_load((folder / "input.yaml").read_text())["steps"]
    op = step["operation"]
    water = ticket.payload == workflows.slurm_reference()["payload"]
    energy = -76.27200096169332 if water else -1.112345678912345
    (folder / "outputs/steps.csv").write_text(
        f"Step,Conformer,Energy type,Energy (Hartree)\n1,0,electronic,{energy}\n"
    )
    if water:
        (output / "step1_0.runlog").write_text(f"converged SCF energy = {energy}\n")
    elif op == "sp":
        (output / "step1_0.result.json").write_text(
            json.dumps({"energy_hartree": energy, "converged": True})
        )
    else:
        symbols, positions = zip(*step["options"]["extra"]["geometry_angstrom"], strict=True)
        payload: dict[str, object] = {
            "operation": op,
            "symbols": symbols,
            "positions_angstrom": positions,
            "energy_hartree": energy,
            "converged": True,
            "engine_version": "2.15.1",
            "gradient_hartree_per_bohr": [[0.03, 0.04, 0.0], [-0.03, -0.04, 0.0]],
        }
        if op == "optimize":
            payload.update(
                positions_angstrom=_FINAL,
                steps=3,
                gradient_hartree_per_bohr=[[0, 0, 0.00001], [0, 0, -0.00001]],
            )
        elif op == "frequencies":
            payload.update(frequencies_cm1=[-420.5], normal_modes=[_MODE])
        (output / "calculation.json").write_text(json.dumps(payload))
    wire.save(
        root / "finished.json",
        wire.Receipt(ticket=ticket, state="complete", checksum=wire.pack(root / "work")),
    )


@pytest.fixture
def lab(tmp_path, monkeypatch):
    for key in ("HOME", "XDG_STATE_HOME", "XDG_DATA_HOME", "XDG_CONFIG_HOME"):
        monkeypatch.setenv(key, str(tmp_path / key))
    blocked = Mock(side_effect=AssertionError("Unexpected process"))
    monkeypatch.setattr(subprocess, "Popen", blocked)
    monkeypatch.setattr(portable, "preflight_backends", Mock())
    monkeypatch.setattr(portable, "_local_runtime", Mock())
    monkeypatch.setattr(
        compute, "_here", lambda: compute.Target(name="here", kind="local", max_cores=8)
    )
    start = Mock(side_effect=_finish)
    monkeypatch.setattr(remote_worker, "start", start)
    compute.add({"name": "bench", "kind": "local", "max_cores": 4, "max_gpus": 0})
    path = tmp_path / "private.xyz"
    path.write_text(_XYZ)
    yield SimpleNamespace(source=path, molecule=cr.Molecule.from_xyz(_XYZ, **_STATE), start=start)
    blocked.assert_not_called()


def test_molecule_snapshot_and_request_identity(lab):
    original = lab.molecule
    assert (
        original
        == cr.Molecule.from_file(lab.source, **_STATE)
        == cr.Molecule.from_xyz(_XYZ.encode(), **_STATE)
    )
    assert original.source_sha256 == hashlib.sha256(_XYZ.encode()).hexdigest()
    assert original.symbols == ("H", "H") and original.positions_angstrom == _INITIAL
    text = original.to_xyz()
    assert "charge=0 multiplicity=1 units=angstrom" in text and "private" not in text
    assert cr.Molecule.from_xyz(text, **_STATE).positions_angstrom == _INITIAL
    request = cr.calculation("gradient", lab.source, **_STATE, **_SCIENCE)
    assert request.molecule == original and isinstance(request, cr.Calculation)
    assert cr.Calculation.model_validate_json(request.model_dump_json()) == request
    same = cr.calculation(
        "gradient",
        cr.Molecule.from_xyz(text, **_STATE),
        engine="PySCF",
        method="pbe",
        basis="def2-svp",
    )
    assert same.molecule.source_sha256 != original.source_sha256
    assert same.fingerprint == request.fingerprint
    assert cr.calculation("energy", original, **_SCIENCE).fingerprint != request.fingerprint
    opt = cr.calculation("optimize", original, **_SCIENCE)
    explicit = cr.calculation(
        "optimize", original, **_SCIENCE, max_steps=100, gradient_tolerance=0.0003
    )
    assert opt.fingerprint == explicit.fingerprint
    assert (
        opt.fingerprint
        != cr.calculation("optimize", original, **_SCIENCE, max_steps=20).fingerprint
    )
    lab.source.write_text(_XYZ.replace("0.7415123456789123", "0.7415123456789124"))
    assert (
        cr.calculation("gradient", lab.source, **_STATE, **_SCIENCE).fingerprint
        != request.fingerprint
    )
    source = request.study(cpus=2)
    document = yaml.safe_load(source.read_text())
    (step,) = document["steps"]
    assert (
        step["operation"] == "gradient" and step["options"]["cores"] == document["max_cores"] == 2
    )
    assert step["options"]["extra"]["geometry_angstrom"][1] == ["H", list(_INITIAL[1])]
    assert "private" not in source.with_name("step1.xyz").read_text()
    assert "0.7415123456789123" in source.with_name("step1.xyz").read_text()
    lab.start.assert_not_called()


def test_profile_review_submission_and_recovery_by_original_id(lab, capsys):
    req = cr.calculation("gradient", lab.molecule, **_SCIENCE, **_STATE)
    plan = cr.plan(req, on="bench", min_cpus=2)
    assert plan.route == "run" and plan.profile == "bench" and plan.cpus_per_job == (2,)
    assert plan.calculation == req == req.plan(provider="bench", cpus=2).calculation
    plan.show()
    assert "gradient pyscf PBE def2-SVP" in capsys.readouterr().out
    lab.start.assert_not_called()
    job = cr.submit(req, provider="bench", cpus=2)
    lab.source.unlink()
    assert job.payload_sha256 == plan.payload_sha256 and job.calculation == req
    assert cr.jobs() == (job,)
    reopened = cr.job(job.id)
    assert reopened == job and reopened.calculation == req
    result = reopened.result(timeout=0)
    assert isinstance(result, cr.CalculationResult)
    assert result.operation == "gradient" and result.provider == "bench" and result.run_id == job.id
    assert result.job == job and result.source_sha256 == req.molecule.source_sha256
    assert result.engine == "pyscf" and result.method == "PBE" and result.basis == "def2-SVP"
    assert result.engine_version == "2.15.1" and result.converged
    assert result.charge == 0 and result.multiplicity == 1 and result.positions_angstrom == _INITIAL
    assert result.gradient_hartree_per_bohr == ((0.03, 0.04, 0.0), (-0.03, -0.04, 0.0))
    assert result.max_gradient_hartree_per_bohr == pytest.approx(0.05)
    assert result.frequencies_cm1 is None and result.normal_modes is None and result.steps is None
    assert job.result() == result
    exported = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    assert "private" not in str(exported) and str(result.folder) not in str(exported)
    assert (
        exported["request"] == req.model_dump(mode="json")
        and exported["fingerprint"] == req.fingerprint
    )
    assert exported["run_id"] == job.id and exported["route"] == "run"
    assert (
        exported["payload_sha256"] == job.payload_sha256
        and exported["result_sha256"] == job.status()["result_sha256"]
    )
    assert exported["data"]["gradient_hartree_per_bohr"][0] == [0.03, 0.04, 0.0]
    assert lab.start.call_count == 1


def test_optimization_into_frequency_preserves_new_geometry_and_state(lab):
    opt = cr.optimize(
        lab.source, **_SCIENCE, **_STATE, max_steps=8, gradient_tolerance=2e-5, timeout=0
    )
    assert (
        opt.steps == 3 and opt.positions_angstrom == _FINAL and opt.molecule.source_sha256 is None
    )
    assert (
        opt.request.molecule.positions_angstrom == _INITIAL
        and opt.source_sha256 == lab.molecule.source_sha256
    )
    assert opt.request.max_steps == 8 and opt.request.gradient_tolerance == 2e-5
    assert opt.max_gradient_hartree_per_bohr == pytest.approx(1e-5)
    assert opt.to_dict()["molecule"]["positions_angstrom"][1] == list(_FINAL[1])
    assert cr.job(opt.run_id).result() == opt
    freq = cr.frequencies(opt.molecule, provider="bench", **_SCIENCE, timeout=0)
    assert freq.positions_angstrom == freq.request.molecule.positions_angstrom == _FINAL
    assert freq.request.molecule == opt.molecule and (freq.charge, freq.multiplicity) == (0, 1)
    assert freq.frequencies_cm1 == (-420.5,) and freq.normal_modes == (_MODE,)
    assert freq.steps is None and freq.run_id != opt.run_id
    assert len(freq.normal_modes[0]) == 2 and all(len(v) == 3 for v in freq.normal_modes[0])
    assert freq.to_dict()["data"]["frequencies_cm1"] == [-420.5]
    assert lab.start.call_count == 2


def test_direct_and_request_helpers_share_the_same_study(lab):
    req = cr.calculation("gradient", lab.molecule, **_SCIENCE)
    a = cr.gradient(lab.molecule, **_SCIENCE, timeout=0)
    b = req.run(timeout=0)
    c = cr.calculate(req, cpus=4, timeout=0)
    assert a.data == b.data == c.data and a.request == b.request == c.request == req
    assert a.job.payload_sha256 == b.job.payload_sha256 == c.job.payload_sha256
    assert len({a.run_id, b.run_id, c.run_id}) == lab.start.call_count == 3
    assert "gradient" in cr.calculation_sdk.capabilities()["pyscf"]


def test_energy_helpers_distinguish_canonical_water_and_custom(lab):
    water = cr.Molecule.from_xyz(workflows.water_inputs()["step1.xyz"], **_STATE)
    req = cr.calculation("energy", water, **_SCIENCE)
    assert req.study() == cr.water_reference()
    assert req.study(cpus=2) != cr.water_reference()
    assert (
        cr.plan_energy(water, **_SCIENCE).payload_sha256 == workflows.slurm_reference()["payload"]
    )
    result = req.run(timeout=0)
    assert result.agrees and result.job.water and result.converged
    custom = cr.energy(lab.molecule, **_SCIENCE, timeout=0)
    assert custom.converged and not custom.job.water
    assert custom.engine_version is None
    assert custom.gradient_hartree_per_bohr is None
    assert custom.max_gradient_hartree_per_bohr is None
    assert custom.frequencies_cm1 is None and custom.normal_modes is None and custom.steps is None
    assert custom.to_dict()["data"] is None
    assert lab.start.call_count == 2


@pytest.mark.parametrize(
    "options",
    [
        {"charge": 1},
        {"multiplicity": 3},
        {"multiplicity": True},
        {"charge": False},
        {"max_steps": 2},
        {"gradient_tolerance": 1e-3},
        {"method": "unknown"},
        {"basis": "/unsafe"},
        {"engine": "missing-engine"},
        {"engine": "orca"},
    ],
)
def test_reject_unsupported_science_and_unrelated_settings(lab, options):
    with pytest.raises(ConfigError):
        cr.calculation("gradient", lab.molecule, **(_SCIENCE | options))
    lab.start.assert_not_called()


def test_invalid_inputs_cannot_create_work(lab):
    with pytest.raises(ValueError, match="one geometry"):
        cr.Molecule.from_xyz(_XYZ * 2, **_STATE)
    with pytest.raises(ValidationError):
        cr.Molecule.model_validate(
            {"symbols": ("H", "H"), "positions_angstrom": ((0.0, 0.0, 0.0),), **_STATE}
        )
    with pytest.raises(ValueError, match="XYZ"):
        cr.Molecule.from_file(lab.source.with_suffix(".txt"), **_STATE)
    with pytest.raises(ConfigError):
        cr.calculation("energy", lab.source, **_SCIENCE)
    with pytest.raises(ConfigError):
        cr.calculation("gradient", lab.source, charge=1, multiplicity=1, **_SCIENCE)
    req = cr.calculation("optimize", lab.molecule, **_SCIENCE)
    for bad in (0, -1, True):
        with pytest.raises(ConfigError):
            req.study(cpus=bad)
        with pytest.raises(ConfigError):
            req.plan(cpus=bad)
    with pytest.raises(ConfigError):
        cr.plan(req, min_cpus=-1)
    with pytest.raises(ConfigError):
        cr.calculation_sdk.plan_calculation(object())
    for bad_timeout in (-1, True, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="timeout"):
            req.run(timeout=bad_timeout)
    lab.start.assert_not_called()
    assert cr.jobs() == ()


def test_result_rejects_changed_recipe_invalid_data_and_races(lab):
    req = cr.calculation("gradient", lab.molecule, **_SCIENCE)
    result = req.run(timeout=0)
    wire_hash = result.result_sha256
    for bad in (replace(result, rows=2), replace(result, energy_hartree=None)):
        with pytest.raises(ConfigError):
            calculation_result.scientific_result(result.job, req, bad, wire_hash)
    with pytest.raises(ConfigError):
        calculation_result.scientific_result(result.job, req, result, "0" * 64)
    with pytest.raises(ConfigError):
        cr.calculation_sdk.verify_study(result.folder, "optimize", request=req)
    cr.calculation_sdk.verify_study(result.folder, "gradient")
    source = result.folder / "input.yaml"
    for invalid in ("x" * 262145, "a: &a 1\nb: *a\n", "steps: []", "{}"):
        source.write_text(invalid)
        with pytest.raises(ConfigError):
            cr.calculation_sdk.verify_study(result.folder, "gradient")
    with pytest.raises(ConfigError, match="checksum"):
        cr.job(result.run_id).result()
    assert lab.start.call_count == 1


def test_interrupted_wait_reports_durable_job_id_without_new_work(lab, monkeypatch):
    req = cr.calculation("gradient", lab.molecule, **_SCIENCE)
    with monkeypatch.context() as m:
        m.setattr(portable.Job, "result", Mock(return_value=object()))
        with pytest.raises(ConfigError, match=r"cr\.job") as error:
            req.run(timeout=0)
    (saved,) = cr.jobs()
    assert saved.id in str(error.value)
    assert cr.job(saved.id).result(timeout=0).operation == "gradient"
    lab.start.assert_called_once()


@pytest.mark.parametrize("operation", ["energy", "gradient", "optimize", "frequencies"])
def test_capability_query_passes_only_science_filter(lab, monkeypatch, operation):
    finder = Mock()
    monkeypatch.setattr(cr.resources, "find", finder)
    req = cr.calculation(operation, lab.molecule, **_SCIENCE)
    assert req.find(provider="campus", cpus=3) is finder.return_value
    finder.assert_called_once_with(
        engine="pyscf", operation=operation, cpus=3, on=None, pool=None, provider="campus"
    )
    lab.start.assert_not_called()


def test_receipt_requires_exact_staged_bytes_and_scientific_identity(lab, monkeypatch):
    req = cr.calculation("gradient", lab.molecule, **_SCIENCE)
    result = req.run(timeout=0)
    folder = result.folder
    check = cr.calculation_sdk.verify_study
    with pytest.raises(ConfigError):
        check(folder, "gradient", request=req, payload_sha256="4" * 64)
    with pytest.raises(ConfigError):
        check(
            folder,
            "gradient",
            request=req.model_copy(update={"method": "HF"}),
            payload_sha256=result.job.payload_sha256,
        )
    with pytest.raises(ConfigError):
        req.model_copy(update={"operation": "unreviewed"}).study()

    def short(fd):
        real = os.fstat(fd)
        return SimpleNamespace(
            st_mode=real.st_mode, st_nlink=real.st_nlink, st_size=real.st_size + 1
        )

    with monkeypatch.context() as m:
        m.setattr(cr.calculation_sdk, "os", SimpleNamespace(fstat=short))
        with pytest.raises(ConfigError):
            check(folder, "gradient")
    source = folder / "input.yaml"
    original = source.read_text()
    doc = yaml.safe_load(original)
    doc["steps"][0]["options"]["extra"]["geometry_angstrom"][1][1][2] = 0.2
    source.write_text(yaml.safe_dump(doc, sort_keys=False))
    with pytest.raises(ConfigError):
        check(folder, "gradient")
    source.write_text(original)
    template = folder / "templates/step1.py"
    template.write_text(template.read_text() + "# changed\n")
    with pytest.raises(ConfigError):
        check(folder, "gradient")
    lab.start.assert_called_once()


def test_geometry_identity_ignores_signed_zero_without_rewriting_source():
    """Equal Cartesian coordinates share a scientific key but retain separate file evidence."""
    original = cr.Molecule.from_xyz(_XYZ, **_STATE)
    alternate = cr.Molecule.from_xyz(_XYZ.replace("H 0 0 0", "H -0.0 0 0", 1), **_STATE)
    assert alternate.positions_angstrom == original.positions_angstrom
    assert alternate.source_sha256 != original.source_sha256
    assert "-0.0" in alternate.to_xyz()
    assert (
        cr.calculation("energy", original, **_SCIENCE).fingerprint
        == cr.calculation("energy", alternate, **_SCIENCE).fingerprint
    )


@pytest.mark.parametrize("field", ["engine", "method", "basis"])
def test_deserialized_request_must_name_the_science(field):
    molecule = cr.Molecule.from_xyz(_XYZ, **_STATE)
    spec = cr.calculation("gradient", molecule, **_SCIENCE).model_dump(mode="json")
    with pytest.raises(ValidationError):
        cr.Calculation.model_validate_json(json.dumps({**spec, field: "  \t"}))


@pytest.mark.parametrize("operation", ["energy", "gradient", "optimize", "frequencies"])
def test_invalid_wait_never_reaches_submission(lab, operation):
    for bad in (True, 10**500):
        with pytest.raises(ValueError, match="timeout"):
            getattr(cr, operation)(lab.molecule, timeout=bad, **_SCIENCE)
    lab.start.assert_not_called()
    assert cr.jobs() == ()


def test_charge_spin_and_file_provenance_survive_round_trips(lab):
    text = _XYZ.replace("private comment", "charge=1 multiplicity=2")
    inputs = (text.encode(), text.replace("\n", "\r\n").encode(), text.encode("utf-8-sig"))
    molecules = [cr.Molecule.from_xyz(body, charge=1, multiplicity=2) for body in inputs]
    assert [mol.source_sha256 for mol in molecules] == [
        hashlib.sha256(b).hexdigest() for b in inputs
    ]
    assert len({cr.calculation("energy", m, **_SCIENCE).fingerprint for m in molecules}) == 1
    for mol in molecules:
        restored = cr.Molecule.model_validate_json(mol.model_dump_json())
        assert restored == mol
        copy = cr.Molecule.from_xyz(restored.to_xyz(), charge=1, multiplicity=2)
        assert copy.positions_angstrom == _INITIAL
        assert (copy.charge, copy.multiplicity) == (1, 2)
        with pytest.raises(ConfigError, match="conflicts"):
            cr.calculation("energy", mol, charge=0, multiplicity=1, **_SCIENCE)
    with pytest.raises(ValueError):
        cr.Molecule.from_xyz(_XYZ, charge=1, multiplicity=1)
    lab.start.assert_not_called()


def test_request_json_preserves_operation_and_optimization_limits(lab):
    keys = set()
    for op in ("energy", "gradient", "optimize", "frequencies"):
        req = cr.calculation(op, lab.molecule, **_SCIENCE)
        data = req.model_dump(mode="json")
        assert cr.Calculation.model_validate_json(json.dumps(data)) == req
        keys.add(req.fingerprint)
        if op != "optimize":
            for extra in ({"max_steps": 2}, {"gradient_tolerance": 1e-5}):
                with pytest.raises(ValidationError, match="Only optimization"):
                    cr.Calculation.model_validate_json(json.dumps(data | extra))
    assert len(keys) == 4
    for limit in (1, 10000):
        opt = cr.calculation(
            "optimize", lab.molecule, max_steps=limit, gradient_tolerance=1e-5, **_SCIENCE
        )
        assert cr.Calculation.model_validate_json(opt.model_dump_json()) == opt
        assert opt.fingerprint not in keys
    for limit in (0, 10001):
        with pytest.raises(ConfigError):
            cr.calculation("optimize", lab.molecule, max_steps=limit, **_SCIENCE)
    req = cr.calculation("gradient", lab.molecule, **_SCIENCE)
    studies = [req.study(cpus=n) for n in (1, 4)]
    assert [yaml.safe_load(f.read_text())["max_cores"] for f in studies] == [1, 4]
    assert len({f.with_name("step1.xyz").read_bytes() for f in studies}) == 1
    lab.start.assert_not_called()
