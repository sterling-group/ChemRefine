"""Public energy API with real portable staging and synthetic worker records."""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import replace
from unittest.mock import Mock

import pytest
import yaml

import chemrefine as cr
from chemrefine import compute, energy_provider, portable, remote_worker, workflows
from chemrefine import remote_wire as wire
from chemrefine._portable_result import Result, single_point_convergence
from chemrefine.errors import ConfigError

REQUEST = {"engine": "pyscf", "method": "PBE", "basis": "def2-SVP", "charge": 0, "multiplicity": 1}
H2 = "2\nprivate notebook title\nH 0 0 0\nH 0 0 0.7414123456789\n"


@pytest.fixture
def molecule(tmp_path, monkeypatch):
    for area in ("CONFIG", "DATA", "STATE"):
        monkeypatch.setenv("XDG_" + area + "_HOME", str(tmp_path / area))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(
        compute, "_here", lambda: compute.Target(name="here", kind="local", max_cores=8)
    )
    monkeypatch.setattr(portable, "preflight_backends", Mock())
    monkeypatch.setattr(portable, "_local_runtime", Mock())
    monkeypatch.setattr(subprocess, "Popen", Mock(side_effect=AssertionError("unexpected process")))
    path = tmp_path / "water.xyz"
    path.write_text(workflows.water_inputs()["step1.xyz"])
    return path


def test_water_reference_requires_exact_science(molecule):
    molecule.write_text(
        molecule.read_text().replace("water", "other comment").replace("0.117300000", "0.1173")
    )
    approved = cr.plan_energy(molecule, **REQUEST)
    assert approved.payload_sha256 == workflows.slurm_reference()["payload"]
    assert approved.source == cr.water_reference().parent and approved.cpus_per_job == (4,)
    for change in (
        {"method": "PBE0"},
        {"basis": "def2-tzvp"},
        {"charge": 1, "multiplicity": 2},
        {"cpus": 2},
    ):
        other = cr.plan_energy(molecule, **(REQUEST | change))
        assert other.payload_sha256 != approved.payload_sha256 and other.source != approved.source
    molecule.write_text(molecule.read_text().replace("0.1173", "0.117300000001"))
    assert cr.plan_energy(molecule, **REQUEST).payload_sha256 != approved.payload_sha256
    assert not cr.jobs()


def test_precise_geometry_and_private_study(molecule):
    molecule.write_text(H2)
    (molecule.parent / "private.txt").write_text("unrelated")
    req = REQUEST | {"method": "HF", "cpus": 2}
    plan = cr.plan_energy(molecule, **req)
    assert plan.cpus_per_job == (2,) and plan.route == "run" and plan.profile == "here"
    assert plan.files == (
        "input.yaml",
        "step1.xyz",
        "templates/cpu.slurm.header",
        "templates/step1.py",
    )
    data = (plan.source / "input.yaml").read_text()
    (step,) = yaml.safe_load(data)["steps"]
    assert step["operation"] == "sp" and step["options"]["method"] == "hf"
    assert step["options"]["extra"]["geometry_angstrom"] == [
        ["H", [0, 0, 0]],
        ["H", [0, 0, 0.7414123456789]],
    ]
    seed = plan.source / "step1.xyz"
    assert "private" not in data + seed.read_text()
    assert "0.7414123456789" in seed.read_text()
    assert cr.plan_energy(molecule, **req).payload_sha256 == plan.payload_sha256
    molecule.unlink()
    seed.write_text(H2.replace("741", "740"))
    with pytest.raises(ConfigError, match="changed"):
        plan.submit()
    assert not cr.jobs()


@pytest.mark.parametrize(
    "change",
    [
        {"charge": True},
        {"multiplicity": 0},
        {"multiplicity": 2},
        {"cpus": False},
        {"cpus": -1},
        {"method": "user-code"},
        {"basis": "/tmp/bad"},
        {"engine": "orca"},
        {"engine": None},
    ],
)
def test_invalid_science_fails_before_selection(molecule, change, monkeypatch):
    monkeypatch.setattr(
        energy_provider, "select", Mock(side_effect=AssertionError("unexpected selection"))
    )
    with pytest.raises(ConfigError):
        cr.energy(molecule, **(REQUEST | change))
    assert not cr.jobs()


@pytest.mark.parametrize(
    "data",
    [
        "",
        H2 + H2,
        H2.replace("7414123456789", "0"),
        H2.replace("0.7414123456789", "nan"),
        H2.replace("private notebook title", "charge=1"),
        H2.replace("private notebook title", "units=bohr"),
        "1\n\nXe 0 0 0\n",
    ],
)
def test_invalid_or_unsupported_geometries(molecule, data):
    molecule.write_text(data)
    with pytest.raises(ConfigError):
        cr.plan_energy(molecule, **REQUEST)
    assert not cr.jobs()


def test_invalid_path_or_timeout(molecule):
    for value in (
        None,
        molecule.parent,
        molecule.with_suffix(".xyz2"),
        molecule.parent / "missing.xyz",
    ):
        with pytest.raises(ConfigError):
            cr.energy(value, **REQUEST)
    for timeout in (-1, True, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="timeout"):
            cr.energy(molecule, **REQUEST, timeout=timeout)
    assert not cr.jobs()


def _finish(ticket, stream):
    root = wire.directory("worker", ticket.run_id, create=True)
    wire.unpack(stream, root / "work", ticket.payload)
    wire.save(root / "ticket.json", ticket)
    (root / "active").touch(mode=0o600)
    work = root / "work" / "000000"
    (work / "status").write_text("0\n")
    (work / "success").touch()
    out = work / "outputs" / "step1" / "0"
    out.mkdir(parents=True)
    water = ticket.payload == workflows.slurm_reference()["payload"]
    value = -76.27200096169332 if water else -1.1
    (work / "outputs" / "steps.csv").write_text(
        f"Step,Energy type,Energy (Hartree)\n1,electronic,{value}\n"
    )
    if water:
        (out / "step1_0.runlog").write_text(f"converged SCF energy = {value}\n")
    else:
        (out / "step1_0.result.json").write_text(
            json.dumps({"energy_hartree": value, "converged": True})
        )
    wire.save(
        root / "finished.json",
        wire.Receipt(ticket=ticket, state="complete", checksum=wire.pack(root / "work")),
    )


@pytest.mark.parametrize("water", [True, False])
def test_single_dispatch_and_provenance(molecule, monkeypatch, water):
    if not water:
        molecule.write_text(H2)
    start = Mock(side_effect=_finish)
    monkeypatch.setattr(remote_worker, "start", start)
    result = cr.energy(molecule, **REQUEST, timeout=0)
    start.assert_called_once()
    assert result.job == cr.job(result.run_id) and result.provider == "here"
    assert result.engine == "pyscf" and result.method == "PBE" and result.basis == "def2-SVP"
    assert (result.charge, result.multiplicity) == (0, 1)
    assert result.source_sha256 == hashlib.sha256(molecule.read_bytes()).hexdigest()
    assert result.converged is True and result.agrees is (True if water else None)
    assert result.energy_hartree == result.job.result(timeout=0).energy_hartree
    assert result.job.water is water
    assert len(cr.jobs()) == 1


def test_interruption_and_no_automatic_resubmission(molecule, monkeypatch):
    monkeypatch.setattr(remote_worker, "start", _finish)
    for effect in (ConfigError("interrupted"), Result(molecule.parent, 2, None)):
        with monkeypatch.context() as m:
            m.setattr(
                portable.Job,
                "result",
                Mock(side_effect=effect)
                if isinstance(effect, Exception)
                else Mock(return_value=effect),
            )
            with pytest.raises(ConfigError, match=r"cr\.job") as error:
                cr.energy(molecule, **REQUEST)
            assert cr.jobs()[0].id in str(error.value)
    assert len(cr.jobs()) == 2


def test_evidence_checks_and_minimal_release(tmp_path):
    v = Result(tmp_path, 1, -1.0)
    for unverified in (v, replace(v, converged=True, agrees=False)):
        with pytest.raises(ConfigError):
            single_point_convergence(unverified, water=True, provider=True)
    out = tmp_path / "outputs"
    out.mkdir()
    table = out / "steps.csv"
    header = "Step,Energy type,Energy (Hartree)\n"
    for row in ("1,gibbs,-1", "2,electronic,-1", "1,electronic,-2"):
        table.write_text(header + row + "\n")
        with pytest.raises(ConfigError):
            single_point_convergence(v, water=False, provider=True)
    table.write_text(header + "1,electronic,-1\n")
    assert single_point_convergence(v, water=False, provider=True) is None
    with pytest.raises(ConfigError):
        single_point_convergence(v, water=False, provider=False)
    folder = out / "step1" / "0"
    folder.mkdir(parents=True)
    for energy, verdict in ((-1.0, False), (-1.1, True), (-1, 1)):
        (folder / "step1_0.result.json").write_text(
            json.dumps({"energy_hartree": energy, "converged": verdict})
        )
        with pytest.raises(ConfigError):
            single_point_convergence(v, water=False, provider=False)
