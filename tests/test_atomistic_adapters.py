"""Bounded adapter contracts with no downloads, checkpoint deserialization or solver use."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from chemrefine import quantities
from chemrefine.engines import _provision
from chemrefine.engines.mlip import atomistic as neural
from chemrefine.engines.pyscf import atomistic as hf
from chemrefine.engines.pyscf import orbital
from chemrefine.errors import ConfigError
from chemrefine.gui import atomistic as md
from chemrefine.gui import atomistic_worker as worker
from chemrefine.gui import electronic_jobs

_H2 = "2\nMolecule\nH 0 0 0\nH 0.74 0 0\n"


def test_ab_initio_command_is_bound_to_registered_launcher(monkeypatch):
    launches = []
    monkeypatch.setattr(orbital, "launcher", lambda: "/trusted/interpreter")

    def review(command, raw, version, activity):
        assert version is None
        launches.append(command)
        return {"engine_version": "example"}

    monkeypatch.setattr(electronic_jobs, "_worker", review)
    spec, source = md.prepare(md.Plan(method="ab_initio", xyz=_H2, steps=2))
    session = md.Session()
    session.review(spec, "key", source)
    session.close()
    assert launches == [("/trusted/interpreter", "-I", "-B", worker.__file__, hf.__file__)]


def test_review_does_not_solve_and_forces_are_negative_gradient(monkeypatch):
    spec, _ = md.prepare(md.Plan(method="ab_initio", xyz=_H2, steps=2))
    xyz = np.array(spec["positions"])
    molecule = SimpleNamespace(nelectron=2, spin=0, nao_nr=lambda: 2)
    molecule.set_geom_ = lambda x, **options: molecule
    state = SimpleNamespace(
        converged=True,
        kernel=lambda: -1.2,
        spin_square=lambda: (0, 1),
        nuc_grad_method=lambda: SimpleNamespace(
            kernel=lambda: np.array([[1.0, 0, 0], [-1.0, 0, 0]])
        ),
    )
    fake = SimpleNamespace(
        lib=SimpleNamespace(num_threads=lambda _: None),
        gto=SimpleNamespace(M=lambda **kwargs: molecule),
        __version__="test",
    )
    monkeypatch.setattr(hf, "importlib", SimpleNamespace(import_module=lambda _: fake))
    info, review = hf.prepare(spec, False)
    assert info["orbitals"] == 2
    with pytest.raises(ValueError, match="Review"):
        review(xyz)
    assert worker.calculate(spec, None, print, hf)["engine"] == info["engine"]
    fake.scf = SimpleNamespace(RHF=lambda _: state, UHF=lambda _: state)
    _, evaluate = hf.prepare(spec, True)
    energy, force = evaluate(xyz)
    assert energy == pytest.approx(-1.2 * quantities.HARTREE_TO_EV)
    assert force[0, 0] == pytest.approx(-quantities.HARTREE_PER_BOHR_TO_EV_PER_A)
    molecule.spin = 2
    with pytest.raises(ArithmeticError, match="spin"):
        evaluate(xyz)
    state.spin_square = lambda: (np.nan, 1)
    with pytest.raises(ArithmeticError, match="spin"):
        evaluate(xyz)
    molecule.nao_nr = lambda: 171
    with pytest.raises(ValueError, match="basis"):
        hf.prepare(spec, True)


def test_offline_neural_adapter_checks_trust_before_loading(tmp_path, monkeypatch):
    spec, _ = md.prepare(md.Plan(method="neural", xyz=_H2))
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.chdir(scratch)
    model = tmp_path / "checkpoint.model"
    content = b"Test fixture, no serialized model."
    sha = hashlib.sha256(content).hexdigest()
    monkeypatch.setenv("CHEMREFINE_ATOMISTIC_MODEL", str(model))
    monkeypatch.setenv("CHEMREFINE_ATOMISTIC_SHA256", sha)
    with pytest.raises(ConfigError):
        neural.command()
    model.write_bytes(b"")
    monkeypatch.setattr(_provision, "require_backend", lambda requirement: None)
    monkeypatch.setattr(_provision, "resolve_launcher", lambda requirement: "/trusted/local")
    exe, path, *args = neural.command()
    assert exe == "/trusted/local" and path == neural.__file__
    monkeypatch.setattr(sys, "argv", [worker.__file__, path, *args])
    with pytest.raises(ValueError, match="size"):
        neural.prepare(spec, True)
    model.write_bytes(b"Changed bytes")
    with pytest.raises(ValueError, match="changed"):
        neural.prepare(spec, True)
    model.write_bytes(content)
    read = []

    class Calculator:
        def __init__(self, *, model_paths, device):
            path = Path(model_paths)
            assert path.parent == scratch and path.read_bytes() == content
            read.append(device)

        def get_potential_energy(self, atoms):
            return 1.5

        def get_forces(self, atoms):
            return np.array([[3.0, 0.0, 0.0], [-3.0, 0.0, 0.0]])

    monkeypatch.setattr(
        neural, "importlib", SimpleNamespace(metadata=SimpleNamespace(version=lambda _: "test"))
    )
    monkeypatch.setitem(sys.modules, "mace.calculators", SimpleNamespace(MACECalculator=Calculator))
    info, _ = neural.prepare(spec, False)
    assert info["model_sha256"] == sha and not read
    _, evaluate = neural.prepare(spec, True)
    energy, force = evaluate(np.array(spec["positions"]))
    assert energy == 1.5 and force[0, 0] == 3 and read == ["cpu"]
