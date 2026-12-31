"""An actual SDK check in the quantum matrix plus fail-closed checks for minimal installs."""

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from chemrefine.engines.qiskit import api, qualification
from chemrefine.engines.qiskit.engine import QiskitEngine
from chemrefine.errors import ConfigError


def test_exact_benchmark_pins_the_integrals_and_dispatches_local_solver(monkeypatch):
    file = Path(__file__).parent / "data/engines/qiskit/h2_integrals.json"
    assert (
        hashlib.sha256(file.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        == qualification.FIXTURE
    )
    assert set(QiskitEngine.backend_probes()) >= {"qiskit-runtime", "qiskit"}
    solvers = []

    def solve(prepared, options):
        assert prepared.num_alpha == prepared.num_beta == 1 and options["cores"] == 1
        solvers.append(options["mapper"])
        return SimpleNamespace(energy_hartree=-1.137)

    monkeypatch.setattr(api, "prepare_problem", lambda x: x)
    monkeypatch.setattr(api, "solve_exact", solve)
    assert len(qualification.measure()) == 3
    assert set(solvers) == {"bravyi_kitaev", "jordan_wigner", "parity"}
    monkeypatch.setattr(qualification, "FIXTURE", "0" * 64)
    with pytest.raises(ConfigError, match="archive changed"):
        qualification.measure()


def test_three_encodings_match_the_independent_classical_fci():
    pytest.importorskip("qiskit_nature")
    pytest.importorskip("qiskit_algorithms")
    values = qualification.measure()
    assert values.keys() == qualification.REFERENCE.keys()
    for value in values.values():
        assert value == pytest.approx(-1.137306035753399, abs=1e-8)
