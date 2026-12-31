"""Small qEOM coefficients must survive V2 observable coercion."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from chemrefine.engines.qiskit.context import SolverComponents
from chemrefine.engines.qiskit.solvers.spectral_math import ExpectationSession
from chemrefine.engines.qiskit.workflow import run_job

pytest.importorskip("qiskit")
from qiskit import QuantumCircuit
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp


def test_small_hermitian_parts_keep_their_amplitude_and_budget():
    """An entire part can be tiny, or just one term in a mostly large observable."""
    session = ExpectationSession(
        None, SolverComponents(estimator=StatevectorEstimator()), QuantumCircuit(1), 2, 3
    )
    operator = SparsePauliOp.from_list([("Z", 1.3e-10 - 3e-12j), ("X", 1j)])
    assert session.mapped(operator) == pytest.approx(1.3e-10 - 3e-12j, rel=0, abs=1e-22)
    assert session.mapped(SparsePauliOp("Z", 1e-13)) == 0
    assert session.measurements == 2


@pytest.mark.filterwarnings("ignore:.*:scipy.sparse.SparseEfficiencyWarning")
@pytest.mark.filterwarnings("ignore:.*:DeprecationWarning:qiskit.*")
def test_complex_qeom_tutorial_with_stored_h2_integrals():
    """Validate all physical H2 roots and the triplet sector with the example's controls."""
    pytest.importorskip("qiskit_nature")
    pytest.importorskip("qiskit_algorithms")
    root = Path(__file__).resolve().parents[1] / "examples/tutorials/qiskit_sp"
    options = yaml.safe_load((root / "qeom.yaml").read_text())["steps"][0]["options"]
    options["integral_source"] = {"bundle_path": str(root / "h2_mo.json")}
    assert options["estimator"]["name"] == "statevector"
    result = run_job(root / "h2.xyz", charge=0, multiplicity=1, options=options)
    np.testing.assert_allclose(
        result.root_total_energies_hartree,
        [-1.1373060358, -0.5246155554, -0.1627531558, 0.4950577416],
        rtol=0,
        atol=1e-6,
    )
    solver = result.metadata["solver"]
    assert solver["root_sectors"][1]["AngularMomentum"] == pytest.approx(2, abs=1e-6)
    assert solver["reconstructed_root_hamiltonian_residuals"] is not None
