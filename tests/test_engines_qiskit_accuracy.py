"""Offline numerical checks for selected molecular roots, independent of solver status."""

from __future__ import annotations

import numpy as np
import pytest

from chemrefine.engines.qiskit.options import QiskitOptions
from chemrefine.engines.qiskit.problem import prepare_pyscf_problem
from chemrefine.engines.qiskit.workflow import run_problem


@pytest.mark.filterwarnings("ignore::DeprecationWarning:qiskit")
@pytest.mark.integration
@pytest.mark.parametrize("distance", [0.50, 0.735, 1.80, 2.50])
def test_h2_roots_against_independent_full_ci(tmp_path, distance):
    """Match the one-alpha, one-beta sector across compressed, equilibrium and stretched H₂."""
    pytest.importorskip("qiskit_nature")
    pytest.importorskip("qiskit_algorithms")
    pytest.importorskip("pyscf")
    from pyscf import fci, gto, lib, scf

    geometry = tmp_path / "h2.xyz"
    geometry.write_text(f"2\nH2\nH 0 0 0\nH 0 0 {distance}\n")
    with lib.with_omp_threads(1):
        molecule = gto.M(
            atom=[("H", (0, 0, 0)), ("H", (0, 0, distance))],
            unit="Angstrom",
            basis="sto-3g",
            verbose=0,
        )
        rhf = scf.RHF(molecule).run(conv_tol=1e-12)
        reference = fci.FCI(rhf)
        roots, _ = reference.kernel(nroots=4)
        assert rhf.converged and np.all(reference.converged)
        problem = prepare_pyscf_problem(
            geometry, charge=0, multiplicity=1, options=QiskitOptions(basis="sto-3g", cores=1)
        )
        exact = run_problem(problem, options={"algorithm": "exact"})
        controls = {
            "estimator": "statevector",
            "optimizer": {"name": "slsqp", "options": {"maxiter": 300, "ftol": 1e-12}},
        }
        vqe = run_problem(
            problem,
            options={
                **controls,
                "algorithm": "vqe",
                "ansatz": "uccsd",
                "mapper": {"name": "parity", "options": {"two_qubit_reduction": True}},
            },
        )
        spectrum = run_problem(
            problem,
            options={
                **controls,
                "algorithm": {"name": "qeom", "options": {"target_root": 1}},
                "ansatz": "uccsd",
            },
        )
    assert exact.total_energy_hartree == pytest.approx(roots[0], rel=0, abs=1e-8)
    assert vqe.total_energy_hartree == pytest.approx(roots[0], rel=0, abs=1e-6)
    assert spectrum.target_root == 1
    assert spectrum.total_energy_hartree == pytest.approx(roots[1], rel=0, abs=1e-6)
    np.testing.assert_allclose(spectrum.root_total_energies_hartree, roots, rtol=0, atol=1e-6)
