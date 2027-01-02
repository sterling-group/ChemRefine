"""Born-Oppenheimer forces for the isolated desktop integrator."""

from __future__ import annotations

import importlib
import math
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray

KIND = "ab_initio"
Array = NDArray[np.float64]
Row = dict[str, Any]
# Identical to chemrefine.quantities. The isolated environment need not contain the host.
_EV = 27.211386245988
_BOHR = 0.529177210903


def command() -> tuple[str, ...]:
    """Resolve only the registered, existing CPU environment on the host."""
    from chemrefine.engines.pyscf import orbital

    return orbital.launcher(), __file__


def prepare(spec: Row, run: bool) -> tuple[Row, Callable[[Array], tuple[float, Array]]]:
    """Validate molecular basis and electron state without any SCF until execution."""
    backend = importlib.import_module("pyscf")
    backend.lib.num_threads(2)
    mol = backend.gto.M(
        atom=list(zip(spec["symbols"], spec["positions"], strict=True)),
        unit="Angstrom",
        basis=spec["basis"],
        charge=spec["charge"],
        spin=spec["multiplicity"] - 1,
        max_memory=1200,
        verbose=0,
    )
    if mol.nelectron <= 0 or mol.nao_nr() > 170:
        raise ValueError("Check electron count or use a smaller basis.")
    reference = "UHF" if mol.spin else "RHF"

    def evaluate(x: Array) -> tuple[float, Array]:
        """Use a fresh wavefunction at each geometry, including each window's origin."""
        if not run:
            raise ValueError("Review only.")
        current = mol.set_geom_(x, unit="Angstrom", inplace=False)
        mf = backend.scf.UHF(current) if current.spin else backend.scf.RHF(current)
        mf.chkfile = None
        mf.conv_tol = 1.0e-10
        mf.max_cycle = 80
        energy = float(mf.kernel())
        target = current.spin * (current.spin + 2) / 4
        if not mf.converged or not math.isclose(mf.spin_square()[0], target, abs_tol=0.1):
            raise ArithmeticError("A state failed the convergence or spin check.")
        grad = np.array(mf.nuc_grad_method().kernel(), dtype=float)
        return energy * _EV, -grad * (_EV / _BOHR)

    return {
        "engine": f"PySCF {reference} / {spec['basis']}",
        "engine_version": backend.__version__,
        "orbitals": int(mol.nao_nr()),
        "scf_tolerance": 1e-10,
    }, evaluate
