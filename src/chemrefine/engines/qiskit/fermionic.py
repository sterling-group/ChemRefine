"""Compatibility imports for fermionic integral conversion."""

from typing import Any

from chemrefine.engines.qiskit import integrals
from chemrefine.engines.qiskit.integrals import (
    FermionicIntegrals,
    fermionic_integrals,
    to_fermion_operator,
    to_ffsim_hamiltonian,
)
from chemrefine.engines.qiskit.problem import PreparedProblem

__all__ = [
    "FermionicIntegrals",
    "PreparedProblem",
    "fermionic_integrals",
    "to_fermion_operator",
    "to_ffsim_hamiltonian",
]


def __getattr__(name: str) -> Any:
    """Forward older integral helpers to their implementation."""
    return getattr(integrals, name)
