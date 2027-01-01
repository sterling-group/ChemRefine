"""Per-geometry checkpoints for evolution and integral-based cost models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from chemrefine.engines.qiskit.artifacts.circuit_io import load_logical_circuit
from chemrefine.engines.qiskit.integrals import (
    ElectronicStructureData,
    MolecularMetadata,
    fermionic_integrals,
)
from chemrefine.engines.qiskit.problem import PreparedProblem
from chemrefine.errors import ConfigError


def active_integrals(
    prepared: PreparedProblem, xyz_path: Path, charge: int
) -> ElectronicStructureData:
    """Export exactly the transformed real shared-orbital Hamiltonian, including its offsets."""
    from chemrefine.io import read_xyz_frames

    data = fermionic_integrals(prepared)
    frames = read_xyz_frames(xyz_path)
    if len(frames) != 1:
        raise ConfigError("an active integral checkpoint requires exactly one XYZ geometry")
    atoms = frames[0]
    molecule = MolecularMetadata(
        tuple(atoms.get_chemical_symbols()), tuple(map(tuple, atoms.positions.tolist())), charge
    )
    alpha, beta = data.occupations
    offsets = dict(prepared.energy_offsets)
    return ElectronicStructureData(
        *data.nelec,
        data.norb,
        data.h1,
        data.h2,
        orbital_occupations=np.isin(np.arange(data.norb), alpha).astype(float),
        orbital_occupations_beta=np.isin(np.arange(data.norb), beta).astype(float),
        nuclear_repulsion_energy=offsets.pop("nuclear_repulsion_energy", None),
        energy_offsets=offsets,
        multiplicity=data.multiplicity,
        molecular_metadata=molecule,
        metadata={
            "active_orbitals": prepared.active_orbitals,
            "transformations": prepared.metadata.get("transformations", []),
        },
        provenance=prepared.provenance,
    )


def read_parameterized_circuit(path: Path, *, max_bytes: int) -> Any:
    """Read raw QPY or restore a VQE ansatz, checking the binding order in the worker."""
    from chemrefine.engines.qiskit.artifacts.circuit_io import read_circuit

    try:
        with path.open("rb") as stream:
            raw = stream.read(6) == b"QISKIT"
    except OSError as exc:
        raise ConfigError(f"cannot load circuit {path}: {exc}") from exc
    if raw:
        return read_circuit(path, max_bytes=max_bytes)
    circuit, _ = load_logical_circuit(path, max_bytes=max_bytes, parameterized=True)
    return circuit
