"""Fermion-to-qubit mapper factories and prepared-problem mapping."""

from __future__ import annotations

import logging
from typing import Any

from pydantic import BaseModel, ConfigDict

from chemrefine.engines.qiskit.components.tapering import Z2TaperingOptions
from chemrefine.engines.qiskit.context import ElectronicStructureContext
from chemrefine.engines.qiskit.options import ComponentSelection
from chemrefine.engines.qiskit.problem import PreparedProblem
from chemrefine.engines.qiskit.registry import MAPPERS, NoComponentOptions

logger = logging.getLogger(__name__)


class ParityMapperOptions(BaseModel):
    """Options controlling ParityMapper's optional two-qubit reduction."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    two_qubit_reduction: bool = True


@MAPPERS.register("jordan_wigner", NoComponentOptions)
def build_jordan_wigner_mapper(*, options: BaseModel, problem: Any) -> object:
    """Build the occupation-preserving Jordan-Wigner mapper."""
    del options, problem
    from qiskit_nature.second_q.mappers import JordanWignerMapper

    return JordanWignerMapper()


@MAPPERS.register("bravyi_kitaev", NoComponentOptions)
def build_bravyi_kitaev_mapper(*, options: BaseModel, problem: Any) -> object:
    """Build Bravyi-Kitaev mapping without imposing a symmetry reduction."""
    del options, problem
    from qiskit_nature.second_q.mappers import BravyiKitaevMapper

    return BravyiKitaevMapper()


@MAPPERS.register("parity", ParityMapperOptions)
def build_parity_mapper(*, options: ParityMapperOptions, problem: Any) -> object:
    """Build a parity mapper, optionally reducing two qubits by particle parity."""
    from qiskit_nature.second_q.mappers import ParityMapper

    num_particles = problem.num_particles if options.two_qubit_reduction else None
    return ParityMapper(num_particles=num_particles)


@MAPPERS.register(
    "z2_tapered",
    Z2TaperingOptions,
    capabilities=frozenset({"reference_aware"}),
    status="experimental",
    supported_domains=(
        "reference-compatible molecular Pauli symmetries",
        "automatic Clifford reference or explicitly verified general reference",
    ),
)
def build_z2_tapered_mapper(
    *,
    options: Z2TaperingOptions,
    problem: Any,
    reference_selection: Any = None,
    prepared: Any = None,
) -> object:
    """Taper only symmetries with verified eigenvalues in the actual selected reference."""
    from chemrefine.engines.qiskit.components.tapering import build_reference_tapered_mapper

    return build_reference_tapered_mapper(
        problem, options=options, reference_selection=reference_selection, prepared=prepared
    )


def map_problem(
    prepared: PreparedProblem,
    mapper: ComponentSelection | str = "jordan_wigner",
    *,
    initial_state: ComponentSelection | str | None = None,
) -> ElectronicStructureContext:
    """Expose both Hamiltonians and the before/after qubit counts for one mapping.

    The initial register has one qubit per active spin orbital. The mapped
    register may be smaller (for example, parity's particle-aware reduction).
    Reference-aware factories receive the selected initial-state component before
    symmetry reduction. Other mapper factories retain their original contract.
    """
    selection = ComponentSelection.named(mapper) if isinstance(mapper, str) else mapper
    if "reference_aware" in MAPPERS.spec(selection.name).capabilities:
        implementation = MAPPERS.build(
            selection,
            problem=prepared.problem,
            reference_selection=initial_state,
            prepared=prepared,
        )
    else:
        implementation = MAPPERS.build(selection, problem=prepared.problem)
    hamiltonian = implementation.map(prepared.fermionic_hamiltonian).simplify()
    qubits = int(hamiltonian.num_qubits)
    mapping_metadata = {
        "name": selection.name,
        "options": MAPPERS.options_for(selection).model_dump(mode="json"),
        "num_qubits_before_reduction": prepared.num_spin_orbitals,
        "num_qubits_after_reduction": qubits,
        "symmetry_tapering": getattr(
            getattr(implementation, "chemrefine_tapering", None), "metadata", None
        ),
    }
    logger.info(
        "Qiskit mapper %s: %d qubits, %d Pauli terms", selection.name, qubits, len(hamiltonian)
    )
    return ElectronicStructureContext(
        problem=prepared.problem,
        mapper=implementation,
        qubit_hamiltonian=hamiltonian,
        num_spatial_orbitals=prepared.num_spatial_orbitals,
        num_particles=prepared.num_particles,
        num_qubits=qubits,
        multiplicity=prepared.multiplicity,
        fermionic_hamiltonian=prepared.fermionic_hamiltonian,
        num_qubits_before_reduction=prepared.num_spin_orbitals,
        num_pauli_terms=len(hamiltonian),
        mapping_metadata=mapping_metadata,
        active_space_metadata={
            "original_num_spatial_orbitals": prepared.original_num_spatial_orbitals,
            "active_orbitals": list(prepared.active_orbitals),
            "num_particles": list(prepared.num_particles),
            "energy_offsets": prepared.energy_offsets,
            "transformations": prepared.metadata.get("transformations", []),
        },
        provenance={**prepared.provenance, "problem_metadata": prepared.metadata},
    )
