"""Public preparation and solving interfaces for callers supplying chemistry data."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from chemrefine.engines.qiskit.artifacts.circuit_io import (
    BoundCircuit,
    CircuitDescription,
    bound_circuit,
    load_circuit,
    save_circuit,
)
from chemrefine.engines.qiskit.artifacts.state_io import load_states, save_states
from chemrefine.engines.qiskit.components.encodings import (
    FermionicEncoding,
    LocalEncodingOptions,
    build_local_encoding,
    validate_encoding,
)
from chemrefine.engines.qiskit.components.mappers import map_problem
from chemrefine.engines.qiskit.components.runtime import build_runtime_resource
from chemrefine.engines.qiskit.components.runtime_options import (
    RuntimeEstimatorOptions,
    RuntimeSamplerOptions,
)
from chemrefine.engines.qiskit.components.sampling import (
    SampleBatch,
    SamplingSession,
    sample_circuit,
)
from chemrefine.engines.qiskit.components.tapering import (
    TaperingTransform,
    Z2TaperingOptions,
    build_tapering_transform,
)
from chemrefine.engines.qiskit.context import Excitation, OperatorPool
from chemrefine.engines.qiskit.experiments.cutting import (
    CuttingOptions,
    CuttingPlan,
    CuttingResult,
    WireCut,
    collect_cutting_samples,
    execute_cutting,
    plan_cutting,
    reconstruct_cutting_records,
)
from chemrefine.engines.qiskit.experiments.double_factorized import (
    DoubleFactorizedEvolution,
    DoubleFactorizedIntegratorOptions,
    DoubleFactorizedOptions,
    build_double_factorized_evolution,
    simulate_double_factorized_evolution,
)
from chemrefine.engines.qiskit.experiments.dynamics import (
    VariationalDynamicsOptions,
    VariationalDynamicsResult,
    variational_dynamics,
)
from chemrefine.engines.qiskit.experiments.factorized_resources import (
    FactorizedResourceOptions,
    THCFactors,
    estimate_factorized_resources,
    load_thc_factors,
    save_thc_factors,
)
from chemrefine.engines.qiskit.experiments.flow import (
    commuting_evolution,
    partition_flow_edges,
    vc_flow_diagonalizer,
)
from chemrefine.engines.qiskit.experiments.lattice import (
    FermionicLatticeModel,
    LatticeCircuit,
    LatticeDynamicsOptions,
    LatticeDynamicsResult,
    LatticeEdge,
    LatticeIntegratorOptions,
    build_lattice_dynamics,
    chain_lattice,
    lattice_encoding_qubits,
    simulate_lattice_dynamics,
    square_lattice,
)
from chemrefine.engines.qiskit.experiments.measurement import (
    MeasurementOptions,
    measure_observable,
    measurement_groups,
)
from chemrefine.engines.qiskit.experiments.rdm_reconstruction import (
    RDMReconstructionOptions,
    RDMReconstructionResult,
    dqg_matrices,
    rdm_constraint_diagnostics,
    reconstruct_rdms,
)
from chemrefine.engines.qiskit.experiments.resources import (
    MagicFactory,
    PauliResourceOptions,
    QPEBudget,
    SurfaceCodeOptions,
    WalkOracleCost,
    estimate_pauli_resources,
    estimate_surface_code,
    qpe_queries,
)
from chemrefine.engines.qiskit.experiments.shadows import (
    FermionicShadowOptions,
    ShadowResult,
    ShadowSetting,
    collect_fermionic_shadows,
    estimate_fermionic_shadows,
    majorana_shadow_snapshot,
    orbital_shadow_snapshot,
    random_shadow_settings,
    rdm_expectation,
    shadow_circuit,
)
from chemrefine.engines.qiskit.experiments.spacetime import (
    CheckedCircuit,
    SpacetimeOptions,
    SpacetimeResult,
    build_spacetime_circuit,
    collect_spacetime_counts,
    postselect_spacetime_counts,
)
from chemrefine.engines.qiskit.integrals import (
    ElectronicStructureData,
    MolecularMetadata,
    load_integrals,
    save_integrals,
)
from chemrefine.engines.qiskit.options import (
    ActiveSpaceOptions,
    CircuitExportOptions,
    ComponentSelection,
    IntegralSourceOptions,
    QiskitOptions,
)
from chemrefine.engines.qiskit.problem import (
    PreparedProblem,
    prepare_problem,
    prepare_pyscf_problem,
)
from chemrefine.engines.qiskit.result import CircuitMetrics, QiskitRunResult
from chemrefine.engines.qiskit.solvers.determinants import (
    DeterminantState,
    FermionicHamiltonian,
    FermionTerm,
    ProjectedEigensystem,
    ReducedDensityMatrices,
    projected_eigensystem,
    projected_operator,
)
from chemrefine.engines.qiskit.solvers.orbitals import (
    OrbitalOptimizationOptions,
    OrbitalOptimizationResult,
    optimize_orbitals,
    rotate_hamiltonian,
)
from chemrefine.engines.qiskit.workflow import EvaluationCallback, run_job, run_problem

__all__ = [
    "ActiveSpaceOptions",
    "BoundCircuit",
    "CheckedCircuit",
    "CircuitDescription",
    "CircuitExportOptions",
    "CircuitMetrics",
    "CuttingOptions",
    "CuttingPlan",
    "CuttingResult",
    "DeterminantState",
    "DoubleFactorizedEvolution",
    "DoubleFactorizedIntegratorOptions",
    "DoubleFactorizedOptions",
    "ElectronicStructureData",
    "FactorizedResourceOptions",
    "FermionTerm",
    "FermionicEncoding",
    "FermionicHamiltonian",
    "FermionicLatticeModel",
    "FermionicShadowOptions",
    "IntegralSourceOptions",
    "LatticeCircuit",
    "LatticeDynamicsOptions",
    "LatticeDynamicsResult",
    "LatticeEdge",
    "LatticeIntegratorOptions",
    "LocalEncodingOptions",
    "MagicFactory",
    "MeasurementOptions",
    "MolecularMetadata",
    "OperatorPool",
    "OrbitalOptimizationOptions",
    "OrbitalOptimizationResult",
    "PauliResourceOptions",
    "PreparedProblem",
    "ProjectedEigensystem",
    "QPEBudget",
    "QiskitOptions",
    "QiskitRunResult",
    "RDMReconstructionOptions",
    "RDMReconstructionResult",
    "ReducedDensityMatrices",
    "RuntimeEstimatorOptions",
    "RuntimeSamplerOptions",
    "SampleBatch",
    "SamplingSession",
    "ShadowResult",
    "ShadowSetting",
    "SpacetimeOptions",
    "SpacetimeResult",
    "SurfaceCodeOptions",
    "THCFactors",
    "TaperingTransform",
    "VariationalDynamicsOptions",
    "VariationalDynamicsResult",
    "WalkOracleCost",
    "WireCut",
    "Z2TaperingOptions",
    "bound_circuit",
    "build_double_factorized_evolution",
    "build_lattice_dynamics",
    "build_local_encoding",
    "build_runtime_resource",
    "build_spacetime_circuit",
    "build_tapering_transform",
    "chain_lattice",
    "collect_cutting_samples",
    "collect_fermionic_shadows",
    "collect_spacetime_counts",
    "commuting_evolution",
    "dqg_matrices",
    "estimate_factorized_resources",
    "estimate_fermionic_shadows",
    "estimate_pauli_resources",
    "estimate_surface_code",
    "execute_cutting",
    "lattice_encoding_qubits",
    "load_circuit",
    "load_integrals",
    "load_states",
    "load_thc_factors",
    "majorana_shadow_snapshot",
    "map_problem",
    "measure_observable",
    "measurement_groups",
    "optimize_orbitals",
    "orbital_shadow_snapshot",
    "partition_flow_edges",
    "plan_cutting",
    "postselect_spacetime_counts",
    "prepare_problem",
    "prepare_pyscf_problem",
    "projected_eigensystem",
    "projected_operator",
    "qpe_queries",
    "random_shadow_settings",
    "rdm_constraint_diagnostics",
    "rdm_expectation",
    "reconstruct_cutting_records",
    "reconstruct_rdms",
    "rotate_hamiltonian",
    "run_adapt_vqe",
    "run_job",
    "run_problem",
    "run_vqe",
    "sample_circuit",
    "save_circuit",
    "save_integrals",
    "save_states",
    "save_thc_factors",
    "shadow_circuit",
    "simulate_double_factorized_evolution",
    "simulate_lattice_dynamics",
    "solve_exact",
    "square_lattice",
    "validate_encoding",
    "variational_dynamics",
    "vc_flow_diagonalizer",
]


def _select_algorithm(
    options: QiskitOptions | Mapping[str, Any] | None, name: str
) -> QiskitOptions:
    """Keep settings for the requested algorithm; discard another solver's options."""
    resolved = options if isinstance(options, QiskitOptions) else QiskitOptions.from_raw(options)
    if resolved.algorithm.name == name:
        return resolved
    return resolved.model_copy(update={"algorithm": ComponentSelection.named(name)})


def solve_exact(
    prepared: PreparedProblem, *, options: QiskitOptions | Mapping[str, Any] | None = None
) -> QiskitRunResult:
    """Solve a small prepared problem in its requested particle/spin sector."""
    return run_problem(prepared, options=_select_algorithm(options, "exact"))


def run_vqe(
    prepared: PreparedProblem,
    *,
    options: QiskitOptions | Mapping[str, Any] | None = None,
    excitations: Sequence[Excitation] | None = None,
    initial_point: Sequence[float] | None = None,
    callback: EvaluationCallback | None = None,
    reference_energy_hartree: float | None = None,
) -> QiskitRunResult:
    """Run fixed VQE, optionally using an explicitly supplied chemistry excitation list."""
    resolved = _select_algorithm(options, "vqe")
    if excitations is not None:
        ansatz_options = (
            dict(resolved.ansatz.options) if resolved.ansatz.name in {"ucc", "uccsd"} else {}
        )
        ansatz_options["excitations"] = list(excitations)
        resolved = resolved.model_copy(
            update={"ansatz": ComponentSelection(name="ucc", options=ansatz_options)}
        )
    return run_problem(
        prepared,
        options=resolved,
        initial_point=initial_point,
        callback=callback,
        reference_energy_hartree=reference_energy_hartree,
    )


def run_adapt_vqe(
    prepared: PreparedProblem,
    *,
    options: QiskitOptions | Mapping[str, Any] | None = None,
    operator_pool: OperatorPool | None = None,
    callback: EvaluationCallback | None = None,
    reference_energy_hartree: float | None = None,
) -> QiskitRunResult:
    """Run ADAPT with its chemistry pool or a caller's mapped operator pool."""
    return run_problem(
        prepared,
        options=_select_algorithm(options, "adapt_vqe"),
        operator_pool=operator_pool,
        callback=callback,
        reference_energy_hartree=reference_energy_hartree,
    )
