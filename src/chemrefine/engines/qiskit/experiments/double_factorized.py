"""Domain-validated double-factorized fermionic evolution using released ffsim."""

from __future__ import annotations

import io
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, StrictInt

from chemrefine.engines.api import BackendRequirement
from chemrefine.engines.qiskit.artifacts.bundles import DEFAULT_MAX_BYTES, QuantumBundle
from chemrefine.engines.qiskit.experiment_outputs import EXPERIMENTS as EXPERIMENTS
from chemrefine.engines.qiskit.experiment_outputs import (
    ExperimentResult,
    output_array,
    register_experiment,
    require_fields,
    require_output,
    trajectory_size,
    validate_circuit_array,
)
from chemrefine.engines.qiskit.integrals import ElectronicStructureData, load_integrals
from chemrefine.engines.qiskit.solvers.determinants import ComplexArray
from chemrefine.errors import ConfigError


class DoubleFactorizedIntegratorOptions(BaseModel):
    """Separate integral compression, product-formula and actual synthesis controls."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    steps: StrictInt = Field(1, ge=1)
    order: Literal[1, 2, 4] = 2
    factorization: Literal["eigh", "cholesky", "compressed"] = "eigh"
    factorization_tolerance: float = Field(1e-8, gt=0)
    max_factors: StrictInt | None = Field(None, ge=1)
    max_optimizer_iterations: StrictInt = Field(100, ge=1)
    max_integral_error: float | None = Field(None, ge=0)
    z_representation: bool = False
    givens_tolerance: float = Field(1e-12, gt=0)
    energy_shift_hartree: float = 0.0
    optimization_level: Literal[0, 1, 2, 3] = 1
    seed_transpiler: int = Field(0, ge=0)
    max_operations: StrictInt = Field(1_000_000, ge=1)
    max_memory_mb: StrictInt = Field(512, ge=1)
    max_statevector_qubits: StrictInt = Field(16, ge=1)
    exact_reference: bool = False


class DoubleFactorizedOptions(DoubleFactorizedIntegratorOptions):
    """The shared factorization/synthesis controls at one signed evolution time."""

    time: float = 1.0


@dataclass(frozen=True)
class DoubleFactorizedEvolution:
    """Executable compiled circuit, factorization tensors and independent error accounting."""

    circuit: Any
    one_body: ComplexArray
    diagonal_coulomb: ComplexArray
    orbital_rotations: ComplexArray
    metadata: dict[str, Any]
    statevector: ComplexArray | None = None


def _supported_integrals(data: ElectronicStructureData) -> tuple[ComplexArray, np.ndarray]:
    """Accept complex shared hopping with real shared-spin chemist interactions."""
    one = np.asarray(data.one_body_integrals, dtype=complex)
    raw_two = np.asarray(data.two_body_integrals)
    two = raw_two if data.two_body_order == "chemist" else raw_two.transpose(0, 3, 1, 2)
    if np.iscomplexobj(two) and np.any(two.imag != 0):
        raise ConfigError("double factorization requires real two-body integrals")
    two = np.array(two.real, dtype=float, copy=True)
    if not (
        np.allclose(two, two.swapaxes(0, 1), atol=1e-10, rtol=0)
        and np.allclose(two, two.swapaxes(2, 3), atol=1e-10, rtol=0)
    ):
        raise ConfigError("double factorization requires real chemist pair symmetry")
    for name, expected in (
        ("one_body_integrals_beta", one),
        ("two_body_integrals_beta_beta", two),
        ("two_body_integrals_beta_alpha", two),
    ):
        value = getattr(data, name)
        if value is not None:
            actual = np.asarray(value)
            if name.startswith("two_body") and data.two_body_order == "physicist":
                actual = actual.transpose(0, 3, 1, 2)
            if not np.allclose(actual, expected, atol=1e-10, rtol=0):
                raise ConfigError("double factorization requires shared alpha/beta integrals")
    if data.overlap_alpha_beta is not None and not np.allclose(
        data.overlap_alpha_beta, np.eye(data.num_spatial_orbitals), atol=1e-10, rtol=0
    ):
        raise ConfigError("double factorization requires shared alpha/beta spatial orbitals")
    return one, two


def build_double_factorized_evolution(
    data: ElectronicStructureData, options: DoubleFactorizedOptions, *, cores: int = 1
) -> DoubleFactorizedEvolution:
    """Factorize supported integrals and synthesize exp(-itH), including constant phases.

    Complex one-body terms are retained. Released ffsim factorization requires real
    shared-spin interactions. Open-shell references remain supported. Error bounds
    reported here cover factorization only, not product-formula or synthesis error.
    """
    if isinstance(cores, bool) or not isinstance(cores, int) or cores < 1:
        raise ConfigError("double-factorized evolution cores must be a positive integer")
    n = data.num_spatial_orbitals
    factors = n * (n + 1) // 2 if options.max_factors is None else options.max_factors
    suzuki_terms = {1: 1, 2: 2, 4: 10}[options.order]
    estimated_operations = options.steps * suzuki_terms * (2 * factors + 2) * (20 * n * n + 1)
    if estimated_operations > options.max_operations:
        raise ConfigError("double-factorized synthesis estimate exceeds max_operations")
    required = 512 * n**4 + 256 * estimated_operations
    if required > options.max_memory_mb * 1024**2:
        raise ConfigError("double-factorized storage estimate exceeds max_memory_mb")
    one, two = _supported_integrals(data)
    import ffsim
    from pyscf.lib import with_omp_threads
    from qiskit import QuantumCircuit, transpile

    nuclear = data.nuclear_repulsion_energy or 0.0
    constant = nuclear + sum(data.energy_offsets.values()) + options.energy_shift_hartree
    original = ffsim.MolecularHamiltonian(one, two, constant=constant)
    with with_omp_threads(cores):
        if options.factorization == "cholesky":
            minimum = float(np.linalg.eigvalsh(two.reshape(n * n, n * n)).min())
            if minimum < -options.factorization_tolerance:
                raise ConfigError(
                    "Cholesky double factorization requires positive semidefinite Coulomb tensor"
                )
        optimizer = None
        if options.factorization == "compressed" and np.any(two):
            # Initialize explicitly so compression honors the requested Cholesky
            # tolerance and factor limit as well as the optimization budget.
            guess = ffsim.linalg.double_factorized(
                two,
                tol=options.factorization_tolerance,
                max_vecs=options.max_factors,
                cholesky=True,
            )
            matrices, rotations, optimized = ffsim.linalg.double_factorized_compressed(
                two,
                initial_guess=guess,
                options={"maxiter": options.max_optimizer_iterations},
            )
            factorized = ffsim.DoubleFactorizedHamiltonian(
                one - 0.5 * np.einsum("prrq->pq", two), matrices, rotations, constant=constant
            )
            if options.z_representation:
                factorized = factorized.to_z_representation()
            optimizer = {
                "success": bool(optimized.success),
                "status": int(optimized.status),
                "message": str(optimized.message),
                "iterations": int(optimized.nit),
                "function_evaluations": int(optimized.nfev),
                "objective": float(optimized.fun),
            }
        else:
            factorized = ffsim.DoubleFactorizedHamiltonian.from_molecular_hamiltonian(
                original,
                z_representation=options.z_representation,
                tol=options.factorization_tolerance,
                max_vecs=options.max_factors,
                cholesky=options.factorization == "cholesky",
            )
        reconstructed = factorized.to_molecular_hamiltonian()
        delta_one = np.asarray(reconstructed.one_body_tensor) - one
        delta_two = np.asarray(reconstructed.two_body_tensor) - two
        one_error = float(np.max(abs(delta_one)))
        two_error = float(np.max(abs(delta_two)))
        constant_error = abs(float(reconstructed.constant) - constant)
        if (
            options.max_integral_error is not None
            and max(one_error, two_error) > options.max_integral_error
        ):
            raise ConfigError("double factorization exceeds max_integral_error")
        norm_bound = float(2 * np.sum(abs(delta_one)) + 2 * np.sum(abs(delta_two)) + constant_error)
        gate = ffsim.qiskit.SimulateTrotterDoubleFactorizedJW(
            factorized,
            options.time,
            n_steps=options.steps,
            order={1: 0, 2: 1, 4: 2}[options.order],
            tol=options.givens_tolerance,
        )
        circuit = QuantumCircuit(2 * n)
        circuit.append(gate, range(2 * n))
        compiled = transpile(
            circuit,
            basis_gates=["rz", "sx", "x", "cx"],
            optimization_level=options.optimization_level,
            seed_transpiler=options.seed_transpiler,
            num_processes=cores,
        )
    if compiled.size() > options.max_operations:
        raise ConfigError("compiled double-factorized circuit exceeds max_operations")
    one_factor = np.array(factorized.one_body_tensor, dtype=complex, copy=True)
    coulomb = np.array(factorized.diag_coulomb_mats, dtype=complex, copy=True)
    rotations = np.array(factorized.orbital_rotations, dtype=complex, copy=True)
    for array in (one_factor, coulomb, rotations):
        array.setflags(write=False)
    return DoubleFactorizedEvolution(
        compiled,
        one_factor,
        coulomb,
        rotations,
        {
            "experimental": True,
            "num_spatial_orbitals": n,
            "factor_count": len(coulomb),
            "factorization": options.factorization,
            "compression_optimizer": optimizer,
            "z_representation": options.z_representation,
            "factorized_constant_hartree": float(factorized.constant),
            "energy_offsets_hartree": {
                "nuclear_repulsion": nuclear,
                "supplied_shift": options.energy_shift_hartree,
                **{f"input:{name}": value for name, value in data.energy_offsets.items()},
            },
            "one_body_max_absolute_error": one_error,
            "two_body_max_absolute_error": two_error,
            "constant_absolute_error": constant_error,
            "requested_tensor_tolerance_met": two_error <= options.factorization_tolerance,
            "factorization_hamiltonian_norm_error_bound": norm_bound,
            "factorization_unitary_error_bound": min(2.0, abs(options.time) * norm_bound),
            "product_formula_error_bound": None,
            "givens_synthesis_error_bound": None,
            "time": options.time,
            "physical_product_formula_order": options.order,
            "steps": options.steps,
            "synthesis_operation_estimate": estimated_operations,
            "compiled_operations": compiled.size(),
            "compiled_depth": compiled.depth(),
            "compiled_two_qubit_gates": sum(
                instruction.operation.num_qubits == 2 for instruction in compiled.data
            ),
            "basis_gates": ["rz", "sx", "x", "cx"],
            "cores": cores,
            "units": {"energy": "hartree", "time": "hbar/hartree", "hbar": 1},
            "orbital_order": "alpha_then_beta",
        },
    )


def simulate_double_factorized_evolution(
    data: ElectronicStructureData, options: DoubleFactorizedOptions, *, cores: int = 1
) -> DoubleFactorizedEvolution:
    """Evolve the declared occupied orbitals and optionally compare the original Hamiltonian."""
    width = 2 * data.num_spatial_orbitals
    if width > options.max_statevector_qubits:
        raise ConfigError("double-factorized trajectory exceeds max_statevector_qubits")
    memory = 16 * (1 << width) * 8
    if options.exact_reference:
        memory += 64 * (1 << (2 * width))
    if memory > options.max_memory_mb * 1024**2:
        raise ConfigError("double-factorized reference simulation exceeds max_memory_mb")
    result = build_double_factorized_evolution(data, options, cores=cores)
    from pyscf.lib import with_omp_threads
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector
    from qiskit_nature.second_q.mappers import JordanWignerMapper

    from chemrefine.engines.qiskit.problem import prepare_problem

    reference = QuantumCircuit(width)
    occupations = np.concatenate(
        (np.asarray(data.orbital_occupations), np.asarray(data.orbital_occupations_beta))
    )
    for mode in np.flatnonzero(occupations):
        reference.x(int(mode))
    prepared = prepare_problem(data)
    operator = JordanWignerMapper().map(prepared.fermionic_hamiltonian)
    constant = sum(prepared.energy_offsets.values()) + options.energy_shift_hartree
    with with_omp_threads(cores):
        state = Statevector.from_instruction(reference.compose(result.circuit))
        vector = np.asarray(state.data, dtype=complex)
        energy = float(state.expectation_value(operator).real) + constant
        probabilities = abs(vector) ** 2
        addresses = np.arange(1 << width, dtype=np.uint64)
        expectation = np.array([probabilities @ ((addresses >> mode) & 1) for mode in range(width)])
        metadata = {
            **result.metadata,
            "total_energy_hartree": energy,
            "mode_occupations": expectation.tolist(),
            "alpha_particle_number": float(sum(expectation[: width // 2])),
            "beta_particle_number": float(sum(expectation[width // 2 :])),
            "norm": float(np.linalg.norm(vector)),
        }
        if options.exact_reference:
            from scipy.linalg import expm

            matrix = operator.to_matrix() + constant * np.eye(1 << width)
            initial = Statevector.from_instruction(reference).data
            exact = expm(-1j * options.time * matrix) @ initial
            metadata["reference_state_error"] = float(np.linalg.norm(vector - exact))
            metadata["reference_infidelity"] = float(max(0.0, 1 - abs(np.vdot(exact, vector)) ** 2))
            metadata["reference_energy_hartree"] = float(np.vdot(initial, matrix @ initial).real)
    vector.setflags(write=False)
    return replace(result, statevector=cast("ComplexArray", vector), metadata=metadata)


def validate_output(bundle: QuantumBundle, options: Mapping[str, Any]) -> None:
    """Check factors, orbitals and retained circuits without reopening source integrals."""
    size = trajectory_size(bundle, options["times"])
    one = output_array(bundle, "factor_one_body", (None, None))
    modes = len(one)
    require_output(modes > 0 and one.shape == (modes, modes), "invalid one-body factor")
    factors = output_array(bundle, "diagonal_coulomb", (None, modes, modes))
    output_array(bundle, "orbital_rotations", (len(factors), modes, modes))
    output_array(bundle, "statevectors", (size, 1 << (2 * modes)))
    output_array(bundle, "energies", (size,), "f")
    output_array(bundle, "occupations", (size, 2 * modes), "f")
    validate_circuit_array(bundle, "circuits_qpy", size, num_qubits=2 * modes, num_clbits=0)
    metadata = bundle.metadata
    require_fields(
        metadata, {"observations": list, "reference_occupations": dict, "circuits_format": str}
    )
    require_output(len(metadata["observations"]) == size, "missing factorized observations")
    for spin in ("alpha", "beta"):
        require_output(
            len(metadata["reference_occupations"][spin]) == modes,
            "reference orbital dimension disagrees",
        )
    require_output(metadata["orbital_order"] == "alpha_then_beta", "invalid orbital order")
    require_output(
        metadata["units"] == {"energy": "hartree", "time": "hbar/hartree", "hbar": 1},
        "invalid evolution units",
    )


class DoubleFactorizedExperimentOptions(BaseModel):
    """One integral bundle and independent times evolving the declared occupied orbitals."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    integral_bundle_path: str = Field(
        min_length=1, json_schema_extra={"input_file": True, "file_format": "quantum_bundle"}
    )
    max_input_bytes: StrictInt = Field(DEFAULT_MAX_BYTES, ge=1)
    times: tuple[float, ...] = Field((0, 1), min_length=1, max_length=512)
    evolution: DoubleFactorizedIntegratorOptions = Field(
        default_factory=DoubleFactorizedIntegratorOptions
    )


@register_experiment(
    "double_factorized_evolution",
    DoubleFactorizedExperimentOptions,
    operation="dynamics",
    kind="double_factorized_trajectory",
    validator=validate_output,
    status="experimental",
    supported_domains=(
        "complex shared-spin one-body with real shared-spin chemist two-body integrals",
        "open-shell or closed-shell declared occupied-orbital references",
        "bounded ideal Jordan-Wigner trajectories with explicit nuclear and supplied phases",
    ),
    backend_requirement=BackendRequirement(extra="qiskit-fermionic", import_name="ffsim"),
)
def double_factorized_experiment(
    *, options: DoubleFactorizedExperimentOptions, **context: Any
) -> ExperimentResult:
    """Retain executable QPY circuits and separate factorization and propagation diagnostics."""
    data = load_integrals(Path(options.integral_bundle_path), max_bytes=options.max_input_bytes)
    n, controls = data.num_spatial_orbitals, options.evolution
    factors = n * (n + 1) // 2 if controls.max_factors is None else controls.max_factors
    operations = (
        controls.steps * {1: 1, 2: 2, 4: 10}[controls.order] * (2 * factors + 2) * (20 * n * n + 1)
    )
    required = len(options.times) * (16 * (1 << (2 * n)) + 512 * operations)
    required += 16 * n * n * (1 + 2 * factors)
    if required > context["max_output_bytes"]:
        raise ConfigError("double-factorized trajectory exceeds max_output_bytes")
    results = [
        simulate_double_factorized_evolution(
            data,
            DoubleFactorizedOptions(**controls.model_dump(), time=time),
            cores=context["cores"],
        )
        for time in options.times
    ]
    from qiskit import qpy

    stream = io.BytesIO()
    qpy.dump([result.circuit for result in results], stream, version=13)
    return ExperimentResult(
        kind="double_factorized_trajectory",
        arrays={
            "times": np.asarray(options.times),
            "statevectors": np.asarray([result.statevector for result in results]),
            "energies": np.asarray([result.metadata["total_energy_hartree"] for result in results]),
            "occupations": np.asarray([result.metadata["mode_occupations"] for result in results]),
            "factor_one_body": results[0].one_body,
            "diagonal_coulomb": results[0].diagonal_coulomb,
            "orbital_rotations": results[0].orbital_rotations,
            "circuits_qpy": np.frombuffer(stream.getvalue(), dtype=np.uint8),
        },
        metadata={
            "experimental": True,
            "units": {"energy": "hartree", "time": "hbar/hartree", "hbar": 1},
            "orbital_order": "alpha_then_beta",
            "circuits_format": (
                "QPY version 13; one circuit per time; excludes reference preparation"
            ),
            "reference_occupations": {
                "alpha": np.asarray(data.orbital_occupations).tolist(),
                "beta": np.asarray(data.orbital_occupations_beta).tolist(),
            },
            "input_provenance": data.provenance,
            "observations": [result.metadata for result in results],
        },
    )
