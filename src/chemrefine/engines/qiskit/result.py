"""Molecular result records, energy conventions, and circuit metrics."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from chemrefine.engines.qiskit.context import (
    AlgorithmArtifacts,
    AnsatzArtifacts,
    ElectronicStructureContext,
    NativeOutcome,
    NativeSolveRequest,
)
from chemrefine.engines.qiskit.options import QiskitOptions
from chemrefine.engines.qiskit.provenance import molecular_provenance
from chemrefine.engines.qiskit.registry import REGISTRIES
from chemrefine.errors import ConfigError

if TYPE_CHECKING:
    from chemrefine.engines.qiskit.artifacts.circuit_io import BoundCircuit
    from chemrefine.engines.qiskit.solvers.determinants import DeterminantState


@dataclass(frozen=True)
class CircuitMetrics:
    """Circuit resources at an explicitly identified representation.

    Logical metrics use an unoptimized, backend-independent ``u``/``cx``
    decomposition. Transpiled metrics describe exactly the circuit supplied by
    the caller. Gate counts exclude barriers, measurement, reset, and delay;
    depth and size follow the circuit's own definitions. Unknown resources are
    ``None``, including when logical decomposition leaves opaque operations.
    """

    parameter_count: int | None = None
    depth: int | None = None
    size: int | None = None
    one_qubit_gate_count: int | None = None
    two_qubit_gate_count: int | None = None
    cx_count: int | None = None
    representation: Literal["logical", "transpiled"] = "logical"
    basis_gates: tuple[str, ...] | None = None


@dataclass(frozen=True)
class QiskitRunResult:
    """Stable engine output with energies in hartree and runtime in seconds.

    ``energy_hartree`` is total energy when nuclear repulsion is supplied,
    otherwise electronic energy; ``total_energy_hartree`` then remains unknown.
    Electronic energy includes inactive-space constants. A supplied reference
    must use the same energy convention; energy error is signed. ``success``
    means execution returned a finite energy, separately from ``converged``.
    The first two fields preserve positional callers.
    Metadata and ADAPT records must contain only JSON-compatible plain data.
    """

    energy_hartree: float
    metadata: dict[str, Any] = field(default_factory=dict)
    solver: str | None = None
    electronic_energy_hartree: float | None = None
    total_energy_hartree: float | None = None
    nuclear_repulsion_energy_hartree: float | None = None
    reference_energy_hartree: float | None = None
    energy_error_hartree: float | None = None
    converged: bool | None = None
    success: bool | None = None
    runtime_seconds: float | None = None
    num_qubits: int | None = None
    num_qubits_before_reduction: int | None = None
    num_spin_orbitals: int | None = None
    num_particles: tuple[int, int] | None = None
    num_pauli_terms: int | None = None
    mapping: str | None = None
    active_space: dict[str, Any] | None = None
    ansatz: str | None = None
    optimizer: str | None = None
    parameter_count: int | None = None
    optimizer_evaluations: int | None = None
    energy_evaluation_count: int | None = None
    adapt_iterations: int | None = None
    adapt_pool_size: int | None = None
    adapt_selected_operators: tuple[dict[str, Any], ...] | None = None
    adapt_gradient_history: tuple[dict[str, Any], ...] | None = None
    termination_reason: str | None = None
    logical_circuit_metrics: CircuitMetrics | None = None
    transpiled_circuit_metrics: CircuitMetrics | None = None

    target_root: int = 0
    root_energies_hartree: tuple[float, ...] | None = None
    root_electronic_energies_hartree: tuple[float, ...] | None = None
    root_total_energies_hartree: tuple[float, ...] | None = None
    states: tuple[DeterminantState, ...] = field(default=(), repr=False, compare=False)
    circuits: tuple[BoundCircuit, ...] = field(default=(), repr=False, compare=False)

    def as_dict(self) -> dict[str, Any]:
        """Return a detached JSON-native snapshot, rejecting objects and NaN/inf."""
        # Numerical states are transient worker payloads, persisted as referenced
        # bundles by the workflow rather than copied into JSON sidecars.
        data = asdict(replace(self, states=(), circuits=()))
        data.pop("states")
        data.pop("circuits")
        return cast("dict[str, Any]", json.loads(json.dumps(data, allow_nan=False)))

    def as_metadata(self) -> dict[str, Any]:
        """Extend the existing sidecar diagnostics with the standardized result fields."""
        result = self.as_dict()
        metadata = result.pop("metadata")
        return {**metadata, "result": result}


_LOGICAL_BASIS = ("u", "cx")
_NON_GATE_OPERATIONS = frozenset({"barrier", "measure", "reset", "delay"})
_MAX_DECOMPOSITIONS = 32


def _parameter_count(circuit: Any) -> int | None:
    """Keep the original symbolic parameter count before any decomposition."""
    value = getattr(circuit, "num_parameters", None)
    return None if value is None else int(value)


def _logical_decomposition(circuit: Any) -> Any | None:
    """Expand known definitions into u/cx without optimizations or a target."""
    for _ in range(_MAX_DECOMPOSITIONS):
        instructions = getattr(circuit, "data", None)
        if instructions is None:
            return None
        names = {
            instruction.operation.name
            for instruction in instructions
            if instruction.operation.name not in _LOGICAL_BASIS
            and instruction.operation.name not in _NON_GATE_OPERATIONS
        }
        if not names:
            return circuit
        decompose = getattr(circuit, "decompose", None)
        if not callable(decompose):
            return None
        circuit = decompose(gates_to_decompose=sorted(names))
    return None


def _measure_circuit(
    circuit: Any,
    *,
    parameter_count: int | None,
    representation: Literal["logical", "transpiled"],
    basis_gates: tuple[str, ...],
) -> CircuitMetrics:
    """Count gate arities on one already defined circuit representation."""
    operations = [
        instruction.operation
        for instruction in circuit.data
        if instruction.operation.name not in _NON_GATE_OPERATIONS
    ]
    return CircuitMetrics(
        parameter_count=parameter_count,
        depth=int(circuit.depth()),
        size=int(circuit.size()),
        one_qubit_gate_count=sum(operation.num_qubits == 1 for operation in operations),
        two_qubit_gate_count=sum(operation.num_qubits == 2 for operation in operations),
        cx_count=sum(operation.name == "cx" for operation in operations),
        representation=representation,
        basis_gates=basis_gates,
    )


def logical_circuit_metrics(circuit: Any | None) -> CircuitMetrics | None:
    """Describe a u/cx logical decomposition, without assuming a hardware target.

    The input is never modified. Opaque instructions, missing definitions, or
    decomposition nesting beyond 32 levels leave resource counts unknown while
    preserving the original parameter count. ``None`` means no circuit exists.
    """
    if circuit is None:
        return None
    parameter_count = _parameter_count(circuit)
    decomposed = _logical_decomposition(circuit)
    if decomposed is None:
        return CircuitMetrics(parameter_count=parameter_count, basis_gates=_LOGICAL_BASIS)
    return _measure_circuit(
        decomposed,
        parameter_count=parameter_count,
        representation="logical",
        basis_gates=_LOGICAL_BASIS,
    )


def transpiled_circuit_metrics(circuit: Any | None) -> CircuitMetrics | None:
    """Describe a caller-supplied compiled circuit without compiling it again.

    The caller must associate this circuit with its backend/target provenance.
    Its native one- and two-qubit instructions count as individual gates; this
    function makes no claim that they form a u/cx basis or fit another target.
    """
    if circuit is None:
        return None
    parameter_count = _parameter_count(circuit)
    instructions = getattr(circuit, "data", None)
    if instructions is None:
        return CircuitMetrics(parameter_count=parameter_count, representation="transpiled")
    basis_gates = tuple(
        sorted(
            {
                instruction.operation.name
                for instruction in instructions
                if instruction.operation.name not in _NON_GATE_OPERATIONS
            }
        )
    )
    return _measure_circuit(
        circuit,
        parameter_count=parameter_count,
        representation="transpiled",
        basis_gates=basis_gates,
    )


def jsonable(value: Any) -> Any:
    """Convert Qiskit/numpy diagnostics to plain JSON-compatible values."""
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, complex):
        return {"real": value.real, "imag": value.imag}
    if isinstance(value, Mapping):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [jsonable(item) for item in value]
    if hasattr(value, "tolist"):
        return jsonable(value.tolist())
    return str(value)


def result_metadata(
    result: Any,
    options: QiskitOptions,
    context: ElectronicStructureContext,
    evaluations: list[dict[str, Any]],
) -> dict[str, Any]:
    """Preserve the existing sidecar shape and append problem/mapping provenance."""
    raw = getattr(result, "raw_result", None)
    diagnostics = {
        name: jsonable(value)
        for name in (
            "cost_function_evals",
            "num_iterations",
            "optimal_point",
            "optimal_value",
            "termination_criterion",
            "final_max_gradient",
            "eigenvalue_history",
        )
        if (value := getattr(raw, name, None)) is not None
    }
    return {
        "components": {
            category: {
                "name": selection.name,
                "options": REGISTRIES[category].options_for(selection).model_dump(mode="json"),
            }
            for category, selection in options.component_selections().items()
        },
        "basis": options.basis,
        "device": options.device,
        "cores": options.cores,
        "active_space": options.active_space.model_dump(mode="json")
        if options.active_space
        else None,
        "freeze_core": options.freeze_core,
        "num_spatial_orbitals": context.num_spatial_orbitals,
        "num_particles": list(context.num_particles),
        "multiplicity": context.multiplicity,
        "num_qubits": context.num_qubits,
        "evaluations": evaluations,
        "solver": diagnostics,
        "mapping": context.mapping_metadata,
        "prepared_active_space": context.active_space_metadata,
        "provenance": {
            **context.provenance,
            **molecular_provenance(options, preparation_source=context.provenance.get("source")),
        },
    }


def real_energy(value: Any, label: str) -> float:
    """Validate finite real energy for both Nature and native solver reporting."""
    try:
        if isinstance(value, bool | np.bool_):
            raise ValueError("boolean energy")
        energy = complex(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"Qiskit solver returned an invalid {label}: {value!r}") from exc
    if not np.isfinite(energy.imag):
        raise ConfigError(f"Qiskit solver returned non-finite {label} {energy!r}")
    if abs(energy.imag) > 1e-10:
        raise ConfigError(f"Qiskit solver returned a complex {label} {energy!r}")
    if not np.isfinite(energy.real):
        raise ConfigError(f"Qiskit solver returned non-finite {label} {energy.real!r}")
    return float(energy.real)


def summarize_result(
    result: Any,
    *,
    options: QiskitOptions,
    context: ElectronicStructureContext,
    evaluations: list[dict[str, Any]],
    ansatz: AnsatzArtifacts,
    algorithm: AlgorithmArtifacts,
    runtime_seconds: float,
    reference_energy_hartree: float | None,
    was_transpiled: bool = False,
    operator_pool_supplied: bool = False,
) -> QiskitRunResult:
    """Extract owned result fields, leaving unavailable convergence/resources unknown."""
    totals = getattr(result, "total_energies", None)
    if totals is None or len(totals) == 0:
        raise ConfigError("Qiskit solver returned no total ground-state energy")
    energy = real_energy(totals[0], "total energy")
    electronic = getattr(result, "electronic_energies", None)
    electronic_energy = (
        real_energy(electronic[0], "electronic energy")
        if electronic is not None and len(electronic)
        else None
    )
    nuclear = getattr(result, "nuclear_repulsion_energy", None)
    nuclear = real_energy(nuclear, "nuclear repulsion energy") if nuclear is not None else None
    raw = getattr(result, "raw_result", None)
    termination = getattr(raw, "termination_criterion", None)
    reason = getattr(termination, "name", str(termination)) if termination is not None else None
    converged: bool | None = None
    if options.algorithm.name == "exact":
        converged, reason = True, "exact_diagonalization"
    elif options.algorithm.name == "adapt_vqe":
        converged = reason == "CONVERGED" if reason is not None else None
    else:
        verdict = getattr(getattr(raw, "optimizer_result", None), "success", None)
        converged = bool(verdict) if isinstance(verdict, bool | np.bool_) else None
        reason = "optimizer_returned" if reason is None else reason
    optimal_circuit = getattr(raw, "optimal_circuit", None)
    # VQE's result contains the compiled circuit when a transpiler was supplied.
    # ADAPT does not expose its final uncompiled circuit in the supported API.
    circuit = (
        (None if was_transpiled else optimal_circuit)
        if options.algorithm.name == "adapt_vqe"
        else ansatz.circuit
    )
    metrics = logical_circuit_metrics(circuit)
    compiled_metrics = transpiled_circuit_metrics(optimal_circuit) if was_transpiled else None
    available_metrics = metrics or compiled_metrics
    trace = algorithm.diagnostics
    metadata = result_metadata(result, options, context, evaluations)
    metadata["energy_convention"] = "total" if nuclear is not None else "electronic"
    metadata["optimizer_evaluations_scope"] = (
        "last_retained_inner_vqe" if options.algorithm.name == "adapt_vqe" else "solver"
    )
    if options.algorithm.name == "adapt_vqe":
        metadata["operator_pool_source"] = (
            "external" if operator_pool_supplied else options.ansatz.name
        )
    if was_transpiled:
        metadata["transpilation"] = {
            "estimator": metadata["components"]["estimator"],
            "device": options.device,
            "scope": "configured estimator target; not a hardware resource estimate",
        }
    return QiskitRunResult(
        energy_hartree=energy,
        metadata=metadata,
        solver=options.algorithm.name,
        electronic_energy_hartree=electronic_energy,
        total_energy_hartree=energy if nuclear is not None else None,
        nuclear_repulsion_energy_hartree=nuclear,
        reference_energy_hartree=reference_energy_hartree,
        energy_error_hartree=energy - reference_energy_hartree
        if reference_energy_hartree is not None
        else None,
        converged=converged,
        success=True,
        runtime_seconds=runtime_seconds,
        num_qubits=context.num_qubits,
        num_qubits_before_reduction=context.num_qubits_before_reduction,
        num_spin_orbitals=2 * context.num_spatial_orbitals,
        num_particles=context.num_particles,
        num_pauli_terms=context.num_pauli_terms,
        mapping=options.mapper.name,
        active_space=context.active_space_metadata or metadata["active_space"],
        ansatz=("external_pool" if operator_pool_supplied else options.ansatz.name)
        if ansatz.circuit is not None or ansatz.operator_pool is not None
        else None,
        optimizer=options.optimizer.name if evaluations else None,
        parameter_count=available_metrics.parameter_count if available_metrics else None,
        optimizer_evaluations=metadata["solver"].get("cost_function_evals"),
        energy_evaluation_count=len(evaluations),
        adapt_iterations=metadata["solver"].get("num_iterations")
        if options.algorithm.name == "adapt_vqe"
        else None,
        adapt_pool_size=len(ansatz.operator_pool)
        if options.algorithm.name == "adapt_vqe" and ansatz.operator_pool is not None
        else None,
        adapt_selected_operators=trace.selected_operators if trace is not None else None,
        adapt_gradient_history=tuple(trace.gradient_history) if trace is not None else None,
        termination_reason=reason,
        logical_circuit_metrics=metrics,
        transpiled_circuit_metrics=compiled_metrics,
    )


def summarize_native(
    outcome: NativeOutcome, request: NativeSolveRequest, *, runtime_seconds: float
) -> QiskitRunResult:
    """Normalize native solvers to the existing pipeline energy convention."""
    if not isinstance(outcome, NativeOutcome):
        raise ConfigError("qiskit native algorithm must return NativeOutcome")
    prepared, options = request.prepared, request.options
    active = real_energy(outcome.active_energy_hartree, "active electronic energy")
    offsets = {
        name: real_energy(value, f"{name} offset")
        for name, value in prepared.energy_offsets.items()
    }
    roots = tuple(
        real_energy(value, "root active electronic energy")
        for value in (outcome.active_energies_hartree or (active,))
    )
    if not 0 <= outcome.target_root < len(roots) or roots[outcome.target_root] != active:
        raise ConfigError("native target_root must identify the selected active energy")
    if outcome.states and len(outcome.states) != len(roots):
        raise ConfigError("native retained states must match the energy root count")
    nuclear = offsets.get("nuclear_repulsion_energy")
    electronic_offset = sum(
        value for name, value in offsets.items() if name != "nuclear_repulsion_energy"
    )
    electronic_roots = tuple(value + electronic_offset for value in roots)
    reported_roots = tuple(value + (nuclear or 0.0) for value in electronic_roots)
    electronic = active + sum(
        value for name, value in offsets.items() if name != "nuclear_repulsion_energy"
    )
    energy = real_energy(electronic + (nuclear or 0.0), "reported energy")
    active_space = {
        "original_num_spatial_orbitals": prepared.original_num_spatial_orbitals,
        "active_orbitals": list(prepared.active_orbitals),
        "num_particles": list(prepared.num_particles),
        "energy_offsets": offsets,
        "transformations": prepared.metadata.get("transformations", []),
    }
    metadata = {
        "components": {
            category: {
                "name": selection.name,
                "options": REGISTRIES[category].options_for(selection).model_dump(mode="json"),
            }
            for category, selection in options.component_selections().items()
        },
        "execution": "native",
        "energy_convention": "total" if nuclear is not None else "electronic",
        "active_energy_hartree": active,
        "active_energies_hartree": roots,
        "target_root": outcome.target_root,
        "evaluations": outcome.evaluations,
        "solver": outcome.diagnostics,
        "prepared_active_space": active_space,
        "provenance": {
            **prepared.provenance,
            "problem_metadata": prepared.metadata,
            **molecular_provenance(options, preparation_source=prepared.provenance.get("source")),
        },
    }
    result = QiskitRunResult(
        energy_hartree=energy,
        metadata=metadata,
        solver=options.algorithm.name,
        electronic_energy_hartree=electronic,
        total_energy_hartree=energy if nuclear is not None else None,
        nuclear_repulsion_energy_hartree=nuclear,
        reference_energy_hartree=request.reference_energy_hartree,
        energy_error_hartree=energy - request.reference_energy_hartree
        if request.reference_energy_hartree is not None
        else None,
        converged=outcome.converged,
        success=True,
        runtime_seconds=runtime_seconds,
        num_qubits=outcome.num_qubits,
        num_spin_orbitals=prepared.num_spin_orbitals,
        num_particles=prepared.num_particles,
        active_space=active_space,
        ansatz=outcome.ansatz,
        optimizer=outcome.optimizer,
        parameter_count=outcome.parameter_count,
        optimizer_evaluations=outcome.optimizer_evaluations,
        energy_evaluation_count=len(outcome.evaluations),
        termination_reason=outcome.termination_reason,
        target_root=outcome.target_root,
        root_energies_hartree=reported_roots,
        root_electronic_energies_hartree=electronic_roots,
        root_total_energies_hartree=reported_roots if nuclear is not None else None,
        states=outcome.states,
        circuits=outcome.circuits,
    )
    # Check the complete artifact before it can be written or enter the result cache.
    try:
        result.as_dict()
    except (TypeError, ValueError) as exc:
        raise ConfigError(
            "qiskit native result must contain finite JSON-compatible diagnostics"
        ) from exc
    return result
