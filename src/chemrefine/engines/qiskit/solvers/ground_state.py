"""Built-in minimum-eigensolver algorithm factories."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from chemrefine.engines.qiskit.context import (
    AlgorithmArtifacts,
    ElectronicStructureContext,
    SolverComponents,
)
from chemrefine.engines.qiskit.registry import ALGORITHMS, NoComponentOptions
from chemrefine.errors import ConfigError

logger = logging.getLogger(__name__)


@dataclass
class AdaptDiagnostics:
    """ADAPT candidates, gradient checks, and the final retained operator sequence.

    A terminal gradient check need not add an operator. Energy convergence can
    also roll back the final candidate, so the retained sequence is separate
    from the complete gradient history.
    """

    gradient_history: list[dict[str, Any]] = field(default_factory=list)
    selected_operator_indices: tuple[int, ...] = ()
    selected_operators: tuple[dict[str, Any], ...] = ()


def tracked_adapt_vqe(
    solver: Any,
    *,
    diagnostics: AdaptDiagnostics,
    pool_metadata: tuple[dict[str, Any], ...] = (),
    **options: Any,
) -> Any:
    """Construct ADAPT with instance-local observation of its gradient evaluations.

    Algorithms 0.4 has no public ADAPT iteration callback or selected-index
    result field. The single private hook used here delegates the gradient
    calculation unchanged. After the upstream loop returns, its retained
    excitation count accounts for cycle/gradient stops and energy rollback.
    This compatibility seam is covered by real-stack termination tests.
    """
    from qiskit_algorithms import AdaptVQE

    class TrackedAdaptVQE(AdaptVQE):  # type: ignore[misc]
        """Observe one ADAPT run while leaving selection and convergence upstream."""

        def retained_logical_circuit(self) -> Any:
            """Rebuild the retained ansatz before routing, including upstream rollback."""
            return self._build_ansatz()

        def _compute_gradients(self, theta: list[float], operator: Any) -> Any:
            """Record the same maximum candidate that the upstream loop will choose."""
            gradients = super()._compute_gradients(theta, operator)
            pool_index, maximum = max(enumerate(gradients), key=lambda item: np.abs(item[1][0]))
            gradient = float(np.real_if_close(maximum[0]))
            iteration = len(diagnostics.gradient_history) + 1
            diagnostics.gradient_history.append(
                {
                    "iteration": iteration,
                    "pool_index": pool_index,
                    "gradient": gradient,
                    "max_gradient": abs(gradient),
                    "retained": False,
                }
            )
            logger.info(
                "Qiskit ADAPT iteration %d: maximum gradient %.8g at pool index %d",
                iteration,
                abs(gradient),
                pool_index,
            )
            return gradients

        def compute_minimum_eigenvalue(self, operator: Any, aux_operators: Any = None) -> Any:
            """Reset run diagnostics and record the final sequence after upstream rollback."""
            diagnostics.gradient_history.clear()
            diagnostics.selected_operator_indices = ()
            diagnostics.selected_operators = ()
            result = super().compute_minimum_eigenvalue(operator, aux_operators)
            selected_count = len(self._excitation_list)
            retained = diagnostics.gradient_history[:selected_count]
            diagnostics.selected_operator_indices = tuple(entry["pool_index"] for entry in retained)
            for entry in retained:
                entry["retained"] = True
            diagnostics.selected_operators = tuple(
                dict(pool_metadata[index])
                if pool_metadata
                else {"pool_index": index, "label": f"operator_{index}"}
                for index in diagnostics.selected_operator_indices
            )
            return result

    return TrackedAdaptVQE(solver, **options)


class AdaptVQEOptions(BaseModel):
    """Convergence controls for the outer ADAPT-VQE loop."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    gradient_threshold: float = Field(1e-5, gt=0)
    eigenvalue_threshold: float = Field(1e-5, gt=0)
    max_iterations: int | None = Field(None, ge=1)
    # qiskit-algorithms 0.4 initializes one new ADAPT parameter per iteration;
    # ``reps > 1`` creates more parameters and fails inside VQE with a dimension
    # mismatch. Keep the supported value explicit until that upstream contract changes.
    reps: Literal[1] = 1


def _require(value: Any, name: str) -> Any:
    """Return a component product or raise a composition-focused error."""
    if value is None:
        raise ConfigError(f"qiskit algorithm assembly requires {name}")
    return value


@ALGORITHMS.register("exact", NoComponentOptions)
def build_exact(
    *,
    options: BaseModel,
    context: ElectronicStructureContext,
    components: SolverComponents,
) -> AlgorithmArtifacts:
    """Build the classical exact diagonalizer used as a small-system reference."""
    del options, components
    from qiskit_algorithms import NumPyMinimumEigensolver

    expected_particles = sum(context.num_particles)
    expected_magnetization = (context.num_particles[0] - context.num_particles[1]) / 2
    spin = (context.multiplicity - 1) / 2
    expected_angular_momentum = spin * (spin + 1)

    def filter_criterion(
        _eigenstate: object,
        _eigenvalue: float,
        aux_values: dict[str, tuple[float, object]] | None,
    ) -> bool:
        """Keep the configured particle-number and spin-symmetry sector."""
        if aux_values is None:
            return True
        particle_number = aux_values.get("ParticleNumber")
        if particle_number is not None and not np.isclose(particle_number[0], expected_particles):
            return False
        magnetization = aux_values.get("Magnetization")
        if magnetization is not None and not np.isclose(magnetization[0], expected_magnetization):
            return False
        angular_momentum = aux_values.get("AngularMomentum")
        return angular_momentum is None or bool(
            np.isclose(angular_momentum[0], expected_angular_momentum)
        )

    solver = NumPyMinimumEigensolver(filter_criterion=filter_criterion)
    return AlgorithmArtifacts(solver=solver)


@ALGORITHMS.register(
    "vqe",
    NoComponentOptions,
    capabilities=frozenset({"bound_circuit"}),
    requires=frozenset({"estimator", "optimizer", "circuit", "initial_point"}),
)
def build_vqe(
    *,
    options: BaseModel,
    context: ElectronicStructureContext,
    components: SolverComponents,
) -> AlgorithmArtifacts:
    """Build ordinary fixed-ansatz VQE."""
    del options, context
    from qiskit_algorithms import VQE

    circuit = _require(components.ansatz.circuit, "a circuit ansatz")
    if int(circuit.num_parameters) == 0:
        raise ConfigError(
            "qiskit VQE requires an ansatz with at least one parameter; "
            "use algorithm 'exact' for this problem or select another ansatz"
        )
    solver = VQE(
        _require(components.estimator, "an estimator"),
        circuit,
        _require(components.optimizer, "an optimizer"),
        initial_point=_require(components.initial_point, "an initial point"),
        callback=components.callback,
        transpiler=components.transpiler,
        transpiler_options=components.transpiler_options,
    )
    return AlgorithmArtifacts(solver=solver)


@ALGORITHMS.register(
    "adapt_vqe",
    AdaptVQEOptions,
    capabilities=frozenset({"bound_circuit"}),
    requires=frozenset({"estimator", "optimizer", "operator_pool", "initial_state"}),
)
def build_adapt_vqe(
    *,
    options: AdaptVQEOptions,
    context: ElectronicStructureContext,
    components: SolverComponents,
) -> AlgorithmArtifacts:
    """Build ADAPT-VQE around an inner VQE and an explicit excitation pool."""
    from qiskit import QuantumCircuit
    from qiskit_algorithms import VQE

    operator_pool = _require(components.ansatz.operator_pool, "an operator pool")
    if not operator_pool:
        raise ConfigError(
            "qiskit ADAPT-VQE requires a non-empty operator pool; use algorithm "
            "'exact' for this problem or select another ansatz"
        )
    inner = VQE(
        _require(components.estimator, "an estimator"),
        QuantumCircuit(context.num_qubits),
        _require(components.optimizer, "an optimizer"),
        callback=components.callback,
        transpiler=components.transpiler,
        transpiler_options=components.transpiler_options,
    )
    diagnostics = AdaptDiagnostics()
    solver = tracked_adapt_vqe(
        inner,
        diagnostics=diagnostics,
        pool_metadata=components.ansatz.pool_metadata,
        gradient_threshold=options.gradient_threshold,
        eigenvalue_threshold=options.eigenvalue_threshold,
        max_iterations=options.max_iterations,
        operators=operator_pool,
        reps=options.reps,
        initial_state=_require(components.initial_state, "an initial state"),
    )
    return AlgorithmArtifacts(solver=solver, diagnostics=diagnostics)
