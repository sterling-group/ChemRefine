"""Measured complex response matrices and diagnostics shared by molecular spectra.

Nonconstant expectations use the selected estimator. Single-qubit Runtime
sessions reuse real Pauli moments. Other providers and wider circuits split
complex operators into their Hermitian parts before V2 submission.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from chemrefine.engines.qiskit.context import ElectronicStructureContext, SolverComponents
from chemrefine.engines.qiskit.result import jsonable
from chemrefine.errors import ConfigError


@dataclass
class ExpectationSession:
    """A bound logical circuit compiled once, with a bounded observable workload."""

    context: ElectronicStructureContext
    components: SolverComponents
    circuit: Any
    max_measurements: int
    max_pauli_terms: int
    measurements: int = 0
    _moments: dict[str, float] | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        """Compile the state for the selected estimator, retaining its observable layout."""
        from chemrefine.engines.qiskit.components.runtime import RuntimePrimitive

        if isinstance(self.components.estimator, RuntimePrimitive) and self.circuit.num_qubits == 1:
            self._moments = {"I": 1.0}
        if self.components.transpiler is not None:
            self.circuit = self.components.transpiler.run(
                self.circuit, **(self.components.transpiler_options or {})
            )

    def mapped(self, operator: Any) -> complex:
        """Measure both Hermitian parts of an arbitrary logical Pauli operator."""
        from qiskit.quantum_info import SparsePauliOp

        operator = operator.simplify(atol=1e-12)
        if len(operator) > self.max_pauli_terms:
            raise ConfigError("qiskit spectrum exceeds max_pauli_terms")
        if self._moments is not None:
            from chemrefine.engines.qiskit.components.runtime_moments import one_qubit_expectation

            value, count = one_qubit_expectation(
                self.components.estimator,
                self.circuit,
                operator,
                self._moments,
                self.max_measurements - self.measurements,
            )
            self.measurements += count
            return value
        if self.circuit.layout is not None:
            operator = operator.apply_layout(self.circuit.layout)
        publications = []
        factors = []
        for factor, coefficients in ((1, operator.coeffs.real), (1j, operator.coeffs.imag)):
            keep = np.abs(coefficients) > 1e-12
            if np.any(keep):
                # V2 PUB coercion simplifies again at 1e-8. Promote small components
                # above that cutoff, including when an entire Hermitian part is
                # tiny, then undo the scale in the reconstructed expectation.
                values = coefficients[keep]
                scale = 1e5 if np.min(np.abs(values)) <= 1e-8 else 1.0
                part = SparsePauliOp(operator.paulis[keep], values * scale)
                publications.append((self.circuit, part))
                factors.append(factor / scale)
        if self.measurements + len(publications) > self.max_measurements:
            raise ConfigError("qiskit spectrum exceeds max_measurements")
        if not publications:
            return 0j
        self.measurements += len(publications)
        estimator = self.components.estimator
        if estimator is None:
            raise ConfigError("qiskit spectrum requires an estimator")
        values = estimator.run(publications).result()
        if len(values) != len(publications):
            raise ConfigError("qiskit spectrum estimator returned an incompatible result count")
        answer = 0j
        for factor, publication in zip(factors, values, strict=True):
            value = complex(np.asarray(publication.data.evs).item())
            if not np.isfinite(value) or abs(value.imag) > 1e-8:
                raise ConfigError("qiskit spectrum estimator returned a nonfinite/nonreal value")
            answer += factor * value.real
        return answer

    def fermionic(self, operator: Any) -> complex:
        """Map a composed molecular observable using the configured chemistry mapping."""
        project = getattr(self.context.mapper, "map_observable", self.context.mapper.map)
        mapped = project(operator.normal_order().simplify(atol=1e-12))
        if mapped is None:
            raise ConfigError(
                "qiskit spectrum observable leaves the selected tapering sector; "
                "use a mapping retaining that sector"
            )
        return self.mapped(mapped)


def real_value(value: complex, description: str, tolerance: float = 1e-7) -> float:
    """Reject a nonphysical complex or nonfinite quantity rather than discarding it."""
    if not np.isfinite(value) or abs(value.imag) > tolerance:
        raise ConfigError(f"qiskit {description} must be finite and real")
    return float(value.real)


def residual_hamiltonian(hamiltonian: Any, *, max_product_terms: int) -> Any:
    """Bound and form the full fermionic H² before mapping or sector projection."""
    if len(hamiltonian) ** 2 > max_product_terms:
        raise ConfigError("spectrum H² exceeds max_residual_product_terms before multiplication")
    squared = (hamiltonian @ hamiltonian).normal_order().simplify(atol=1e-12)
    if len(squared) > max_product_terms:
        raise ConfigError("spectrum H² exceeds max_residual_product_terms after normal ordering")
    return squared


def energy_residual(
    energy: float, second_moment: complex, *, variance_tolerance: float
) -> dict[str, Any]:
    """Report an estimated physical residual without hiding negative measured variance.

    A negative estimate has no real square root, even when compatible with rounding
    or shot noise. Keep the signed estimate and report a null residual in that case.
    Neither a positive estimate nor this numerical tolerance is a confidence bound.
    """
    second = real_value(second_moment, "Hamiltonian second moment")
    variance = real_value(complex(second - energy**2), "Hamiltonian variance")
    status = "nonnegative_estimate"
    residual = None
    if variance < 0:
        status = (
            "negative_beyond_tolerance"
            if variance < -variance_tolerance
            else "negative_within_tolerance"
        )
    else:
        residual = float(np.sqrt(variance))
    return {
        "energy_reference": "rayleigh_energy",
        "active_rayleigh_energy_hartree": energy,
        "second_moment_hartree_squared": second,
        "variance_hartree_squared": variance,
        "hamiltonian_residual_hartree": residual,
        "variance_status": status,
        "negative_variance_tolerance_hartree_squared": variance_tolerance,
        "uncertainty": (
            "not_estimated; finite-shot second moments are not residual confidence bounds"
        ),
    }


def optimizer_termination(result: Any) -> dict[str, Any]:
    """Preserve available optimizer stopping facts without inventing a missing verdict."""
    verdict = getattr(result, "success", None)
    return {
        "converged": bool(verdict) if isinstance(verdict, bool | np.bool_) else None,
        "scope": "optimizer_stopping_status_only",
        "details": {
            name: jsonable(value)
            for name in ("success", "status", "message", "nit", "nfev", "njev")
            if (value := getattr(result, name, None)) is not None
        },
    }


def sector_diagnostics(
    context: ElectronicStructureContext,
    measure: Any,
    *,
    tolerance: float,
    target_s2: float | None,
    spin_tolerance: float,
) -> dict[str, float]:
    """Validate N and Ms eigenstate residuals and report, optionally constrain, S².

    ``measure`` accepts a fermionic observable, optionally evaluated in a reconstructed
    response state. Requiring the second moment prevents a superposition across sectors
    from passing merely because its mean particle count happens to match.
    """
    _, operators = context.problem.second_q_ops()
    expected = {
        "ParticleNumber": float(sum(context.num_particles)),
        "Magnetization": (context.num_particles[0] - context.num_particles[1]) / 2,
    }
    if target_s2 is not None:
        expected["AngularMomentum"] = target_s2
    result = {}
    for name in ("ParticleNumber", "Magnetization", "AngularMomentum"):
        if name not in operators:
            raise ConfigError(f"qiskit spectrum requires the {name} observable")
        observable = operators[name]
        value = real_value(measure(observable), name)
        second = real_value(measure(observable @ observable), f"{name} second moment")
        result[name] = value
        result[f"{name}_variance"] = second - value**2
        if name in expected:
            residual = abs(second - 2 * expected[name] * value + expected[name] ** 2)
            result[f"{name}_squared_residual"] = residual
            limit = spin_tolerance if name == "AngularMomentum" else tolerance
            if abs(value - expected[name]) > limit or residual > limit:
                raise ConfigError(
                    f"qiskit spectrum root is outside target {name} sector "
                    f"(mean={value:.8g}, target={expected[name]:.8g}, residual={residual:.8g})"
                )
    return result


def solve_response_problem(
    hessian: np.ndarray,
    metric: np.ndarray,
    *,
    conditioning_tolerance: float,
    residual_tolerance: float,
    frequency_tolerance: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Solve a complex Hermitian, indefinite qEOM pencil without clipping bad roots.

    The basis includes excitation and de-excitation operators. Stable roots occur
    in ± pairs. Positive-frequency, positive-metric vectors describe excitations.
    Singular metrics and unstable complex frequencies are reported as failures;
    no pseudoinverse or silent deletion changes the caller's expansion space.
    """
    from scipy.linalg import eig

    if (
        hessian.ndim != 2
        or hessian.shape[0] != hessian.shape[1]
        or hessian.shape != metric.shape
        or hessian.shape[0] == 0
        or hessian.shape[0] % 2
        or not np.isfinite(hessian).all()
        or not np.isfinite(metric).all()
    ):
        raise ConfigError("qEOM matrices must be finite square matrices of the same even size")
    for name, matrix in (("Hessian", hessian), ("metric", metric)):
        if not np.allclose(matrix, matrix.conj().T, atol=residual_tolerance, rtol=0):
            raise ConfigError(f"qEOM {name} is not Hermitian within residual_tolerance")
    singular = np.linalg.svd(metric, compute_uv=False)
    ratio = float(singular[-1] / singular[0]) if singular[0] else 0.0
    if ratio <= conditioning_tolerance:
        raise ConfigError(
            "qEOM metric is singular or ill-conditioned; change the reference/excitation space "
            f"(relative smallest singular value={ratio:.3g})"
        )
    frequencies, vectors = eig(hessian, metric)
    if not np.isfinite(frequencies).all() or not np.isfinite(vectors).all():
        raise ConfigError("qEOM generalized eigensolver returned nonfinite values")
    if np.max(np.abs(frequencies.imag)) > frequency_tolerance:
        raise ConfigError("qEOM has unstable complex excitation frequencies")
    order = np.argsort(frequencies.real)
    frequencies, vectors = frequencies[order].real, vectors[:, order]
    if not np.allclose(frequencies, -frequencies[::-1], atol=frequency_tolerance, rtol=0):
        raise ConfigError("qEOM excitation/de-excitation frequencies do not form ± pairs")
    selected = np.flatnonzero(frequencies > frequency_tolerance)
    if len(selected) != len(frequencies) // 2:
        raise ConfigError(
            "qEOM contains zero/unstable modes; change the reference/excitation space"
        )
    residuals = []
    for index in selected:
        frequency, vector = frequencies[index], vectors[:, index]
        norm = real_value(np.vdot(vector, metric @ vector), "qEOM metric norm")
        if norm <= conditioning_tolerance:
            raise ConfigError("qEOM positive-frequency root has nonpositive metric norm")
        denominator = (
            np.linalg.norm(hessian) + abs(frequency) * np.linalg.norm(metric)
        ) * np.linalg.norm(vector)
        residual = float(
            np.linalg.norm(hessian @ vector - frequency * metric @ vector) / denominator
        )
        if residual > residual_tolerance:
            raise ConfigError("qEOM generalized eigenpair exceeds residual_tolerance")
        residuals.append(residual)
        vectors[:, index] /= np.sqrt(norm)
    return (
        frequencies[selected],
        vectors[:, selected],
        {
            "metric_relative_smallest_singular_value": ratio,
            "generalized_eigenpair_residuals": residuals,
            "matrix_dimension": len(metric),
        },
    )
