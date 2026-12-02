"""Classical optimizers for variational circuits, including seeded SPSA and QNSPSA."""

from __future__ import annotations

from copy import deepcopy
from threading import RLock
from typing import Any, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from chemrefine.engines.qiskit.context import SolverComponents
from chemrefine.engines.qiskit.registry import OPTIMIZERS
from chemrefine.errors import ConfigError

# SPSA and QNSPSA share one lock because Qiskit uses a process-global RNG.
SPSA_RANDOM_LOCK = RLock()


class SLSQPOptions(BaseModel):
    """Options for sequential least-squares programming."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    maxiter: int = Field(100, ge=1)
    ftol: float = Field(1e-6, gt=0)
    disp: bool = False


class COBYLAOptions(BaseModel):
    """Options for the derivative-free COBYLA optimizer."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    maxiter: int = Field(1000, ge=1)
    rhobeg: float = Field(1.0, gt=0)
    tol: float | None = Field(None, gt=0)
    disp: bool = False


class SPSAOptions(BaseModel):
    """Common scalar options for the noise-tolerant SPSA optimizer."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    maxiter: int = Field(100, ge=1)
    blocking: bool = False
    trust_region: bool = False
    learning_rate: float | None = Field(None, gt=0)
    perturbation: float | None = Field(None, gt=0)
    second_order: bool = False
    seed: int | None = None

    @model_validator(mode="after")
    def _paired_schedule_values(self) -> Self:
        """Require scalar learning rate and perturbation together, as SPSA does at run time."""
        if (self.learning_rate is None) != (self.perturbation is None):
            raise ValueError("learning_rate and perturbation must be set together")
        return self


@OPTIMIZERS.register("slsqp", SLSQPOptions)
def build_slsqp(*, options: SLSQPOptions) -> object:
    """Build the deterministic SLSQP optimizer."""
    from qiskit_algorithms.optimizers import SLSQP

    return SLSQP(maxiter=options.maxiter, ftol=options.ftol, disp=options.disp)


@OPTIMIZERS.register("cobyla", COBYLAOptions)
def build_cobyla(*, options: COBYLAOptions) -> object:
    """Build the derivative-free COBYLA optimizer."""
    from qiskit_algorithms.optimizers import COBYLA

    return COBYLA(
        maxiter=options.maxiter,
        rhobeg=options.rhobeg,
        tol=options.tol,
        disp=options.disp,
    )


@OPTIMIZERS.register("spsa", SPSAOptions)
def build_spsa(*, options: SPSAOptions) -> object:
    """Build SPSA with a private random stream and the existing scalar schedules.

    Algorithms 0.4 reads a process-global generator during optimization. Swap
    only its public bit-generator state for the duration of each minimize call,
    restoring the caller's stream even on failure. The lock coordinates all
    ChemRefine SPSA instances; unrelated code using Qiskit's global generator
    concurrently does not participate in that lock.
    """
    from qiskit_algorithms.optimizers import SPSA
    from qiskit_algorithms.utils import algorithm_globals

    random = np.random.default_rng(options.seed)

    class IsolatedSPSA(SPSA):  # type: ignore[misc]
        """Delegate optimization while preserving each instance's random stream."""

        def minimize(self, fun: Any, x0: Any, jac: Any = None, bounds: Any = None) -> Any:
            """Advance this optimizer's stream without consuming ambient random state."""
            with SPSA_RANDOM_LOCK:
                upstream = algorithm_globals.random
                previous_state = deepcopy(upstream.bit_generator.state)
                upstream.bit_generator.state = random.bit_generator.state
                try:
                    return super().minimize(fun, x0, jac=jac, bounds=bounds)
                finally:
                    random.bit_generator.state = upstream.bit_generator.state
                    upstream.bit_generator.state = previous_state

    return IsolatedSPSA(
        maxiter=options.maxiter,
        blocking=options.blocking,
        trust_region=options.trust_region,
        learning_rate=options.learning_rate,
        perturbation=options.perturbation,
        second_order=options.second_order,
    )


class DeterministicOptimizerOptions(BaseModel):
    """Finite iteration budget shared by the optional deterministic optimizers."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    maxiter: int = Field(1000, ge=1, strict=True)


class LBFGSBOptions(DeterministicOptimizerOptions):
    """Controls for bounded limited-memory BFGS and numerical differentiation."""

    maxfun: int = Field(15000, ge=1, strict=True)
    ftol: float = Field(1e-9, gt=0)
    gtol: float = Field(1e-5, gt=0)
    eps: float = Field(1e-8, gt=0)
    maxls: int = Field(20, ge=1, strict=True)


class PowellOptions(DeterministicOptimizerOptions):
    """Function budget and parameter/objective tolerances for Powell's method."""

    maxfev: int = Field(10000, ge=1, strict=True)
    xtol: float = Field(1e-4, gt=0)
    ftol: float = Field(1e-4, gt=0)


class NelderMeadOptions(DeterministicOptimizerOptions):
    """Simplex budgets, convergence tolerances and dimension-aware coefficients."""

    maxfev: int = Field(10000, ge=1, strict=True)
    xatol: float = Field(1e-4, gt=0)
    fatol: float = Field(1e-4, gt=0)
    adaptive: bool = False


class GradientOptimizerOptions(DeterministicOptimizerOptions):
    """Gradient convergence and finite-difference controls for CG or BFGS."""

    gtol: float = Field(1e-5, gt=0)
    eps: float = Field(1.4901161193847656e-8, gt=0)


def _build_scipy(method: str, options: BaseModel) -> object:
    """Use Algorithms' primitive-compatible SciPy wrapper with validated options."""
    from qiskit_algorithms.optimizers import SciPyOptimizer

    return SciPyOptimizer(method=method, options=options.model_dump())


@OPTIMIZERS.register("l_bfgs_b", LBFGSBOptions)
def build_l_bfgs_b(*, options: LBFGSBOptions) -> object:
    """Build bounded limited-memory BFGS for deterministic energy objectives."""
    return _build_scipy("L-BFGS-B", options)


@OPTIMIZERS.register("powell", PowellOptions)
def build_powell(*, options: PowellOptions) -> object:
    """Build Powell's derivative-free direction-set optimizer."""
    return _build_scipy("Powell", options)


@OPTIMIZERS.register("nelder_mead", NelderMeadOptions)
def build_nelder_mead(*, options: NelderMeadOptions) -> object:
    """Build the derivative-free Nelder-Mead simplex optimizer."""
    return _build_scipy("Nelder-Mead", options)


@OPTIMIZERS.register("cg", GradientOptimizerOptions)
def build_cg(*, options: GradientOptimizerOptions) -> object:
    """Build nonlinear conjugate gradients for smooth energy objectives."""
    return _build_scipy("CG", options)


@OPTIMIZERS.register("bfgs", GradientOptimizerOptions)
def build_bfgs(*, options: GradientOptimizerOptions) -> object:
    """Build full-memory BFGS without claiming support for parameter bounds."""
    return _build_scipy("BFGS", options)


class QNSPSAOptions(BaseModel):
    """Finite-shot metric estimates and bounded fixed-ansatz optimization."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    maxiter: int = Field(100, ge=1)
    blocking: bool = True
    allowed_increase: float | None = Field(None, ge=0)
    learning_rate: float | None = Field(None, gt=0)
    perturbation: float | None = Field(None, gt=0)
    resamplings: int = Field(1, ge=1)
    regularization: float = Field(0.01, gt=0)
    hessian_delay: int = Field(0, ge=0)
    fidelity_shots: int = Field(4096, ge=1)
    seed: int | None = Field(None, ge=0)

    @model_validator(mode="after")
    def _paired_schedules(self) -> Self:
        """Require scalar rate and perturbation together, matching Qiskit's contract."""
        if (self.learning_rate is None) != (self.perturbation is None):
            raise ValueError("learning_rate and perturbation must be set together")
        return self


@OPTIMIZERS.register("qnspsa", QNSPSAOptions, requires=frozenset({"sampler", "circuit"}))
def build_qnspsa(*, options: QNSPSAOptions, components: SolverComponents, **context: Any) -> Any:
    """Bind the metric to the same circuit and sampler owned by solver assembly."""
    del context
    circuit = components.ansatz.circuit
    if circuit is None or circuit.num_parameters < 1 or components.sampler is None:
        raise ConfigError("QNSPSA requires a parameterized fixed circuit and a sampler")
    from qiskit_algorithms.optimizers import QNSPSA
    from qiskit_algorithms.state_fidelities import ComputeUncompute
    from qiskit_algorithms.utils import algorithm_globals

    metric = ComputeUncompute(
        components.sampler,
        shots=options.fidelity_shots,
        transpiler=components.sampler_transpiler,
        transpiler_options=components.sampler_transpiler_options,
    )
    parameter_count = circuit.num_parameters

    def fidelity(left: Any, right: Any) -> np.ndarray:
        """Evaluate batched overlaps without substituting a local statevector primitive."""
        xs = np.reshape(left, (-1, parameter_count)).tolist()
        ys = np.reshape(right, (-1, parameter_count)).tolist()
        values = np.asarray(
            metric.run([circuit] * len(xs), [circuit] * len(ys), xs, ys).result().fidelities
        )
        if not np.isfinite(values).all():
            raise ConfigError("QNSPSA fidelity returned nonfinite values")
        return values

    random = np.random.default_rng(options.seed)

    class IsolatedQNSPSA(QNSPSA):  # type: ignore[misc]
        """Use a private perturbation stream without consuming ambient Qiskit randomness."""

        def minimize(self, fun: Any, x0: Any, jac: Any = None, bounds: Any = None) -> Any:
            """Restore the process-global stream even when a provider or callback fails."""
            with SPSA_RANDOM_LOCK:
                upstream = algorithm_globals.random
                previous = deepcopy(upstream.bit_generator.state)
                upstream.bit_generator.state = random.bit_generator.state
                try:
                    return super().minimize(fun, x0, jac=jac, bounds=bounds)
                finally:
                    random.bit_generator.state = upstream.bit_generator.state
                    upstream.bit_generator.state = previous

    return IsolatedQNSPSA(
        fidelity=fidelity,
        **options.model_dump(exclude={"fidelity_shots", "seed"}),
    )
