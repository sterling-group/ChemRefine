"""Local estimator and sampler providers, Aer diagnostics and logical observables."""

from __future__ import annotations

import json
import sys
import warnings
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from threading import Lock
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from chemrefine.engines.api import BackendRequirement
from chemrefine.engines.qiskit.context import EstimatorResource, SamplerResource
from chemrefine.engines.qiskit.registry import ESTIMATORS, SAMPLERS
from chemrefine.errors import ConfigError
from chemrefine.hardware_access import bind_hardware_context


def aer_build_identity() -> str:
    """Describe the installed wheel or Conda build without importing an optional SDK."""
    try:
        installed = version("qiskit-aer")
    except PackageNotFoundError:
        installed = "unknown"
    record = next((Path(sys.prefix) / "conda-meta").glob("qiskit-aer-*.json"), None)
    build = "pip/source (compiled variant not recorded)"
    if record is not None:
        try:
            build = str(json.loads(record.read_text())["build"])
        except (OSError, ValueError, KeyError):
            build = "unknown Conda build"
    return f"qiskit-aer={installed}; build={build}"


@dataclass(frozen=True)
class AerRun:
    """Wrap only an owned backend's public run method, retaining its BackendV2 identity."""

    backend: Any
    method: str
    device: str
    precision: str

    def failure(self, status: str) -> ConfigError:
        """Keep original provider status and give method-specific remediation."""
        advice = "Verify the requested method with this Aer build; no fallback was performed."
        if self.method == "tensor_network" and self.device == "cuda":
            advice += (
                " For affected GPU tensor-network jobs, explicitly select statevector or "
                "density_matrix within its memory budget; inspect the CUDA/cuTensorNet stack."
            )
        return ConfigError(
            f"Aer simulation failed (method={self.method}, device={self.device}, "
            f"precision={self.precision}; {aer_build_identity()}): {status}. {advice}"
        )

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Dispatch through the backend class, avoiding a bound-method pickle cycle."""
        try:
            job = type(self.backend).run(self.backend, *args, **kwargs)
        except Exception as exc:
            raise self.failure(str(exc)) from exc
        return CheckedAerJob(job, self)


@dataclass(frozen=True)
class CheckedAerJob:
    """Delegate job control while checking both job-level and experiment-level success."""

    job: Any
    context: AerRun

    def __getattr__(self, name: str) -> Any:
        """Preserve cancellation, status and other provider job operations."""
        return getattr(self.job, name)

    def result(self, *args: Any, **kwargs: Any) -> Any:
        """Raise the original failed Aer status before counts or memory are decoded."""
        try:
            result = self.job.result(*args, **kwargs)
        except Exception as exc:
            raise self.context.failure(str(exc)) from exc
        failures = [
            str(getattr(experiment, "status", "experiment reported failure"))
            for experiment in getattr(result, "results", ())
            if not experiment.success
        ]
        if not getattr(result, "success", False) or failures:
            status = str(getattr(result, "status", "backend returned no successful result"))
            raise self.context.failure("; ".join([status, *failures]))
        return result


SimulationPrecision = Literal["single", "double"]
AerShotMethod = Literal[
    "automatic",
    "statevector",
    "density_matrix",
    "matrix_product_state",
    "tensor_network",
]


class StatevectorEstimatorOptions(BaseModel):
    """Options for the exact local statevector estimator."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    default_precision: float = Field(0.0, ge=0)
    seed: int | None = None


class BasicBackendEstimatorOptions(BaseModel):
    """Shot-based options for Qiskit's bundled BasicSimulator backend."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    backend_name: str = "basic_simulator"
    default_precision: float = Field(0.015625, gt=0)
    abelian_grouping: bool = True
    seed_simulator: int | None = None
    optimization_level: int = Field(1, ge=0, le=3)


class AerStatevectorEstimatorOptions(BaseModel):
    """Options for Aer expectation values calculated from a statevector."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    default_precision: float = Field(0.0, ge=0)
    seed_simulator: int | None = None
    simulation_precision: SimulationPrecision = "double"
    optimization_level: int = Field(1, ge=0, le=3)
    seed_transpiler: int | None = None


class AerShotsEstimatorOptions(BaseModel):
    """Options for finite-shot measurements performed by AerSimulator."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    method: AerShotMethod = "automatic"
    default_precision: float = Field(0.015625, gt=0)
    abelian_grouping: bool = True
    seed_simulator: int | None = None
    simulation_precision: SimulationPrecision = "double"
    optimization_level: int = Field(1, ge=0, le=3)
    seed_transpiler: int | None = None
    noise_model: dict[str, Any] | None = None


@ESTIMATORS.register("statevector", StatevectorEstimatorOptions)
def build_statevector_estimator(
    *,
    options: StatevectorEstimatorOptions,
    device: Literal["cpu", "cuda"] = "cpu",
    cores: int = 1,
) -> EstimatorResource:
    """Build Qiskit's deterministic local BaseEstimatorV2 implementation."""
    from qiskit.primitives import StatevectorEstimator

    if device != "cpu":
        raise ConfigError("qiskit estimator 'statevector' supports device: cpu only")
    return EstimatorResource(
        StatevectorEstimator(
            default_precision=options.default_precision,
            seed=options.seed,
        )
    )


@ESTIMATORS.register("basic_backend", BasicBackendEstimatorOptions)
def build_basic_backend_estimator(
    *,
    options: BasicBackendEstimatorOptions,
    device: Literal["cpu", "cuda"] = "cpu",
    cores: int = 1,
) -> EstimatorResource:
    """Wrap Qiskit's dependency-free BasicSimulator in BackendEstimatorV2."""
    from qiskit.primitives import BackendEstimatorV2
    from qiskit.providers.basic_provider import BasicProvider
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

    if device != "cpu":
        raise ConfigError("qiskit estimator 'basic_backend' supports device: cpu only")
    backend = BasicProvider().get_backend(options.backend_name)
    estimator = BackendEstimatorV2(
        backend=backend,
        options={
            "default_precision": options.default_precision,
            "abelian_grouping": options.abelian_grouping,
            "seed_simulator": options.seed_simulator,
        },
    )
    return EstimatorResource(
        estimator,
        transpiler=generate_preset_pass_manager(
            backend=backend,
            optimization_level=options.optimization_level,
        ),
    )


def build_aer_backend(
    *,
    method: AerShotMethod | Literal["statevector"],
    device: Literal["cpu", "cuda"],
    cores: int,
    simulation_precision: SimulationPrecision,
    noise_model: dict[str, Any] | None = None,
) -> Any:
    """Build an AerSimulator shared by estimator and sampler providers lazily."""
    from qiskit_aer import AerError, AerSimulator

    backend_options: dict[str, Any] = {
        "method": method,
        "device": {"cpu": "CPU", "cuda": "GPU"}[device],
        "precision": simulation_precision,
        "max_parallel_threads": cores,
    }
    if noise_model is not None:
        from qiskit_aer.noise import NoiseModel

        try:
            # Aer 0.17 retains this serialized-model boundary but deprecates the
            # constructor.  Keep the suppression narrow; the <0.18 dependency cap
            # prevents a silent removal before this adapter is migrated.
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=r".*from_dict.*deprecated.*",
                    category=DeprecationWarning,
                )
                backend_options["noise_model"] = NoiseModel.from_dict(noise_model)
        except (AerError, TypeError, ValueError) as exc:
            raise ConfigError(f"invalid qiskit Aer noise_model: {exc}") from exc
    try:
        backend = AerSimulator(**backend_options)
        requested_device = backend_options["device"]
        available_devices = backend.available_devices()
        available_methods = backend.available_methods()
    except (AerError, TypeError, ValueError) as exc:
        raise ConfigError(f"cannot configure qiskit Aer simulator: {exc}") from exc
    if requested_device not in available_devices:
        raise ConfigError(
            f"qiskit Aer device {requested_device!r} is unavailable "
            f"(available: {list(available_devices)}); install a compatible Aer GPU package "
            "or set device: cpu"
        )
    if method not in available_methods:
        raise ConfigError(
            f"qiskit Aer method {method!r} is unavailable in this Aer installation "
            f"(available: {list(available_methods)})"
        )
    # Keep an actual AerSimulator: EstimatorV2.from_backend preserves this instance.
    backend.run = AerRun(backend, method, device, simulation_precision)
    return backend


def _preset_pass_manager(
    backend: Any,
    *,
    optimization_level: int,
    seed_transpiler: int | None,
) -> Any:
    """Build the transpiler shared by both Aer estimator resources."""
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

    options: dict[str, Any] = {
        "backend": backend,
        "optimization_level": optimization_level,
    }
    if seed_transpiler is not None:
        options["seed_transpiler"] = seed_transpiler
    return generate_preset_pass_manager(**options)


@ESTIMATORS.register(
    "aer_statevector",
    AerStatevectorEstimatorOptions,
    capabilities=frozenset({"cuda"}),
    backend_requirement=BackendRequirement(extra="qiskit-aer", import_name="qiskit_aer"),
)
def build_aer_statevector_estimator(
    *,
    options: AerStatevectorEstimatorOptions,
    device: Literal["cpu", "cuda"] = "cpu",
    cores: int = 1,
) -> EstimatorResource:
    """Build Aer's statevector expectation-value EstimatorV2."""
    from qiskit_aer.primitives import EstimatorV2

    backend = build_aer_backend(
        method="statevector",
        device=device,
        cores=cores,
        simulation_precision=options.simulation_precision,
    )
    run_options = (
        {"seed_simulator": options.seed_simulator} if options.seed_simulator is not None else {}
    )
    estimator = EstimatorV2.from_backend(
        backend,
        options={
            "default_precision": options.default_precision,
            "run_options": run_options,
        },
    )
    return EstimatorResource(
        estimator,
        transpiler=_preset_pass_manager(
            backend,
            optimization_level=options.optimization_level,
            seed_transpiler=options.seed_transpiler,
        ),
    )


@ESTIMATORS.register(
    "aer_shots",
    AerShotsEstimatorOptions,
    capabilities=frozenset({"cuda"}),
    backend_requirement=BackendRequirement(extra="qiskit-aer", import_name="qiskit_aer"),
)
def build_aer_shots_estimator(
    *,
    options: AerShotsEstimatorOptions,
    device: Literal["cpu", "cuda"] = "cpu",
    cores: int = 1,
) -> EstimatorResource:
    """Build a finite-shot BackendEstimatorV2 around AerSimulator."""
    from qiskit.primitives import BackendEstimatorV2

    backend = build_aer_backend(
        method=options.method,
        device=device,
        cores=cores,
        simulation_precision=options.simulation_precision,
        noise_model=options.noise_model,
    )
    estimator = BackendEstimatorV2(
        backend=backend,
        options={
            "default_precision": options.default_precision,
            "abelian_grouping": options.abelian_grouping,
            "seed_simulator": options.seed_simulator,
        },
    )
    return EstimatorResource(
        estimator,
        transpiler=_preset_pass_manager(
            backend,
            optimization_level=options.optimization_level,
            seed_transpiler=options.seed_transpiler,
        ),
    )


class StatevectorSamplerOptions(BaseModel):
    """Seeded ideal sampling using Qiskit's reference statevector simulator."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    seed: int | None = None


class BackendSamplerOptions(BaseModel):
    """Reproducible simulation and compilation settings for the basic sampler."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    seed_simulator: int | None = None
    seed_transpiler: int | None = None
    optimization_level: int = Field(1, ge=0, le=3)


class AerSamplerOptions(BackendSamplerOptions):
    """Aer sampling with a declared simulation method and optional noise model."""

    method: Literal[
        "automatic", "statevector", "density_matrix", "matrix_product_state", "tensor_network"
    ] = "automatic"
    simulation_precision: Literal["single", "double"] = "double"
    noise_model: dict[str, object] | None = None


@SAMPLERS.register("statevector", StatevectorSamplerOptions)
def build_statevector_sampler(
    *, options: StatevectorSamplerOptions, device: Literal["cpu", "cuda"] = "cpu", cores: int = 1
) -> SamplerResource:
    """Build an ideal terminal sampler without an additional provider dependency."""
    del cores
    if device != "cpu":
        raise ConfigError("qiskit sampler 'statevector' supports device: cpu only")
    from qiskit.primitives import StatevectorSampler

    generator = np.random.default_rng(options.seed)

    def set_seed(seed: int) -> None:
        """Reset the owned public generator to the session's independent child stream."""
        generator.bit_generator.state = np.random.default_rng(seed).bit_generator.state

    return SamplerResource(StatevectorSampler(seed=generator), set_sampling_seed=set_seed)


@SAMPLERS.register("basic_backend", BackendSamplerOptions)
def build_basic_sampler(
    *, options: BackendSamplerOptions, device: Literal["cpu", "cuda"] = "cpu", cores: int = 1
) -> SamplerResource:
    """Wrap the bundled basic simulator in the V2 sampler interface."""
    del cores
    if device != "cpu":
        raise ConfigError("qiskit sampler 'basic_backend' supports device: cpu only")
    from qiskit.primitives import BackendSamplerV2
    from qiskit.providers.basic_provider import BasicSimulator
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

    backend = BasicSimulator()
    sampler = BackendSamplerV2(backend=backend, options={"seed_simulator": options.seed_simulator})
    return SamplerResource(
        sampler,
        set_sampling_seed=lambda seed: setattr(sampler.options, "seed_simulator", seed),
        transpiler=generate_preset_pass_manager(
            backend=backend,
            optimization_level=options.optimization_level,
            seed_transpiler=options.seed_transpiler,
        ),
    )


@SAMPLERS.register(
    "aer",
    AerSamplerOptions,
    capabilities=frozenset({"cuda"}),
    backend_requirement=BackendRequirement(extra="qiskit-aer", import_name="qiskit_aer"),
)
def build_aer_sampler(
    *, options: AerSamplerOptions, device: Literal["cpu", "cuda"] = "cpu", cores: int = 1
) -> SamplerResource:
    """Use actual Aer shots and preserve logical measurement wiring when compiling."""
    from qiskit.primitives import BackendSamplerV2
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

    # Share Aer method/device/noise validation with the existing estimator provider.
    validated = AerShotsEstimatorOptions(**options.model_dump())
    backend = build_aer_backend(
        method=validated.method,
        device=device,
        cores=cores,
        simulation_precision=validated.simulation_precision,
        noise_model=validated.noise_model,
    )
    sampler = BackendSamplerV2(backend=backend, options={"seed_simulator": options.seed_simulator})
    return SamplerResource(
        sampler,
        set_sampling_seed=lambda seed: setattr(sampler.options, "seed_simulator", seed),
        transpiler=generate_preset_pass_manager(
            backend=backend,
            optimization_level=options.optimization_level,
            seed_transpiler=options.seed_transpiler,
        ),
    )


def logical_estimator(resource: EstimatorResource, *, max_publications: int) -> Any:
    """Compile every generated publication, including gradient ancillas, once.

    The adapter preserves parameter binding order and broadcasts of observables.
    It does not own the provider lifecycle; callers keep the resource open.
    """
    from qiskit.primitives import BaseEstimatorV2
    from qiskit.primitives.containers.estimator_pub import EstimatorPub
    from qiskit.quantum_info import SparsePauliOp

    # QGT and its nested gradients use SDK thread pools. Carry the original
    # invocation's permission only across the estimator submission boundary.
    @bind_hardware_context
    def submit(prepared: Any) -> Any:
        """Submit through the provider with its original limits and permission checks."""
        return resource.estimator.run(prepared)

    class LogicalEstimator(BaseEstimatorV2):  # type: ignore[misc]
        """A provider-transparent publication budget and logical-to-physical boundary."""

        def __init__(self) -> None:
            """Start a fresh workload counter for one scientific experiment."""
            self.publications = 0
            self.default_precision = getattr(resource.estimator, "default_precision", None)
            self._budget_lock = Lock()

        def run(self, pubs: Any, *, precision: float | None = None) -> Any:
            """Map each observable with the layout of its own compiled circuit."""
            prepared = [EstimatorPub.coerce(pub, precision) for pub in pubs]
            count = sum(pub.size for pub in prepared)
            with self._budget_lock:
                if self.publications + count > max_publications:
                    raise ConfigError("quantum execution exceeds max_publications")
                self.publications += count
            if resource.transpiler is not None:
                compiled = []
                for pub in prepared:
                    circuit = resource.transpiler.run(
                        pub.circuit, **(resource.transpiler_options or {})
                    )
                    try:
                        parameters = pub.parameter_values.as_array(circuit.parameters)
                    except ValueError as exc:
                        raise ConfigError(
                            "transpilation changed the logical parameter set"
                        ) from exc
                    observables = np.empty(pub.observables.shape, dtype=object)
                    for index in np.ndindex(pub.observables.shape):
                        terms = pub.observables[index]
                        operator = SparsePauliOp.from_list(list(terms.items()))
                        observables[index] = operator.apply_layout(circuit.layout)
                    compiled.append((circuit, observables, parameters, pub.precision))
                prepared = compiled
            return submit(prepared)

    return LogicalEstimator()
