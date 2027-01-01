"""Execute one journaled Runtime estimator PUB and verify its returned sampling plan."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from chemrefine.engines.qiskit.components.runtime import build_runtime_resource
from chemrefine.engines.qiskit.components.runtime_options import RuntimeEstimatorOptions
from chemrefine.errors import ConfigError


def normalize_estimator(runtime: RuntimeEstimatorOptions) -> RuntimeEstimatorOptions:
    """Resolve fixed-shot execution and twirling identically for YAML and direct callers."""
    shots = runtime.default_shots
    if runtime.implementation != "executor" or shots is None:
        raise ValueError("pauli_estimation requires implementation: executor and default_shots")
    if len(runtime.retrieve_job_ids) > 1:
        raise ValueError("pauli_estimation retrieves exactly one Runtime job")
    if runtime.pec.enable or runtime.noise_learning.enabled:
        raise ValueError("pauli_estimation supports TREX and gate-folding ZNE only")
    zne = runtime.zne
    if runtime.zne_enabled and (
        zne.extrapolator != ("linear",)
        or zne.extrapolated_noise_factors != (0,)
        or len(zne.noise_factors) < 3
    ):
        raise ValueError("use linear ZNE at zero with at least three noise factors")
    twirl = runtime.twirling
    gates = twirl.enable_gates if twirl.enable_gates is not None else runtime.resilience_level == 2
    measure = runtime.trex_enabled or (
        twirl.enable_measure if twirl.enable_measure is not None else runtime.resilience_level >= 1
    )
    settings: dict[str, Any] = {"enable_gates": gates, "enable_measure": measure}
    if gates or measure:
        # Avoid implicit SDK rounding of a requested shot budget. Prefer 32
        # randomizations if the caller leaves both counts unspecified.
        requested, per_draw = twirl.num_randomizations, twirl.shots_per_randomization
        if requested == "auto":
            count = (
                max(i for i in range(1, 33) if shots % i == 0)
                if per_draw == "auto"
                else shots // per_draw
            )
        else:
            count = requested
        if not count:
            raise ValueError("twirling requires at least one complete randomization")
        size = shots // count if per_draw == "auto" else per_draw
        if count * size != shots or (runtime.trex_enabled and count < 2):
            raise ValueError(
                "twirling must exactly divide default_shots and TREX needs multiple randomizations"
            )
        settings.update(num_randomizations=count, shots_per_randomization=size)
    return runtime.model_copy(update={"twirling": twirl.model_copy(update=settings)})


def _check_program(inputs: Any, bases: int, scales: int, trex: bool, shots: int) -> tuple[int, int]:
    """Read actual per-item dimensions from a local program or remote v2 job inputs."""
    # Local jobs expose the program itself. Retrieved parameters may contain
    # a decoded QuantumProgram or its serialized executor representation.
    program = inputs["quantum_program"] if isinstance(inputs, Mapping) else inputs
    if isinstance(program, Mapping):
        repetitions = program["shots"]
        shapes = [tuple(item["shape"]) for item in program["items"]]
    else:
        repetitions = program.shots
        shapes = [tuple(item.shape) for item in program.items]
    if type(repetitions) is not int or repetitions < 1 or shots % repetitions:
        raise ConfigError("Runtime program has invalid shots per randomization")
    randomizations = shots // repetitions
    expected: list[tuple[int, ...]] = [(randomizations, bases)] * scales
    if trex:
        # Runtime appends one calibration item shared across all Pauli moments.
        expected.append((randomizations,))
    if shapes != expected or any(type(n) is not int for shape in shapes for n in shape):
        raise ConfigError("Runtime program dimensions disagree with the estimator shot plan")
    return repetitions * sum(math.prod(shape) for shape in shapes), randomizations


def _numbers(values: Any, shape: tuple[int, ...], field: str) -> NDArray[np.float64]:
    """Require real finite provider arrays of the exact PUB shape."""
    array = np.asarray(values)
    if array.shape != shape or array.dtype.kind not in "fiu" or not np.isfinite(array).all():
        raise ConfigError(f"invalid Runtime estimator {field}")
    return array.astype(float)


def _verified_result(
    batch: Any,
    result: Any,
    options: RuntimeEstimatorOptions,
    backend: str,
    terms: int,
    bases: int,
    shots: int,
) -> dict[str, Any]:
    """Check actual mitigation, backend, uncertainty and expanded program cost."""
    (job,) = batch.jobs
    (pub,) = result
    (metadata,) = result.metadata["jobs"]
    (job_id,) = batch.job_ids
    if (
        not isinstance(job_id, str)
        or not job_id
        or not isinstance(backend, str)
        or not backend
        or job.backend().name != backend
    ):
        raise ConfigError("Runtime estimator returned an invalid job or backend")
    trex, zne = options.trex_enabled, options.zne_enabled
    flags = metadata["options"]["resilience"]
    if (
        flags["measure_mitigation"] is not trex
        or flags["zne_mitigation"] is not zne
        or flags["pec_mitigation"] is not False
        or metadata["shots"] != shots
    ):
        raise ConfigError("Runtime estimator did not apply the requested mitigation or shots")
    factors = list(options.zne.noise_factors) if zne else []
    if zne:
        fit = flags["zne"]
        selected = np.asarray(pub.metadata["resilience"]["zne"]["extrapolators"])
        if (
            fit["amplifier"] != options.zne.amplifier
            or list(fit["noise_factors"]) != factors
            or selected.shape != (terms,)
            or not np.all(selected == "linear")
        ):
            raise ConfigError("Runtime estimator did not apply the requested gate-folding fit")
        _numbers(pub.data.evs_noise_factors, (terms, len(factors)), "noise-factor moments")
    expanded, randomizations = _check_program(job.inputs, bases, len(factors) or 1, trex, shots)
    actual = metadata["options"]["twirling"]
    twirl = options.twirling
    gates, measure = twirl.enable_gates, twirl.enable_measure
    count = twirl.num_randomizations if gates or measure else 1
    if (
        actual["enable_gates"] is not gates
        or actual["enable_measure"] is not measure
        or randomizations != count
    ):
        raise ConfigError("Runtime estimator twirling differs from the requested plan")
    moments = _numbers(pub.data.evs, (terms,), "moments")
    errors = _numbers(pub.data.stds, (terms,), "standard errors")
    if np.any(errors < 0):
        raise ConfigError("Runtime estimator returned a negative standard error")
    return {
        "moments": moments.tolist(),
        "term_stds": errors.tolist(),
        "provider_job_ids": [job_id],
        "provider_backend": backend,
        "nominal_shots": terms * shots,
        "shots": expanded,
        "calibration_shots": shots if trex else 0,
        "measurement_bases": bases,
        "shots_per_basis": shots,
        "twirling_randomizations": randomizations,
        "noise_factors": factors,
        "trex": trex,
        "zne": zne,
    }


def run_estimation(
    circuit: Any, labels: tuple[str, ...], options: RuntimeEstimatorOptions, *, device: str
) -> dict[str, Any]:
    """Measure distinct nonidentity terms on one bound logical preparation.

    Each term is a separate observable within one PUB so compatible terms
    share samples. The caller owns coefficients, scalar offsets and any
    symmetry verification. Only the existing Runtime adapter submits work.
    """
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import PauliList, SparsePauliOp

    if not isinstance(circuit, QuantumCircuit) or circuit.num_clbits or circuit.num_parameters:
        raise ConfigError("estimation requires a bound circuit without classical registers")
    if any(
        isinstance(value, (float, complex)) and not np.isfinite(value)
        for instruction in circuit.data
        for value in instruction.operation.params
    ):
        raise ConfigError("estimation requires finite circuit parameters")
    if (
        not labels
        or any(
            not isinstance(label, str)
            or len(label) != circuit.num_qubits
            or set(label) - set("IXYZ")
            or not set(label) - {"I"}
            for label in labels
        )
        or len(set(labels)) != len(labels)
    ):
        raise ConfigError(
            "estimation requires distinct nonidentity Pauli labels matching the circuit"
        )
    try:
        options = normalize_estimator(options)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    shots = cast(int, options.default_shots)
    if len(labels) * shots > options.max_nominal_shots:
        raise ConfigError("estimation exceeds max_nominal_shots")

    bases = len(PauliList(list(labels)).group_commuting(qubit_wise=True))
    resource = build_runtime_resource(options, kind="estimator", device=device)
    with resource as estimator:
        if resource.transpiler is None:
            raise ConfigError("Runtime estimator requires a target transpiler")
        physical = resource.transpiler.run(circuit, **(resource.transpiler_options or {}))
        if options.zne_enabled and not {"cx", "cy", "cz", "ecr", "swap"}.intersection(
            physical.count_ops()
        ):
            raise ConfigError("gate folding requires a supported physical two-qubit gate")
        mapped = [SparsePauliOp(label).apply_layout(physical.layout) for label in labels]
        batch = estimator.run([(physical, mapped)])
        result = batch.result()
        try:
            return _verified_result(
                batch, result, options, estimator.backend.name, len(labels), bases, shots
            )
        except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ConfigError("incomplete Runtime estimator result or program metadata") from exc
