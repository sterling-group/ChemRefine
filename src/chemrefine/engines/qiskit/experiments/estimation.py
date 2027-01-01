"""Termwise Runtime estimation and optional verification of a diagonal Pauli symmetry.

Only Z-basis observables are conditioned. Other bases cannot reveal whether a
particular shot had the expected Z parity. All arithmetic uses logical labels.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

from chemrefine.engines.qiskit.artifacts.bundles import QuantumBundle
from chemrefine.engines.qiskit.components.estimator_execution import normalize_estimator
from chemrefine.engines.qiskit.components.runtime_options import RuntimeEstimatorOptions
from chemrefine.engines.qiskit.experiment_outputs import ExperimentResult, register_experiment
from chemrefine.engines.qiskit.experiments.measurement import (
    MeasurementOptions,
    MolecularPauliInput,
    measurement_group_count,
)
from chemrefine.engines.qiskit.options import ComponentSelection
from chemrefine.errors import ConfigError

_MAX_VERIFICATION_QUBITS = 20


class ZVerification(BaseModel):
    """Logical Z symmetry and the expected eigenvalue of the ideal preparation."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    pauli: str = Field(pattern=r"^[IZ]*Z[IZ]*$", max_length=_MAX_VERIFICATION_QUBITS)
    sector: StrictInt

    @model_validator(mode="after")
    def _sector(self) -> Self:
        """A Pauli eigenvalue has exactly two possible signs."""
        if self.sector not in (-1, 1):
            raise ValueError("z_verification sector must be -1 or +1")
        return self

    def product(self, label: str) -> str:
        """Multiply two diagonal strings without phases, cancelling repeated Zs."""
        return "".join("I" if a == b else "Z" for a, b in zip(label, self.pauli, strict=True))

    def check_state(self, circuit: Any) -> None:
        """Check the small logical state before opening a Runtime resource."""
        from qiskit import transpile
        from qiskit.quantum_info import Pauli, Statevector

        if circuit.num_qubits != len(self.pauli) or circuit.num_parameters or circuit.num_clbits:
            raise ConfigError("Z verification requires a matching bound unitary preparation")
        # Decompose composite evolution gates to avoid materializing a full
        # 2**n by 2**n unitary. Keep the check independent of device layout.
        logical = transpile(circuit, basis_gates=["rz", "sx", "x", "cx"], optimization_level=0)
        if "reset" in logical.count_ops():
            raise ConfigError("Z verification requires a unitary circuit without reset")
        ideal = Statevector.from_instruction(logical).expectation_value(Pauli(self.pauli))
        if not math.isfinite(abs(ideal)) or abs(ideal - self.sector) > 1e-8:
            raise ConfigError("ideal preparation is outside the requested z_verification sector")


def _runtime(selection: ComponentSelection) -> RuntimeEstimatorOptions:
    """Make all sampling and mitigation settings explicit before preview or execution."""
    if selection.name != "ibm_runtime":
        raise ValueError("pauli_estimation requires the ibm_runtime estimator")
    runtime = RuntimeEstimatorOptions.model_validate(selection.options)
    return normalize_estimator(runtime)


class EstimationExperimentOptions(MolecularPauliInput):
    """Estimate Pauli expectations in a single Runtime publication per structure."""

    estimator: ComponentSelection
    z_verification: ZVerification | None = None

    @model_validator(mode="after")
    def _preflight(self) -> Self:
        """Validate known observables now and linked Hamiltonians once resolved."""
        runtime = _runtime(self.estimator)
        if self.circuit_path != "<source>" or self.observable != {"I": 1.0}:
            self.labels(runtime)
        return self

    def labels(self, runtime: RuntimeEstimatorOptions) -> tuple[str, ...]:
        """Plan unique nonidentity moments and enforce the per-publication limit."""
        terms = {p for p, c in self.observable.items() if c and set(p) != {"I"}}
        if not terms:
            raise ValueError("pauli_estimation needs a nonconstant observable")
        check = self.z_verification
        if check:
            if len(check.pauli) != len(next(iter(terms))):
                raise ValueError("z_verification Pauli width must match the observable")
            if any(
                sum(a in "XY" and b == "Z" for a, b in zip(p, check.pauli, strict=True)) % 2
                for p in terms
            ):
                raise ValueError("z_verification must commute with every observable term")
            diagonal = [p for p in terms if set(p) <= {"I", "Z"}]
            if not diagonal:
                raise ValueError("z_verification requires at least one diagonal term")
            terms.add(check.pauli)
            terms.update(check.product(p) for p in diagonal if p != check.pauli)
        if len(terms) > MeasurementOptions().max_terms:
            raise ValueError("observable and verification exceed measurement max_terms")
        if len(terms) * (runtime.default_shots or 0) > runtime.max_nominal_shots:
            raise ValueError("Pauli moments exceed Runtime max_nominal_shots")
        return tuple(sorted(terms))

    def plan(self) -> tuple[RuntimeEstimatorOptions, tuple[str, ...], int]:
        """Count the same logical measurement bases as the executor without an SDK."""
        runtime = _runtime(self.estimator)
        labels = self.labels(runtime)
        bases = measurement_group_count(dict.fromkeys(labels, 1.0), MeasurementOptions())
        return runtime, labels, bases


def acquisition(
    runtime: RuntimeEstimatorOptions, labels: tuple[str, ...], bases: int
) -> dict[str, Any]:
    """Separate vector-PUB accounting from grouped measurements and TREX calibration."""
    shots = runtime.default_shots
    if shots is None:
        raise ValueError("missing default_shots")
    factors = list(runtime.zne.noise_factors) if runtime.zne_enabled else []
    calibration = shots if runtime.trex_enabled else 0
    return {
        "trex": runtime.trex_enabled,
        "zne": runtime.zne_enabled,
        "twirling_randomizations": (
            runtime.twirling.num_randomizations
            if runtime.twirling.enable_gates or runtime.twirling.enable_measure
            else 1
        ),
        "noise_factors": factors,
        "nominal_shots": shots * len(labels),
        "measurement_bases": bases,
        "shots_per_basis": shots,
        "calibration_shots": calibration,
        "shots": shots * bases * (len(factors) or 1) + calibration,
    }


def estimates(
    options: EstimationExperimentOptions,
    values: Mapping[str, float],
    offsets: Mapping[str, float] | None,
) -> dict[str, Any]:
    """Condition diagonal moments after mitigation, then restore molecular offsets once."""
    check = options.z_verification
    identity = "I" * len(next(iter(values)))
    moments = {**values, identity: 1.0}
    terms = {p: c for p, c in options.observable.items() if c}
    direct = math.fsum(c * moments[p] for p, c in terms.items())
    weight = None
    if check:
        weight = (1 + check.sector * moments[check.pauli]) / 2
        if not math.isfinite(weight) or weight <= 1e-8:
            raise ValueError("vanishing or invalid Z sector weight")
        # Read all products from the original moments. Mitigated weights may
        # exceed one, so retain the observed ratio without clipping.
        moments = {
            p: (moments[p] + check.sector * moments[check.product(p)]) / (2 * weight)
            if set(p) <= {"I", "Z"}
            else moments[p]
            for p in terms
        }
    verified = math.fsum(c * moments[p] for p, c in terms.items())
    if not math.isfinite(verified) or not math.isfinite(direct):
        raise ValueError("nonfinite Pauli estimate")
    result: dict[str, Any] = {
        "z_verification": check.model_dump() if check else None,
        "sector_weight": weight,
        "expectation": verified,
        "unverified_expectation": direct,
        # Terms share shots and calibrations. Marginal standard deviations
        # are insufficient to compute the uncertainty of the conditioned sum.
        "standard_error": None,
        "units": "observable_coefficient_units",
    }
    if offsets is not None:
        result.update(
            units="hartree",
            energy_offsets=dict(offsets),
            active_energy_hartree=verified,
            total_energy_hartree=math.fsum([verified, *offsets.values()]),
            unverified_total_energy_hartree=math.fsum([direct, *offsets.values()]),
        )
    return result


def validate_estimation(bundle: QuantumBundle, settings: Mapping[str, Any]) -> None:
    """Recompute the reported energies and shot counts without SDKs or provider access."""
    raw = dict(settings)
    offsets = raw.pop("energy_offsets", None)
    options = EstimationExperimentOptions.model_validate(raw)
    runtime, labels, bases = options.plan()
    metadata = bundle.metadata
    for key in ("moments", "term_stds"):
        values = bundle.arrays[key]
        if values.shape != (len(labels),) or values.dtype.kind != "f":
            raise ValueError(f"invalid estimator {key}")
    if np.any(bundle.arrays["term_stds"] < 0):
        raise ValueError("negative estimator uncertainty")
    moments = dict(zip(labels, bundle.arrays["moments"].tolist(), strict=True))
    expected = {
        "labels": list(labels),
        **acquisition(runtime, labels, bases),
        **estimates(options, moments, offsets),
    }
    for key, value in expected.items():
        if type(metadata[key]) is not type(value) or metadata[key] != value:
            raise ValueError(f"estimator {key} disagrees with configuration or moments")
    jobs = metadata["provider_job_ids"]
    backend = metadata["provider_backend"]
    if (
        not isinstance(jobs, list)
        or len(jobs) != 1
        or not isinstance(jobs[0], str)
        or not jobs[0]
        or (runtime.retrieve_job_ids and tuple(jobs) != runtime.retrieve_job_ids)
        or not isinstance(backend, str)
        or not backend
        or (runtime.backend_name and backend != runtime.backend_name)
    ):
        raise ValueError("invalid Runtime estimator provenance")


@register_experiment(
    "pauli_estimation",
    EstimationExperimentOptions,
    operation="properties",
    kind="pauli_estimation",
    validator=validate_estimation,
    requires=frozenset({"estimator"}),
)
def estimation_experiment(
    *, options: EstimationExperimentOptions, **context: Any
) -> ExperimentResult:
    """Run one mapped vector estimator and retain its termwise results for recovery."""
    from chemrefine.engines.qiskit.components.estimator_execution import run_estimation

    source = context.get("molecular_source")
    circuit = options.preparation(source)
    runtime, labels, _ = options.plan()
    if options.z_verification:
        options.z_verification.check_state(circuit)
    if 16 * len(labels) > context["max_output_bytes"]:
        raise ConfigError("Pauli moments and uncertainties exceed max_output_bytes")
    data = run_estimation(circuit, labels, runtime, device=context["device"])
    arrays = {k: np.asarray(data.pop(k), dtype=float) for k in ("moments", "term_stds")}
    result = estimates(
        options,
        dict(zip(labels, arrays["moments"].tolist(), strict=True)),
        source["energy_offsets"] if source is not None else None,
    )
    return ExperimentResult(
        kind="pauli_estimation", arrays=arrays, metadata={**data, **result, "labels": list(labels)}
    )
