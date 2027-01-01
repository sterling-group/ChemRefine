"""Read-only, paginated Qiskit results for the existing ChemRefine GUI."""

from __future__ import annotations

import math
from typing import Any, cast

from chemrefine import pipeline
from chemrefine.config import load_config
from chemrefine.engines._script.output import parse_output
from chemrefine.engines.api import plan_inputs
from chemrefine.engines.qiskit.artifacts.bundles import QuantumBundle, read_bundle
from chemrefine.engines.qiskit.artifacts.state_io import artifact_references
from chemrefine.engines.qiskit.engine import QiskitEngine
from chemrefine.engines.qiskit.experiment import EXPERIMENTS, ReportOptions
from chemrefine.engines.qiskit.options import QiskitOptions
from chemrefine.engines.qiskit.registry import ALGORITHMS
from chemrefine.errors import CacheError, ChemRefineError, ConfigError
from chemrefine.ids import structure_artifact_path
from chemrefine.inspection import inspect_step
from chemrefine.state import StepContext, Structure

# Never send raw options, provider records, free-form metadata or array payloads.
_FIELDS = (
    ("total_energy_hartree", "Total energy", "Eh"),
    ("electronic_energy_hartree", "Electronic energy", "Eh"),
    ("energy_error_hartree", "Energy error", "Eh"),
    ("active_energy_hartree", "Active energy", "Eh"),
    ("raw_energy", "Raw energy", "Eh"),
    ("reconstructed_energy", "Reconstructed energy", "Eh"),
    ("sector_weight", "Sector weight", ""),
    ("shots", "Total shots", "shots"),
    ("total_shots", "Total shots", "shots"),
    ("production_shots", "Production shots", "shots"),
    ("raw_shots", "Raw shots", "shots"),
    ("accepted_shots", "Retained shots", "shots"),
    ("retained_percent", "Acceptance", "%"),
    ("input_shots", "Input shots", "shots"),
    ("valid_shots", "Particle-valid shots", "shots"),
    ("num_settings", "Measurement settings", ""),
    ("num_qubits", "Circuit width", "qubits"),
    ("num_pauli_terms", "Pauli terms", ""),
    ("converged", "Converged", ""),
    ("optimizer_evaluations", "Optimizer evaluations", ""),
    ("runtime_seconds", "Solver time", "s"),
    ("original_qubits", "Original width", "qubits"),
    ("cut_count", "Cuts", ""),
    ("subexperiments", "Subexperiments", ""),
    ("iterations", "Iterations", ""),
    ("objective", "Fit objective", ""),
    ("system_qubits", "System width", "qubits"),
    ("logical_qubits_including_phase_register", "Logical width with phase register", "qubits"),
    (
        "provider_logical_qubits_including_system_and_phase",
        "Logical width with system and phase",
        "qubits",
    ),
    ("provider_toffoli_total_single_run", "Toffoli gates per run", ""),
    ("physical_qubits", "Physical width", "qubits"),
    ("normalization_hartree", "Normalization", "Eh"),
    ("controlled_walk_queries", "Controlled walk queries", ""),
    ("runtime_seconds_lower_bound", "Runtime lower bound", "s"),
    ("meets_failure_budget_at_runtime_lower_bound", "Within failure budget at lower bound", ""),
)


def _metrics(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Expose only finite scalars with known labels and explicit energy conventions."""
    fields = []
    if "expectation" in data:
        unit = "Eh" if data.get("units") == "hartree" else "observable units"
        if unit != "Eh":
            fields.append(("expectation", "Expectation", unit))
        fields.append(("standard_error", "Standard error", unit))
    metrics = []
    for key, label, unit in [*fields, *_FIELDS]:
        value = data.get(key)
        if value is None:
            if key == "standard_error":
                metrics.append({"label": label, "value": "Unavailable", "unit": ""})
            continue
        if type(value) not in (int, float, bool) or not math.isfinite(value):
            raise ValueError("invalid metric")
        metrics.append({"label": label, "value": value, "unit": unit})
    return metrics


def _report(bundle: QuantumBundle) -> list[dict[str, Any]]:
    """Summarize a verified experiment independently of the parent structure's energy."""
    data = bundle.metadata
    arrays = bundle.arrays
    if bundle.description.kind == "pauli_measurement":
        # Pilot shots choose the allocation but never contribute to the estimate.
        data["production_shots"] = sum(group["shots"] for group in data["groups"])
    if bundle.description.kind == "fermionic_shadows":
        data["accepted_shots"] = sum(item["accepted_shots"] for item in data["acceptance"])
    if bundle.description.kind in {"fermionic_shadows", "spacetime_postselection"}:
        raw = data.get("raw_shots", data.get("total_shots"))
        kept = data["accepted_shots"]
        if type(raw) is not int or type(kept) is not int or not raw or not 0 <= kept <= raw:
            raise ValueError("invalid postselection counts")
        data["retained_percent"] = 100 * kept / raw
    metrics = _metrics(data)
    if "times" in arrays:
        if "energies" in arrays:
            energy = arrays["energies"][-1]
            unit = (
                "Eh" if bundle.description.kind == "double_factorized_trajectory" else "model units"
            )
        else:
            energy = arrays["expectations"][-1, 0]  # First operator is the Hamiltonian.
            unit = "Hamiltonian units"
        metrics.extend(
            [
                {"label": "Time points", "value": len(arrays["times"]), "unit": ""},
                {"label": "Final energy", "value": float(energy), "unit": unit},
            ]
        )
    return metrics


def _molecule(ctx: StepContext, structure: Structure, method: str) -> list[dict[str, Any]]:
    """Cross-check the solver's energy convention and accepted cache row."""
    path = structure_artifact_path(ctx.step_dir, ctx.step_cfg.step, structure.id, "json")
    (parsed,) = parse_output(
        path, label=QiskitEngine.label, fallback=structure.atoms, fields=QiskitEngine.output_fields
    )
    metadata, _ = artifact_references(path)
    result = metadata["result"]
    energy = result["total_energy_hartree"]
    if energy is None:
        energy = result["electronic_energy_hartree"]
    if (
        result["solver"] != method
        or result["success"] is not True
        or type(energy) not in (int, float)
        or energy != result["energy_hartree"]
        or energy != parsed.energy_hartree
        or energy != structure.energy_hartree
    ):
        raise ValueError("inconsistent molecular output")
    solver = metadata["solver"]
    return _metrics(
        {
            **result,
            "input_shots": solver.get("input_shots"),
            "valid_shots": solver.get("valid_shots"),
        }
    )


def results(config_path: str, step: str | int, offset: int = 0, limit: int = 20) -> dict[str, Any]:
    """Read a page of accepted structures or one independent standalone experiment."""
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 100:
        raise ConfigError("Use a nonnegative offset and a page size from 1 to 100.")
    try:
        config = plan_inputs(load_config(config_path))
        target = config.find_step(step)
        if target is None or target.engine != "qiskit":
            raise ConfigError("Choose a Qiskit step.")
        operation = target.operation or "sp"
        options = target.engine_options()
        if operation == "sp":
            report = None
            method = QiskitOptions.from_raw(options).algorithm.name
            ALGORITHMS.spec(method)
        else:
            report = ReportOptions.from_raw(options)
            method = report.algorithm.name
            if EXPERIMENTS.spec(method).operation != operation:
                raise ConfigError("Incompatible Qiskit operation.")
    except (ChemRefineError, ValueError, TypeError, OSError):
        raise ConfigError("Choose a valid Qiskit step and configuration.") from None
    # CSV seeding generates geometries under the output tree. Never do that on a read.
    if config.input is not None and config.input.suffix.lower() == ".csv":
        raise ConfigError("Read-only Qiskit inspection requires XYZ inputs.")
    page: dict[str, Any] = {
        "step": target.step,
        "method": method,
        "operation": operation,
        "total": 0,
        "offset": offset,
        "limit": limit,
        "rows": [],
    }
    try:
        state = pipeline.bootstrap(config)
        for current in config.steps[: target.step]:
            ctx, stored = inspect_step(config, current, state)
            if stored is None:
                return page
            state = stored
        standalone = report is not None and report.source is None
        records = (None,) if standalone else state.structures
        page["total"] = len(records)
        for structure in records[offset : offset + limit]:
            sid = structure.id if structure is not None else None
            if sid is not None and sid not in ctx.prev_state.by_id:
                raise ValueError("unknown structure")
            if report is None:
                metrics = _molecule(ctx, cast(Structure, structure), method)
            else:
                directory = ctx.step_dir if sid is None else ctx.step_dir / sid
                artifact = directory / "experiment" / "artifact.json"
                metrics = _report(read_bundle(artifact, max_bytes=report.max_output_bytes))
            page["rows"].append({"structure_id": sid, "metrics": metrics})
    except (
        ChemRefineError,
        OSError,
        ValueError,
        TypeError,
        LookupError,
        AttributeError,
        OverflowError,
    ):
        raise CacheError(
            "Cannot verify Qiskit results. Check the inputs and completed artifacts."
        ) from None
    return page
