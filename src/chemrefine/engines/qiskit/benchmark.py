"""Compare cached molecular energies and measurements without opening a provider."""

from __future__ import annotations

import math
from collections.abc import Collection
from pathlib import Path
from typing import Any

import numpy as np

from chemrefine import pipeline
from chemrefine.config import Config, StepConfig
from chemrefine.engines.api import plan_inputs, preflight_steps
from chemrefine.engines.qiskit.artifacts.bundles import read_bundle
from chemrefine.engines.qiskit.artifacts.state_io import artifact_references
from chemrefine.engines.qiskit.components.journal import JournalRecord, read_journal
from chemrefine.engines.qiskit.components.runtime_options import (
    RuntimeEstimatorOptions,
    RuntimeOptions,
    RuntimeSamplerOptions,
)
from chemrefine.engines.qiskit.experiment import EXPERIMENTS, ReportOptions
from chemrefine.engines.qiskit.integrals import load_integrals
from chemrefine.engines.qiskit.options import QiskitOptions
from chemrefine.engines.qiskit.registry import ESTIMATORS
from chemrefine.errors import CacheError, ConfigError
from chemrefine.ids import attempt_dirs_newest_first, structure_artifact_path
from chemrefine.inspection import inspect_step
from chemrefine.state import StepContext, Structure

_ROLES = ("exact", "vqe", "ideal_shots", "noisy", "hardware")


def _verify_hydrogen(config: Config, seed: Structure) -> None:
    """Check the physical inputs before identifying this as the H2/STO-3G benchmark."""
    first = config.steps[0]
    source = QiskitOptions.from_raw(first.engine_options()).integral_source
    if source is None:
        raise ConfigError("benchmark requires stored molecular integrals")
    data = load_integrals(
        first.source_dir / Path(source.bundle_path).expanduser(), max_bytes=source.max_input_bytes
    )
    molecule = data.molecular_metadata
    if (
        molecule is None
        or molecule.symbols != ("H", "H")
        or tuple(seed.atoms.get_chemical_symbols()) != molecule.symbols
        or molecule.charge != 0
        or first.effective_charge(config.charge) != 0
        or first.effective_multiplicity(config.multiplicity) != 1
        or data.multiplicity != 1
        or data.num_particles != (1, 1)
        or data.num_spatial_orbitals != 2
        or data.provenance.get("basis") != "sto-3g"
        or not math.isclose(seed.atoms.get_distance(0, 1), 0.735, abs_tol=1e-7)
        or not np.allclose(seed.atoms.positions, molecule.coordinates, rtol=0, atol=1e-7)
    ):
        raise ConfigError("benchmark requires the neutral singlet H2/STO-3G bundle at 0.735 Å")


def _layout(config: Config) -> list[str]:
    """Derive labels from actual components, never a user-supplied step name."""
    if (
        len(config.steps) not in (4, 5)
        or any(s.engine != "qiskit" for s in config.steps)
        or config.input is None
        or config.input.suffix.lower() != ".xyz"
    ):
        raise ConfigError("expected the Qiskit benchmark with one XYZ and four or five steps")
    first, second, *measurements = config.steps
    exact, vqe = (QiskitOptions.from_raw(s.engine_options()) for s in (first, second))
    if (
        exact.algorithm.name != "exact"
        or vqe.algorithm.name != "vqe"
        or vqe.estimator.name != "statevector"
        or ESTIMATORS.options_for(vqe.estimator).model_dump()["default_precision"] != 0
    ):
        raise ConfigError("benchmark requires exact followed by ideal statevector VQE")
    if (
        exact.integral_source != vqe.integral_source
        or exact.mapper != vqe.mapper
        or exact.active_space != vqe.active_space
        or exact.freeze_core != vqe.freeze_core
        or first.effective_charge(config.charge) != second.effective_charge(config.charge)
        or first.effective_multiplicity(config.multiplicity)
        != second.effective_multiplicity(config.multiplicity)
    ):
        raise ConfigError("exact and VQE must share the integral bundle, sector and mapping")
    backends = ["exact", "statevector"]
    for step in measurements:
        report = ReportOptions.from_raw(step.engine_options())
        if not report.measures_hamiltonian:
            raise ConfigError("benchmark requires linked measurements with observable: hamiltonian")
        selected = EXPERIMENTS.options_for(report.worker_options(preflight=True).experiment)
        kind = "estimator" if report.algorithm.name == "pauli_estimation" else "sampler"
        provider = selected.model_dump()[kind]
        backend = _measurement_backend(step, provider["name"], provider["options"], kind=kind)
        backends.append(backend)
    return backends


def _measurement_backend(
    step: StepConfig, name: str, options: dict[str, Any], *, kind: str = "sampler"
) -> str:
    """Keep ideal shots, fake-device noise and real QPU requests distinguishable."""
    if step.step == 3 and name == "statevector" and kind == "sampler":
        return name
    if name == "ibm_runtime":
        try:
            model = RuntimeEstimatorOptions if kind == "estimator" else RuntimeSamplerOptions
            runtime = model.model_validate(options)
        except ValueError:
            raise ConfigError(f"invalid Runtime {kind} settings in benchmark") from None
        target = runtime.fake_backend if step.step == 4 else runtime.backend_name
        if step.step in (4, 5) and target:
            return target
    raise ConfigError("expected statevector shots, a Runtime fake device, then optional hardware")


def _solver(ctx: StepContext, structure: Structure, name: str) -> dict[str, Any]:
    """Cross-check the local worker's molecular result against its accepted cache row."""
    step = ctx.step_cfg.step
    path = structure_artifact_path(ctx.step_dir, step, structure.id, "json")
    metadata, _ = artifact_references(path)
    result = metadata["result"]
    energy = result["total_energy_hartree"]
    mapping = metadata["mapping"]
    space = metadata["prepared_active_space"]
    if (
        result["solver"] != name
        or result["success"] is not True
        or type(energy) not in (int, float)
        or not math.isfinite(energy)
        or energy != structure.energy_hartree
        or result["num_qubits"] != mapping["num_qubits_after_reduction"]
        or result["mapping"] != mapping["name"]
        or result["active_space"] != space
        or result["nuclear_repulsion_energy_hartree"]
        != space["energy_offsets"]["nuclear_repulsion_energy"]
    ):
        raise CacheError(f"step {step} has inconsistent molecular energy or solver metadata")
    return {
        "algorithm": name,
        "total_energy_hartree": energy,
        "converged": result["converged"],
        "standard_error": None,
        "shots": 0,
        "nominal_shots": 0,
        "jobs": 0,
        "job_ids": [],
        "provenance": metadata["provenance"],
        "mapping": mapping,
        "active_space": space,
    }


def _journal_records(directory: Path, options: RuntimeOptions) -> dict[str, JournalRecord]:
    """Read only this worker's journals, including its own archives for explicit retrieval.

    A retrieved job already marked complete may have only its original archived
    record. Never construct RequestJournal here, as it creates the current directory.
    """
    paths = [
        Path(options.journal_dir).expanduser()
        if options.journal_dir
        else directory / "provider_jobs"
    ]
    if options.retrieve_job_ids:
        paths.extend(Path(value).expanduser() for value in options.journal_history_dirs)
        if options.journal_dir is None:
            paths.extend(
                attempt / "experiment/provider_jobs"
                for attempt in attempt_dirs_newest_first(directory.parent)
            )
    records: dict[str, JournalRecord] = {}
    count = 0
    for path in dict.fromkeys(paths):
        batch = read_journal(path, max_records=options.max_journal_records)
        count += len(batch)
        if count > options.max_journal_records:
            raise CacheError("Runtime job journal history exceeds max_journal_records")
        for record in batch:
            identifier = record.job_id
            if identifier is None:
                continue
            previous = records.get(identifier)
            if previous and (
                previous.request_id != record.request_id
                or previous.request_digest != record.request_digest
                or previous.summary != record.summary
            ):
                raise CacheError("conflicting Runtime job journal records for a provider ID")
            if previous is None or record.state == "completed":
                records[identifier] = record
    return records


def _verified_request(
    records: dict[str, JournalRecord],
    options: RuntimeOptions,
    request: dict[str, Any],
    nominal_shots: int,
    *,
    previous: Collection[str] = (),
) -> str:
    """Require one completed publication on the recorded device with its own shot budget."""
    ids = request.get("provider_job_ids")
    if (
        not isinstance(ids, list)
        or len(ids) != 1
        or not isinstance(ids[0], str)
        or ids[0] in previous
    ):
        raise CacheError("benchmark requires one distinct provider job ID per request")
    identifier: str = ids[0]
    record = records.get(identifier)
    kind = "estimator" if isinstance(options, RuntimeEstimatorOptions) else "sampler"
    if (
        record is None
        or record.state != "completed"
        or record.summary.kind != kind
        or record.summary.implementation != options.implementation
        or record.summary.backend != request.get("provider_backend")
        or (options.backend_name and record.summary.backend != options.backend_name)
        or record.summary.pub_count != 1
        or record.summary.nominal_shots != nominal_shots
    ):
        raise CacheError("measurement requires a matching, complete Runtime job journal")
    return identifier


def _verified_jobs(
    directory: Path, report: ReportOptions, groups: list[dict[str, Any]]
) -> list[str]:
    """Match each pilot and production request to its completed Runtime job in order."""
    selected = EXPERIMENTS.options_for(report.worker_options(preflight=True).experiment)
    options = RuntimeSamplerOptions.model_validate(selected.model_dump()["sampler"]["options"])
    records = _journal_records(directory, options)
    identifiers: list[str] = []
    for stage, shots in (("pilot_sampling", "pilot_shots"), ("sampling", "shots")):
        for group in groups:
            sample = group[stage]
            identifier = _verified_request(
                records, options, sample, group[shots], previous=identifiers
            )
            if sample.get("request_index") != len(identifiers):
                raise CacheError("benchmark requires one distinct provider job ID per request")
            identifiers.append(identifier)
    if options.retrieve_job_ids and tuple(identifiers) != options.retrieve_job_ids:
        raise CacheError("measurement provider IDs disagree with explicit retrieval order")
    return identifiers


def _estimator_fields(
    directory: Path, report: ReportOptions, data: dict[str, Any]
) -> dict[str, Any]:
    """Check an estimator's nominal journal count separately from expanded execution shots."""
    selected = EXPERIMENTS.options_for(report.worker_options(preflight=True).experiment)
    options = RuntimeEstimatorOptions.model_validate(selected.model_dump()["estimator"]["options"])
    nominal = data["nominal_shots"]
    if type(nominal) is not int or not 0 < nominal <= options.max_nominal_shots:
        raise CacheError("estimator nominal shots must be positive and within the Runtime budget")
    identifier = _verified_request(_journal_records(directory, options), options, data, nominal)
    if options.retrieve_job_ids and options.retrieve_job_ids != (identifier,):
        raise CacheError("estimator job ID disagrees with explicit retrieval")
    return {
        "job_ids": [identifier],
        "provider_backend": data["provider_backend"],
        "nominal_shots": nominal,
        "calibration_shots": data["calibration_shots"],
        "measurement_bases": data["measurement_bases"],
        "shots_per_basis": data["shots_per_basis"],
        "twirling_randomizations": data["twirling_randomizations"],
        "noise_factors": data["noise_factors"],
        "trex": data["trex"],
        "zne": data["zne"],
        "z_verification": data["z_verification"],
        "sector_weight": data["sector_weight"],
        "unverified_total_energy_hartree": data["unverified_total_energy_hartree"],
    }


def _measurement(ctx: StepContext, sid: str, backend: str) -> dict[str, Any]:
    """Read a validated energy and verify the requests behind its estimator or sampler."""
    path = ctx.step_dir / sid / "experiment/artifact.json"
    report = ReportOptions.from_raw(ctx.step_cfg.engine_options())
    data = read_bundle(path, max_bytes=report.max_output_bytes).metadata
    if data["source"]["step"] != 2 or data["source"]["root"] != 0:
        raise CacheError("all measurements must use the same VQE preparation")
    if not data["shots"] or (report.algorithm.name == "pauli_measurement" and not data["groups"]):
        raise CacheError("a zero-shot result is not a benchmark measurement")
    if report.algorithm.name == "pauli_estimation":
        fields = _estimator_fields(path.parent, report, data)
    else:
        for group in data["groups"]:
            for sample in (group["pilot_sampling"], group["sampling"]):
                if (
                    _measurement_backend(ctx.step_cfg, sample["sampler"], sample["options"])
                    != backend
                ):
                    raise CacheError("measurement sampler disagrees with the benchmark backend")
        job_ids = (
            [] if ctx.step_cfg.step == 3 else _verified_jobs(path.parent, report, data["groups"])
        )
        fields = {"nominal_shots": data["shots"], "job_ids": job_ids}
    return {
        "algorithm": report.algorithm.name,
        **fields,
        "total_energy_hartree": data["total_energy_hartree"],
        "active_energy_hartree": data["active_energy_hartree"],
        "standard_error": data["standard_error"],
        "shots": data["shots"],
        "jobs": len(fields["job_ids"]),
        "provenance": data["execution_provenance"],
        "energy_offsets": data["energy_offsets"],
    }


def benchmark_report(config: Config) -> dict[str, Any]:
    """Compare the benchmark's accepted caches, without writing or contacting IBM.

    Errors use the exact total energy. Relative error is an absolute fraction.
    Only a complete fifth step with a matching provider journal yields a QPU value.
    """
    planned = plan_inputs(config)
    backends = _layout(planned)
    preflight_steps(planned.steps, charge=planned.charge, multiplicity=planned.multiplicity)
    parents = pipeline.bootstrap(planned)
    if len(parents.structures) != 1:
        raise ConfigError("benchmark requires exactly one molecular geometry")
    seed = parents.structures[0]
    _verify_hydrogen(planned, seed)
    rows: list[dict[str, Any]] = []
    for step, backend in zip(planned.steps, backends, strict=True):
        ctx, state = inspect_step(planned, step, parents)
        if state is None:
            if step.step == 5:
                break
            raise CacheError(f"no completed benchmark for step {step.step}. Run input.yaml first")
        if len(state.structures) != 1:
            raise CacheError("benchmark requires a single accepted result per step")
        current = state.structures[0]
        if (
            current.id != seed.id
            or current.atoms.get_chemical_symbols() != seed.atoms.get_chemical_symbols()
            or not np.array_equal(current.atoms.positions, seed.atoms.positions)
            or (step.step > 2 and current.energy_hartree != parents.structures[0].energy_hartree)
        ):
            raise CacheError("benchmark structure ID or geometry changed")
        name = _ROLES[step.step - 1]
        try:
            row = (
                _solver(ctx, current, name)
                if step.step <= 2
                else _measurement(ctx, current.id, backend)
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise CacheError(f"step {step.step} has invalid benchmark metadata: {exc}") from exc
        rows.append(
            {"step": step.step, "name": name, "backend": backend, "status": "complete", **row}
        )
        parents = state

    reference = rows[0]["total_energy_hartree"]
    mapping = rows[0]["mapping"]
    space = rows[0]["active_space"]
    offsets = space["energy_offsets"]
    for row in rows:
        if (
            row.pop("mapping", mapping) != mapping
            or row.pop("active_space", space) != space
            or row.pop("energy_offsets", offsets) != offsets
        ):
            raise CacheError("benchmark mapping, active space or energy offsets disagree")
        energy = row["total_energy_hartree"]
        delta = energy - reference
        row.setdefault("active_energy_hartree", energy - math.fsum(offsets.values()))
        row.update(
            error_hartree=delta,
            absolute_error_hartree=abs(delta),
            relative_error=abs(delta / reference) if reference else None,
        )
    if len(rows) == 4:
        rows.append(
            {
                "step": 5,
                "name": "hardware",
                "status": "missing",
                "backend": backends[4] if len(backends) == 5 else None,
                "total_energy_hartree": None,
                "active_energy_hartree": None,
                "error_hartree": None,
                "absolute_error_hartree": None,
                "relative_error": None,
                "standard_error": None,
                "shots": None,
                "nominal_shots": None,
                "jobs": None,
                "job_ids": [],
                "provenance": None,
            }
        )
    return {
        "molecule": "H2",
        "basis": "sto-3g",
        "bond_length_angstrom": float(seed.atoms.get_distance(0, 1)),
        "reference_energy_hartree": reference,
        "structure_id": seed.id,
        "num_qubits": mapping["num_qubits_after_reduction"],
        "mapping": mapping["name"],
        "energy_offsets": offsets,
        "rows": rows,
    }
