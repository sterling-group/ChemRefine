"""Read-only estimates for configured quantum work and explicit Runtime targets.

A workload is the cost of a fresh pass, independent of whether a resume could
serve a cache. A missing Hamiltonian or adaptive algorithm has an unknown group
count, never a fictitious zero. No function here opens a provider session.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

from chemrefine import filtering, io, pipeline
from chemrefine.config import Config, MaxSample, MinSample, StepConfig
from chemrefine.engines.api import plan_inputs, preflight_steps
from chemrefine.engines.qiskit.components.runtime_options import RuntimeOptions
from chemrefine.engines.qiskit.experiment import EXPERIMENTS, REPORT_OPERATIONS, ReportOptions
from chemrefine.engines.qiskit.experiments.estimation import (
    EstimationExperimentOptions,
    acquisition,
)
from chemrefine.engines.qiskit.experiments.measurement import (
    MeasurementExperimentOptions,
    check_measurement_budget,
    measurement_group_count,
)
from chemrefine.engines.qiskit.experiments.shadows import ShadowExperimentOptions
from chemrefine.engines.qiskit.options import QiskitOptions
from chemrefine.engines.qiskit.registry import REGISTRIES, consumed_component_categories
from chemrefine.errors import CacheError, ConfigError, OutputParseError
from chemrefine.inspection import inspect_step
from chemrefine.state import PipelineState, RowInput, StepResults

if TYPE_CHECKING:
    from chemrefine.engines.qiskit.engine import QiskitEngine


def describe_work(engine: QiskitEngine, step: StepConfig) -> str:
    """Show the selected method and provider, including automatically planned exports."""
    from chemrefine.engines.api import ProvisionableEngine

    adapter = engine.for_step(step)
    raw = step.engine_options()
    if step.operation in REPORT_OPERATIONS:
        report = ReportOptions.from_raw(raw)
        selected = report.algorithm
        settings = EXPERIMENTS.options_for(report.worker_options(preflight=True).experiment)
        budgets = settings.model_dump()
        parts = [selected.name]
        if selected.name == "pauli_estimation":
            from chemrefine.engines.qiskit.components.runtime_options import (
                RuntimeEstimatorOptions,
            )

            runtime = RuntimeEstimatorOptions.model_validate(budgets["estimator"]["options"])
            parts.extend(
                (
                    f"{runtime.default_shots} shots per basis per factor",
                    f"TREX={runtime.trex_enabled}",
                    f"ZNE={runtime.zne_enabled}",
                )
            )
            if check := budgets["z_verification"]:
                parts.append(f"verify {check['pauli']} sector {check['sector']}")
        for key in ("measurement", "cutting", "spacetime", "shadows"):
            values = budgets.get(key, {})
            if "shots" in values:
                unit = (
                    "subexperiment" if key == "cutting" else "structure" if report.source else "job"
                )
                parts.append(f"{values['shots']} shots per {unit}")
            if "num_settings" in values:
                parts.append(
                    f"{values['num_settings'] * values['shots_per_setting']} shots per job"
                )
    else:
        molecular = QiskitOptions.from_raw(raw)
        parts = [molecular.algorithm.name]
        if molecular.circuit_export is not None:
            parts.append("export bound_circuit")
        parts.extend(f"export {kind}" for kind in molecular.checkpoint_export)
    backend = cast(ProvisionableEngine, adapter).backend_requirement(raw)
    parts.append(f"backend={backend.extra}")
    if step_targets := engine.hardware_targets(step):
        parts.append("REAL HARDWARE (requires --allow-hardware): " + ", ".join(step_targets))
        parts.append(
            "paid plans permitted"
            if any(
                not value.free_only
                for value in runtime_controls(step).values()
                if value.backend_name and not value.retrieve_job_ids
            )
            else "Open Plan only"
        )
    return ", ".join(parts)


def runtime_controls(step: StepConfig) -> dict[str, RuntimeOptions]:
    """Resolve consumed primitives only, including indirect optimizer requirements."""
    raw = step.engine_options()
    if step.operation in REPORT_OPERATIONS:
        selection = ReportOptions.from_raw(raw).worker_options(preflight=True).experiment
        required = EXPERIMENTS.spec(selection.name).requires
        owner = EXPERIMENTS.options_for(selection)
    else:
        molecular = QiskitOptions.from_raw(raw)
        required = consumed_component_categories(molecular)
        owner = molecular
    controls = {}
    for kind in sorted(required.intersection({"sampler", "estimator"})):
        selected = getattr(owner, kind)
        if selected.name == "ibm_runtime":
            controls[kind] = cast(RuntimeOptions, REGISTRIES[kind].options_for(selected))
    return controls


def _target(kind: str, controls: RuntimeOptions) -> dict[str, Any]:
    """Expose budget and placement only. Exclude account selectors, tokens and job IDs."""
    return {
        "primitive": kind,
        "free_only": controls.free_only,
        "backend": controls.backend_name or controls.fake_backend,
        "mode": controls.mode,
        "placement": "retrieve"
        if controls.retrieve_job_ids
        else ("hardware" if controls.backend_name else "fake"),
        "max_jobs": controls.max_jobs,
        "max_nominal_shots": controls.max_nominal_shots,
        "max_execution_time_seconds_per_job": controls.max_execution_time,
    }


def _measurement_cost(
    report: ReportOptions, workers: int | None, inputs: Mapping[str, RowInput]
) -> tuple[int | None, int | None, int | None, str]:
    """Count bases, pilot plus production executions, and total shots across survivors."""
    if report.measures_hamiltonian and not inputs:
        settings = EXPERIMENTS.options_for(report.worker_options(preflight=True).experiment)
        shots_per_worker: int = settings.model_dump()["measurement"]["shots"]
        return (
            None,
            None,
            None if workers is None else shots_per_worker * workers,
            "needs source Hamiltonian",
        )
    if workers is None:
        return None, None, None, "unknown survivor count"
    groups = shots = 0
    for row in inputs.values() if inputs else (None,):
        options = report if row is None else ReportOptions.from_raw(row.options)
        settings = MeasurementExperimentOptions.model_validate(
            options.worker_options(preflight=True).experiment.options
        )
        count = measurement_group_count(settings.observable, settings.measurement)
        check_measurement_budget(count, settings.measurement, settings.sampler)
        factor = 1 if row is not None else workers
        groups += count * factor
        if count:
            shots += settings.measurement.shots * factor
    return groups, 2 * groups, shots, "pilot and production per nonconstant group"


def _estimation_cost(
    report: ReportOptions, workers: int | None, inputs: Mapping[str, RowInput]
) -> tuple[int | None, int | None, int | None, int | None, str]:
    """Account for grouped basis executions, noise factors and readout calibration."""
    if report.measures_hamiltonian and not inputs:
        return None, None, None, None, "needs source Hamiltonian for moment and basis counts"
    if workers is None:
        return None, None, None, None, "unknown survivor count"
    groups = executions = nominal = expanded = 0
    for row in inputs.values() if inputs else (None,):
        resolved = report if row is None else ReportOptions.from_raw(row.options)
        component = EstimationExperimentOptions.model_validate(
            resolved.worker_options(preflight=True).experiment.options
        )
        plan = acquisition(*component.plan())
        factor = 1 if row is not None else workers
        groups += plan["measurement_bases"] * factor
        nominal += plan["nominal_shots"] * factor
        expanded += plan["shots"] * factor
        executions += plan["shots"] // plan["shots_per_basis"] * factor
    return (
        groups,
        executions,
        nominal,
        expanded,
        "basis executions include noise factors and calibration",
    )


def _row(step: StepConfig, workers: int | None, inputs: Mapping[str, RowInput]) -> dict[str, Any]:
    """Describe the method without treating local jobs as remote submissions."""
    controls = runtime_controls(step)
    providers = [_target(key, value) for key, value in controls.items()]
    remote = any(p["placement"] == "hardware" for p in providers)
    report = (
        ReportOptions.from_raw(step.engine_options())
        if step.operation in REPORT_OPERATIONS
        else None
    )
    method = (report or QiskitOptions.from_raw(step.engine_options())).algorithm.name
    standalone = report is not None and report.source is None
    if standalone:
        workers = 1
    circuits: int | None = None
    executions: int | None = None
    shots: int | None = None
    extra: dict[str, Any] = {}
    note = "depends on optimizer, circuit or provider expansion"
    if report is not None:
        component = EXPERIMENTS.options_for(report.worker_options(preflight=True).experiment)
        if isinstance(component, MeasurementExperimentOptions):
            circuits, executions, shots, note = _measurement_cost(report, workers, inputs)
        elif isinstance(component, EstimationExperimentOptions):
            circuits, executions, shots, expanded, note = _estimation_cost(report, workers, inputs)
            extra["expanded_shots"] = expanded
            note += " · expanded shots=" + ("unknown" if expanded is None else str(expanded))
        elif isinstance(component, ShadowExperimentOptions) and workers is not None:
            circuits = executions = workers * component.shadows.num_settings
            shots = circuits * component.shadows.shots_per_setting
            note = "one sampling request per setting"
        elif step.operation == "resources" or method == "rdm_reconstruction":
            circuits = executions = shots = 0
            note = "classical analysis"
    elif method in {"exact", "ffsim_vqe"}:
        circuits = executions = shots = 0
        note = "local classical solve"
    requests = workers if method == "pauli_estimation" else executions
    return {
        "step": step.step,
        "operation": step.operation or "sp",
        "method": method,
        "workers": workers,
        "circuits": circuits,
        "circuit_executions": executions,
        "nominal_shots": shots,
        "runtime_jobs": requests
        if controls and any(not r.retrieve_job_ids for r in controls.values())
        else 0,
        "hardware": remote,
        "providers": providers,
        "note": note,
        **extra,
    }


def _total(rows: Sequence[dict[str, Any]], key: str) -> int | None:
    """Keep incomplete totals unknown, including multistep and multistructure jobs."""
    return None if any(r[key] is None for r in rows) else sum(r[key] for r in rows)


def estimate_work(config: Config) -> dict[str, Any]:
    """Estimate fresh work using available, validated source data without executing steps."""
    config = plan_inputs(config)
    preflight_steps(config.steps, charge=config.charge, multiplicity=config.multiplicity)
    parents: PipelineState | None = None
    # CSV bootstrapping generates files. Estimates never convert, prepare or write inputs.
    seed = config.input or config.default_input()
    if seed.suffix.lower() == ".xyz" and io.file_there(seed):
        parents = pipeline.bootstrap(config)
    workers = len(parents) if parents else None
    rows = []
    for step in config.steps:
        if step.engine != "qiskit":
            parents = workers = None
            continue
        inputs: Mapping[str, RowInput] = {}
        cache_state = "unresolved"
        if parents is not None:
            try:
                ctx, result = inspect_step(config, step, parents)
            except (CacheError, OutputParseError):
                parents = None
                cache_state = "unusable"
            else:
                inputs = ctx.row_inputs
                cache_state = "verified" if result is not None else "missing"
                if result is None and step.operation in REPORT_OPERATIONS:
                    # Reports preserve parent records. A later named molecular
                    # link can still be estimated before this report has run.
                    parents = filtering.apply(
                        StepResults(structures=parents.structures), step.sample
                    )
                else:
                    parents = result
        item = _row(step, workers, inputs)
        item["cache"] = cache_state
        rows.append(item)
        if parents is not None:
            workers = len(parents)
            if not parents:
                break
        elif (
            isinstance(step.sample, (MinSample, MaxSample))
            and step.sample.count
            and not step.sample.by_parent
        ):
            workers = min(workers, step.sample.count) if workers is not None else step.sample.count
    if not rows:
        raise ConfigError("the workflow has no Qiskit steps")
    hardware = [r for r in rows if r["hardware"]]
    totals = {
        key: _total(hardware, key)
        for key in ("circuits", "circuit_executions", "runtime_jobs", "nominal_shots")
    }
    if hardware and all("expanded_shots" in r for r in hardware):
        totals["expanded_shots"] = _total(hardware, "expanded_shots")
    return {
        "scope": "fresh pass assuming success, excluding retries. Mitigation overhead where shown",
        "rows": rows,
        "hardware": totals,
        "usage": None,
    }


def estimate_usage(
    config: Config,
    account_name: str | None,
    instance: str | None,
    *,
    first_step: int = 1,
    include_binding: bool = False,
) -> dict[str, Any]:
    """Use the configuration's exact targets for explicit read-only balance checks."""
    from chemrefine.engines.qiskit.hardware import list_devices

    targets = [
        control
        for step in plan_inputs(config).steps
        if step.engine == "qiskit" and step.step >= first_step
        for control in runtime_controls(step).values()
        if control.backend_name and not control.retrieve_job_ids
    ]
    if not account_name or any(t.account_name != account_name for t in targets):
        raise ConfigError(
            "The estimate requires the same explicit saved account as every new IBM job."
        )
    if targets:
        configured = targets[0].instance
        if any(t.instance != configured for t in targets) or (
            instance is not None and instance != configured
        ):
            raise ConfigError("The estimate must use the same instance as every new IBM job.")
        instance = configured
    inventory = list_devices(
        account_name=account_name, instance=instance, include_binding=include_binding
    )
    available = {
        row["name"]
        for row in inventory["backends"]
        if row["operational"] and row["status"] == "active"
    }
    if any(t.backend_name not in available for t in targets):
        raise ConfigError(
            "A requested IBM backend is not active on the selected account and instance."
        )
    usage: dict[str, Any] = inventory["usage"]
    if targets:
        from chemrefine.engines.qiskit.access import check_policy

        for target in targets:
            check_policy(
                usage, free_only=target.free_only, mode=target.mode, instance=target.instance
            )
    return usage


def format_usage(usage: Mapping[str, Any]) -> str:
    """Display native provider units without implying a fixed time conversion."""
    amounts = "  ".join(
        f"{key}=" + ("unknown" if usage[key + "_ru"] is None else str(usage[key + "_ru"]))
        for key in ("allocation", "limit", "consumed", "remaining")
    )
    text = f"Active instance · plan={usage['plan']} · resource units (RU)\n{amounts}"
    if usage["limit_reached"]:
        text += "\nIBM reports a usage limit reached. The shared plan may be exhausted."
    return text


def format_estimate(data: Mapping[str, Any]) -> str:
    """Distinguish provider requests, local work, unknown counts and authorization."""

    def show(value: int | None) -> str:
        return str(value) if value is not None else "unknown"

    lines = ["Qiskit workload · " + data["scope"]]
    for row in data["rows"]:
        lines.append(
            f"Step {row['step']} · {row['method']} · up to {show(row['workers'])} workers · "
            f"circuits={show(row['circuits'])} · executions={show(row['circuit_executions'])} · "
            f"Runtime jobs={show(row['runtime_jobs'])} · nominal shots={show(row['nominal_shots'])}"
        )
        lines.append(f"  {row['note']} · cache={row['cache']}")
        for provider in row["providers"]:
            lines.append(
                f"  {provider['placement']} {provider['backend']} {provider['primitive']} · "
                f"per adapter: max {provider['max_jobs']} jobs, "
                f"{provider['max_nominal_shots']} nominal shots, "
                f"{provider['max_execution_time_seconds_per_job']} s/job"
            )
            if provider["placement"] == "hardware":
                lines.append(
                    "    Open Plan only"
                    if provider["free_only"]
                    else "    WARNING: paid plans permitted"
                )
    total = data["hardware"]
    lines.append(
        f"Real QPU · estimated jobs={show(total['runtime_jobs'])} · "
        f"nominal shots={show(total['nominal_shots'])}"
        + (
            f" · expanded shots={show(total['expanded_shots'])}"
            if "expanded_shots" in total
            else ""
        )
    )
    usage = data["usage"]
    if usage is None:
        lines.append(
            "Allocation not queried. Use --account-name for an explicit read-only IBM query."
        )
    else:
        lines.append(format_usage(usage))
    lines.append("No jobs submitted. Nominal shots are not a cost or physical shot guarantee.")
    return "\n".join(lines)
