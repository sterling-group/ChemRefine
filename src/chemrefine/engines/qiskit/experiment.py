"""Qiskit report jobs and the independent Python experiment entry point.

Standalone reports have one job. Linked reports have one job per surviving
structure. Both reuse the same experiment builders and output contracts.
"""

from __future__ import annotations

import json
import shlex
from abc import abstractmethod
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal, Self, cast

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator

from chemrefine import io, job_log
from chemrefine.config import StepConfig
from chemrefine.engines import _provision
from chemrefine.engines._options import EngineOptions
from chemrefine.engines.api import BackendRequirement, CalculationEngine, JobTriple, RunBlock
from chemrefine.engines.qiskit.artifacts.bundles import (
    DEFAULT_MAX_BYTES,
    read_bundle,
    write_bundle,
)
from chemrefine.engines.qiskit.backend import BACKEND_PROFILES
from chemrefine.engines.qiskit.experiment_outputs import REPORT_OPERATIONS as REPORT_OPERATIONS
from chemrefine.engines.qiskit.experiments import EXPERIMENTS as EXPERIMENTS
from chemrefine.engines.qiskit.experiments import ExperimentResult as ExperimentResult
from chemrefine.engines.qiskit.experiments import load_experiments as load_experiments
from chemrefine.engines.qiskit.experiments.lattice import (
    FermionicLatticeModel as FermionicLatticeModel,
)
from chemrefine.engines.qiskit.experiments.lattice import (
    LatticeDynamicsOptions as LatticeDynamicsOptions,
)
from chemrefine.engines.qiskit.experiments.lattice import (
    LatticeExperimentOptions as LatticeExperimentOptions,
)
from chemrefine.engines.qiskit.experiments.lattice import (
    LatticeIntegratorOptions as LatticeIntegratorOptions,
)
from chemrefine.engines.qiskit.experiments.lattice import (
    lattice_encoding_qubits as lattice_encoding_qubits,
)
from chemrefine.engines.qiskit.experiments.lattice import lattice_experiment as lattice_experiment
from chemrefine.engines.qiskit.inputs import (
    QiskitInputs,
    TypedInputReference,
    typed_input_references,
)
from chemrefine.engines.qiskit.options import ComponentSelection
from chemrefine.engines.qiskit.provenance import ScientificInput, experiment_provenance
from chemrefine.engines.qiskit.registry import ALGORITHMS, REGISTRIES
from chemrefine.engines.qiskit.registry import ComponentRegistry as ComponentRegistry
from chemrefine.errors import ConfigError, OutputParseError, OutputTerminationError
from chemrefine.state import JobBatch, StepContext, StepInputs, StepResults

PAULI_REPORTS = frozenset({"pauli_measurement", "pauli_estimation"})
SOURCE_FIELDS = {
    "pauli_measurement": "circuit_path",
    "pauli_estimation": "circuit_path",
    "circuit_cutting": "circuit_path",
    "fermionic_shadows": "circuit_path",
    "rdm_reconstruction": "rdm_bundle_path",
    "pauli_resources": "hamiltonian",
    "spacetime_postselection": "preparation_path",
    "double_factorized_evolution": "integral_bundle_path",
    "factorized_resources": "integral_bundle_path",
    "variational_dynamics": "circuit_path",
}


class QiskitExperimentOptions(EngineOptions):
    """One named quantum workflow and its validated artifact allocation limit."""

    model_config = ConfigDict(hide_input_in_errors=True)

    experiment: ComponentSelection = Field(
        default_factory=lambda: ComponentSelection.named("lattice_dynamics")
    )
    max_output_bytes: StrictInt = Field(DEFAULT_MAX_BYTES, ge=1)

    @field_validator("experiment", mode="before")
    @classmethod
    def _short_name(cls, value: Any) -> Any:
        """Accept the same named-component shorthand as molecular Qiskit steps."""
        return {"name": value} if isinstance(value, str) else value

    def input_references(self) -> tuple[TypedInputReference, ...]:
        """Locate the files declared by the selected experiment."""
        component = EXPERIMENTS.options_for(self.experiment)
        return typed_input_references(component, prefix=("experiment", "options"))

    def recorded_options(self) -> tuple[dict[str, Any], dict[str, ScientificInput]]:
        """Record scientific inputs by content so their identities survive relocation."""
        from chemrefine.input_files import option_pointer

        recorded = self.model_dump(mode="json", exclude={"backend_python"})
        inputs = {}
        for reference in self.input_references():
            parent: Any = recorded
            for part in reference.location[:-1]:
                parent = parent[part]
            leaf = reference.location[-1]
            source = ScientificInput.capture(Path(parent[leaf]), reference.file_format)
            inputs[option_pointer(reference.location).removeprefix("/")] = source
            parent[leaf] = source.path.name
        return recorded, inputs


class Source(BaseModel):
    """An earlier step by number or name and, optionally, a zero-based electronic root."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    step: Annotated[int, Field(ge=1)] | Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]+$")]
    root: int | None = Field(None, ge=0)


class ReportOptions(EngineOptions):
    """Public pipeline options for a non-energy Qiskit calculation."""

    model_config = ConfigDict(hide_input_in_errors=True)

    # Reports expose the same public selector as molecular steps, but resolve its
    # methods through a different catalog. Schema clients need this distinction.
    algorithm: ComponentSelection = Field(json_schema_extra={"method_registry": "experiment"})
    source: Literal["previous"] | Source | None = None
    max_output_bytes: StrictInt = Field(DEFAULT_MAX_BYTES, ge=1)

    @field_validator("algorithm", mode="before")
    @classmethod
    def _short_name(cls, value: Any) -> Any:
        """Accept the molecular algorithm shorthand without a default algorithm."""
        return {"name": value} if isinstance(value, str) else value

    @model_validator(mode="after")
    def _check_source(self) -> Self:
        """Require a single owner of each scientific input."""
        if self.measures_hamiltonian and self.source is None:
            raise ValueError("observable: hamiltonian requires options.source")
        if self.source is not None:
            field = SOURCE_FIELDS.get(self.algorithm.name)
            if field is None:
                raise ValueError(f"{self.algorithm.name} does not support options.source")
            fields = {field}
            if self.algorithm.name == "variational_dynamics":
                fields.update(("initial_parameters", "observable"))
            for key in sorted(fields.intersection(self.algorithm.options)):
                raise ValueError(f"options.source already supplies options.algorithm.options.{key}")
        return self

    @property
    def measures_hamiltonian(self) -> bool:
        """Select the molecular observable explicitly, independently of the circuit source."""
        return (
            self.algorithm.name in PAULI_REPORTS
            and self.algorithm.options.get("observable") == "hamiltonian"
        )

    def worker_options(self, *, preflight: bool = False) -> QiskitExperimentOptions:
        """Translate to the Python API. Only preflight may use stand-ins for a link.

        Paths, Hamiltonians and variational parameters are known only after the
        producing step runs. Keep the original options intact for file discovery
        and identity. The worker always receives a fully resolved configuration.
        """
        selected = self.algorithm
        if self.source is not None:
            if not preflight:
                raise ConfigError("Qiskit report source has not been resolved for this structure")
            field = SOURCE_FIELDS[selected.name]
            supplied: dict[str, Any] = {field: "<source>"}
            if selected.name == "pauli_resources":
                supplied[field] = {"I": 1.0}
            if selected.name == "variational_dynamics":
                supplied.update(initial_parameters=[0.0], observable={"I": 1.0})
            if self.measures_hamiltonian:
                supplied["observable"] = {"I": 1.0}
            selected = ComponentSelection(
                name=selected.name, options={**selected.options, **supplied}
            )
        return QiskitExperimentOptions(
            experiment=selected,
            cores=self.cores,
            device=self.device,
            backend_python=self.backend_python,
            max_output_bytes=self.max_output_bytes,
        )

    def input_references(self) -> tuple[TypedInputReference, ...]:
        """Discover only user-supplied files, preserving public YAML locations."""
        selected = self.worker_options(preflight=True).experiment
        try:
            component = EXPERIMENTS.options_for(selected)
        except ConfigError as exc:
            raise ConfigError(f"options.algorithm.options: {exc}") from exc
        prefix = ("algorithm", "options")
        linked = (*prefix, SOURCE_FIELDS[selected.name]) if self.source is not None else None
        return tuple(
            reference
            for reference in typed_input_references(component, prefix=prefix)
            if reference.location != linked
        )


def validate_experiment(options: QiskitExperimentOptions) -> None:
    """Resolve typed scientific options without importing optional SDKs."""
    from chemrefine.engines.qiskit.experiment_outputs import require_experiment_output

    component = EXPERIMENTS.options_for(options.experiment)
    require_experiment_output(options.experiment.name)
    if options.experiment.name == "fermionic_shadows":
        from chemrefine.engines.qiskit.components.sampling import check_sampler_budget
        from chemrefine.engines.qiskit.experiments.shadows import ShadowExperimentOptions

        shadow = cast(ShadowExperimentOptions, component)
        count = shadow.shadows.num_settings
        check_sampler_budget(
            shadow.sampler, jobs=count, shots=count * shadow.shadows.shots_per_setting
        )
    if options.experiment.name == "pauli_measurement":
        from chemrefine.engines.qiskit.experiments.measurement import (
            MeasurementExperimentOptions,
            check_measurement_budget,
            measurement_group_count,
        )

        if (
            isinstance(component, MeasurementExperimentOptions)
            and component.sampler.name == "ibm_runtime"
        ):
            count = measurement_group_count(component.observable, component.measurement)
            check_measurement_budget(count, component.measurement, component.sampler)
    for category in EXPERIMENTS.spec(options.experiment.name).requires & REGISTRIES.keys():
        selection = getattr(component, category)
        REGISTRIES[category].options_for(selection)
        if (
            options.device == "cuda"
            and "cuda" not in REGISTRIES[category].spec(selection.name).capabilities
        ):
            raise ConfigError(f"qiskit {category} {selection.name!r} requires device: cpu")
    if (
        options.device == "cuda"
        and "cuda" not in EXPERIMENTS.spec(options.experiment.name).capabilities
    ):
        raise ConfigError(f"qiskit experiment {options.experiment.name!r} requires device: cpu")


def run_experiment(options: Mapping[str, Any], output_path: Path) -> Path:
    """Execute a configured experiment and atomically publish its native bundle."""
    return run_report_worker(options, output_path, source=None)


def run_report_worker(
    options: Mapping[str, Any], output_path: Path, *, source: Mapping[str, Any] | None
) -> Path:
    """Publish a generated worker's report with its scientific and upstream provenance."""
    resolved = QiskitExperimentOptions.from_raw(options)
    validate_experiment(resolved)
    recorded, inputs = resolved.recorded_options()
    molecular_measurement = (
        resolved.experiment.name in PAULI_REPORTS
        and source is not None
        and "energy_offsets" in source
    )
    result: ExperimentResult = EXPERIMENTS.build(
        resolved.experiment,
        cores=resolved.cores,
        device=resolved.device,
        max_output_bytes=resolved.max_output_bytes,
        **({"molecular_source": source} if molecular_measurement else {}),
    )
    # A molecular Pauli sum is already stored as numeric arrays with the source.
    # Repeating it in the bounded JSON report can exhaust the descriptor limit.
    linked_field = (
        {"pauli_resources": "hamiltonian", "variational_dynamics": "observable"}.get(
            resolved.experiment.name
        )
        if source is not None
        else None
    )
    if molecular_measurement:
        linked_field = "observable"
    if linked_field is not None:
        recorded["experiment"]["options"].pop(linked_field, None)
    return write_bundle(
        output_path,
        kind=result.kind,
        arrays=result.arrays,
        metadata={
            **result.metadata,
            "resolved_options": recorded,
            "input_files": {name: item.identity() for name, item in inputs.items()},
            "execution_provenance": experiment_provenance(resolved.experiment),
            **({"source": dict(source)} if source is not None else {}),
            **({"source_fields": {linked_field: "active_hamiltonian"}} if linked_field else {}),
        },
        max_bytes=resolved.max_output_bytes,
    )


def _write_job(
    artifact: Path,
    structure_id: str,
    options: ReportOptions,
    cores: int,
    source: Mapping[str, Any] | None = None,
) -> JobTriple:
    """Render a worker with the scheduler's grant and one resolved scientific input."""
    resolved = options.worker_options().model_copy(update={"cores": cores})
    validate_experiment(resolved)
    script = artifact.with_name("experiment.py")
    serialized = json.dumps(resolved.model_dump(mode="json"), allow_nan=False)
    identity = json.dumps(dict(source) if source is not None else None, allow_nan=False)
    io.write_tree_file(
        script,
        "from pathlib import Path\nimport json\n"
        "from chemrefine.engines.qiskit.experiment import run_report_worker\n"
        f"run_report_worker(json.loads({serialized!r}), Path('artifact.json'), "
        f"source=json.loads({identity!r}))\n",
    )
    return script, artifact, structure_id


def _validate_report(
    artifact: Path,
    options: ReportOptions,
    source: Mapping[str, Any] | None = None,
) -> None:
    """Verify the selected product and the producer it belongs to without an SDK."""
    from chemrefine.engines.qiskit.experiment_outputs import validate_experiment_output

    bundle = read_bundle(artifact, max_bytes=options.max_output_bytes)
    if source is not None and bundle.metadata.get("source") != source:
        raise OutputParseError(f"linked Qiskit report {artifact} has a different source")
    settings = EXPERIMENTS.options_for(options.algorithm).model_dump(mode="json")
    # Compare with the verified producer, even if the report lost its energy fields.
    if (
        options.algorithm.name in PAULI_REPORTS
        and source is not None
        and "energy_offsets" in source
    ):
        settings["energy_offsets"] = source["energy_offsets"]
    validate_experiment_output(options.algorithm.name, bundle, settings)


class _ReportJobs(QiskitInputs):
    """Shared validation, provisioning and scheduling for both report layouts."""

    name: ClassVar[str] = "qiskit"
    operations: ClassVar[tuple[str, ...]] = REPORT_OPERATIONS
    options_cls: ClassVar[type[ReportOptions]] = ReportOptions
    preflight_refuses: ClassVar[str] = "incompatible algorithms, inputs or report devices"
    output_globs: ClassVar[tuple[str, ...]] = ("*.json", "*.npz", "*.qpy")

    def __init__(self, operation: str | None) -> None:
        self.operation = operation

    def _resolve(self, raw: Mapping[str, Any] | None) -> ReportOptions:
        """Check the method before interpreting its inputs or selecting providers."""
        if raw is not None and "experiment" in raw:
            raise ConfigError("replace options.experiment with options.algorithm")
        options = self.options_cls.from_raw(raw)
        name = options.algorithm.name
        expected = "sp" if name in ALGORITHMS.names() else EXPERIMENTS.spec(name).operation
        if expected is None:
            raise ConfigError(
                f"Algorithm {name!r} has no pipeline operation. Use run_experiment in Python."
            )
        if expected != self.operation:
            valid = sorted(
                method
                for method in EXPERIMENTS.names()
                if EXPERIMENTS.spec(method).operation == self.operation
            )
            raise ConfigError(
                f"Qiskit algorithm {name!r} requires operation: {expected}. "
                f"Valid algorithms for {self.operation}: {', '.join(valid)}."
            )
        return options

    @abstractmethod
    def prepare(self, ctx: StepContext) -> StepInputs:
        """Write the generated inputs for this report layout."""

    @abstractmethod
    def parse(self, inputs: StepInputs, ctx: StepContext) -> StepResults:
        """Return the incoming structures associated with validated reports."""

    def _options(self, ctx: StepContext) -> ReportOptions:
        """Read the same strict model used by preflight, schema and provisioning."""
        return self._resolve(ctx.step_cfg.engine_options())

    def backend_requirement(self, options: Mapping[str, Any] | None) -> BackendRequirement:
        """Resolve the selected experiment's declared worker environment."""
        resolved = self._resolve(options).worker_options(preflight=True)
        validate_experiment(resolved)
        spec = EXPERIMENTS.spec(resolved.experiment.name)
        requirements = [] if spec.backend_requirement is None else [spec.backend_requirement]
        component = EXPERIMENTS.options_for(resolved.experiment)
        for category in spec.requires & REGISTRIES.keys():
            selected = REGISTRIES[category].spec(getattr(component, category).name)
            if selected.backend_requirement is not None:
                requirements.append(selected.backend_requirement)
        return BACKEND_PROFILES.resolve(requirements)

    def backend_extras(self) -> frozenset[str]:
        """Discover all registered experiment providers for backend installation."""
        return frozenset(
            set(BACKEND_PROFILES.names())
            | {
                requirement.extra
                for name in EXPERIMENTS.names()
                if (requirement := EXPERIMENTS.spec(name).backend_requirement) is not None
            }
        )

    def input_references(self, options: Mapping[str, Any]) -> tuple[TypedInputReference, ...]:
        """Locate explicit input files, omitting products supplied by a step link."""
        return self._resolve(options).input_references()

    def check_step(self, step_cfg: StepConfig, *, charge: int, multiplicity: int) -> None:
        """Refuse invalid science before any upstream step submits work."""
        options = self._resolve(step_cfg.engine_options())
        try:
            validate_experiment(options.worker_options(preflight=True))
        except ConfigError as exc:
            raise ConfigError(f"options.algorithm.options: {exc}") from exc
        if step_cfg.on_failure != "stop":
            raise ConfigError("Qiskit reports require on_failure: stop")
        if step_cfg.template is not None:
            raise ConfigError("Qiskit reports generate their own worker. Remove template.")

    def submit(self, inputs: StepInputs, ctx: StepContext) -> JobBatch:
        """Use ChemRefine's common local/SLURM dispatch and resource accounting."""
        from chemrefine.engines import _execution

        return _execution.run_batch(self, inputs, ctx)

    def run_block(self, ctx: StepContext, inp_path: Path, out_path: Path) -> RunBlock:
        """Launch the worker with granted threads and let the scheduler own cleanup."""
        cores = self.slurm_layout(ctx)[1]
        interpreter = _provision.launcher_for(self, ctx.step_cfg.options)
        input_word = '"$INP_NAME"' if inp_path.name == "$INP_NAME" else shlex.quote(inp_path.name)
        return RunBlock(
            body='export CHEMREFINE_PROVIDER_JOURNAL_DIR="$OUTPUT_DIR/provider_jobs"\n'
            f"export OMP_NUM_THREADS={cores}\n"
            f"export MKL_NUM_THREADS={cores}\nexport OPENBLAS_NUM_THREADS={cores}\n"
            f"{shlex.quote(interpreter)} {input_word}"
        )

    def pal(self, ctx: StepContext) -> int:
        """Return the requested per-job CPU count."""
        return self._options(ctx).cores

    def slurm_layout(self, ctx: StepContext) -> tuple[int, int]:
        """Run one threaded process, clamped to the granted CPU budget."""
        return (1, min(self.pal(ctx), ctx.max_cores))

    def gpus(self, ctx: StepContext) -> int:
        """Read GPU demand from the authoritative options model."""
        return self._options(ctx).gpu_demand

    def single_node(self, ctx: StepContext) -> bool:
        """One task cannot be split across nodes, so no additional constraint is needed."""
        return False

    def memory_mb(self, ctx: StepContext) -> int | None:
        """Leave allocation to the header; artifact limits are not memory reservations."""
        return None

    def output_dirs(self, ctx: StepContext) -> tuple[str, ...]:
        """Preserve execution records and checkpoints through scratch cleanup."""
        return ("checkpoints", "provider_jobs")

    def extra_header_fields(self, ctx: StepContext) -> tuple[tuple[str, object], ...]:
        """Record the selected experiment in the shared run log."""
        return (("algorithm", self._options(ctx).algorithm.name),)


class _ExperimentJobs(_ReportJobs):
    """One standalone calculation, independent of the size of the ensemble."""

    def run_dir(self, ctx: StepContext) -> Path:
        """Locate the single job for the artifact lifecycle."""
        return ctx.step_dir / "experiment"

    def artifact(self, ctx: StepContext) -> Path:
        """Locate the descriptor that commits this experiment's complete output."""
        return self.run_dir(ctx) / "artifact.json"

    def prepare(self, ctx: StepContext) -> StepInputs:
        """Write exactly one standalone worker."""
        self.check_step(ctx.step_cfg, charge=ctx.charge, multiplicity=ctx.multiplicity)
        job = _write_job(
            self.artifact(ctx), "experiment", self._options(ctx), self.slurm_layout(ctx)[1]
        )
        return StepInputs(files=(job,))

    def validate_outputs(self, inputs: StepInputs, ctx: StepContext) -> None:
        """Check the canonical product, including an adoption with no manifest rows."""
        _validate_report(self.artifact(ctx), self._options(ctx))

    def parse(self, inputs: StepInputs, ctx: StepContext) -> StepResults:
        """Validate the product and return the prior structures without new lineage."""
        self.validate_outputs(inputs, ctx)
        return StepResults(structures=ctx.prev_state.structures)


class _LinkedJobs(_ReportJobs):
    """One report per accepted molecular structure, each with its own provenance."""

    def prepare(self, ctx: StepContext) -> StepInputs:
        """Write each worker from the same row input used to establish its identity."""
        self.check_step(ctx.step_cfg, charge=ctx.charge, multiplicity=ctx.multiplicity)
        cores = self.slurm_layout(ctx)[1]
        jobs = []
        for structure in ctx.prev_state.structures:
            sid = structure.id
            row = ctx.row_inputs.get(sid)
            if row is None:
                raise ConfigError(f"missing Qiskit report source for structure {sid!r}")
            artifact = ctx.step_dir / sid / "experiment" / "artifact.json"
            jobs.append(
                _write_job(
                    artifact, sid, self.options_cls.from_raw(row.options), cores, row.identity
                )
            )
        return StepInputs(files=tuple(jobs))

    def validate_outputs(self, inputs: StepInputs, ctx: StepContext) -> None:
        """Require the report job's own successful completion and matching product."""
        for script, artifact, sid in inputs.files:
            row = ctx.row_inputs.get(sid)
            if row is None or sid not in ctx.prev_state.by_id:
                raise OutputParseError(f"unmatched Qiskit report for structure {sid!r}")
            runlog = job_log.runlog_path(artifact.parent, script.stem)
            footer = job_log.read_footer(runlog)
            if footer is None or footer.exit_code != 0 or footer.scratch_kept:
                raise OutputTerminationError(
                    f"Qiskit report for {sid!r} lacks a successful completion and copy-back "
                    f"in {runlog}"
                )
            _validate_report(artifact, self.options_cls.from_raw(row.options), row.identity)

    def parse(self, inputs: StepInputs, ctx: StepContext) -> StepResults:
        """Return only the matching parents, in the order of this batch or retry."""
        self.validate_outputs(inputs, ctx)
        return StepResults(
            structures=tuple(ctx.prev_state.by_id[sid] for _, _, sid in inputs.files)
        )


def report_jobs(step: StepConfig) -> CalculationEngine:
    """Use the per-structure lifecycle only for steps that consume a linked source."""
    if step.options.get("source") is not None:
        return _LinkedJobs(step.operation)
    return _ExperimentJobs(step.operation)
