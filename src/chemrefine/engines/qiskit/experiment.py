"""Artifact-engine adapter for configurable quantum experiments.

One scheduled worker writes a native bundle and passes the pipeline's structures
through unchanged. Experiment builders are reusable Python functions; neither the
builder nor the engine makes decisions about pipeline caching or recovery.
"""

from __future__ import annotations

import json
import shlex
from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar

from pydantic import Field, StrictInt, field_validator

from chemrefine.config import StepConfig
from chemrefine.engines import _provision
from chemrefine.engines._input_files import TypedInputReference, typed_input_references
from chemrefine.engines._options import EngineOptions
from chemrefine.engines.api import BackendRequirement, ComponentCategory, RunBlock, register
from chemrefine.engines.qiskit.artifacts.bundles import (
    DEFAULT_MAX_BYTES,
    read_bundle,
    write_bundle,
)
from chemrefine.engines.qiskit.backend import BACKEND_PROFILES, QiskitInputs
from chemrefine.engines.qiskit.experiments import EXPERIMENTS as EXPERIMENTS
from chemrefine.engines.qiskit.experiments import ExperimentResult as ExperimentResult
from chemrefine.engines.qiskit.experiments import load_experiments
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
from chemrefine.engines.qiskit.options import ComponentSelection
from chemrefine.engines.qiskit.provenance import ScientificInput, experiment_provenance
from chemrefine.engines.qiskit.registry import REGISTRIES
from chemrefine.engines.qiskit.registry import ComponentRegistry as ComponentRegistry
from chemrefine.errors import ConfigError
from chemrefine.io import write_tree_file
from chemrefine.state import JobBatch, StepContext, StepInputs, StepResults


class QiskitExperimentOptions(EngineOptions):
    """One named quantum workflow and its validated artifact allocation limit."""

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


def validate_experiment(options: QiskitExperimentOptions) -> None:
    """Resolve typed scientific options without importing optional SDKs."""
    from chemrefine.engines.qiskit.experiment_outputs import require_experiment_output

    component = EXPERIMENTS.options_for(options.experiment)
    require_experiment_output(options.experiment.name)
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
    resolved = QiskitExperimentOptions.from_raw(options)
    validate_experiment(resolved)
    recorded, inputs = resolved.recorded_options()
    result: ExperimentResult = EXPERIMENTS.build(
        resolved.experiment,
        cores=resolved.cores,
        device=resolved.device,
        max_output_bytes=resolved.max_output_bytes,
    )
    return write_bundle(
        output_path,
        kind=result.kind,
        arrays=result.arrays,
        metadata={
            **result.metadata,
            "resolved_options": recorded,
            "input_files": {name: source.identity() for name, source in inputs.items()},
            "execution_provenance": experiment_provenance(resolved.experiment),
        },
        max_bytes=resolved.max_output_bytes,
    )


@register("qiskit-experiment")
class QiskitExperimentEngine(QiskitInputs):
    """Run one artifact-producing quantum experiment through the shared scheduler."""

    name: ClassVar[str] = "qiskit-experiment"
    options_cls: ClassVar[type[QiskitExperimentOptions]] = QiskitExperimentOptions
    preflight_refuses: ClassVar[str] = "unknown experiments, invalid options or unsupported devices"
    output_globs: ClassVar[tuple[str, ...]] = ("*.json", "*.npz", "*.qpy")

    def component_catalog(self) -> dict[str, ComponentCategory]:
        """Publish registered experiment schemas using the validating model's default."""
        return {"experiment": EXPERIMENTS.describe(self.options_cls().experiment.name)}

    def _options(self, ctx: StepContext) -> QiskitExperimentOptions:
        """Read the same strict model used by preflight, schema and provisioning."""
        return self.options_cls.from_raw(ctx.step_cfg.engine_options())

    def backend_requirement(self, options: Mapping[str, Any] | None) -> BackendRequirement:
        """Resolve the selected experiment's declared worker environment."""
        resolved = self.options_cls.from_raw(options)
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
        """Locate files declared by the selected experiment's option model."""
        return self.options_cls.from_raw(options).input_references()

    def check_step(self, step_cfg: StepConfig, *, charge: int, multiplicity: int) -> None:
        """Refuse invalid science before any upstream step submits work."""
        validate_experiment(self.options_cls.from_raw(step_cfg.engine_options()))
        if step_cfg.on_failure != "stop":
            raise ConfigError("qiskit-experiment requires on_failure: stop for its single artifact")

    def run_dir(self, ctx: StepContext) -> Path:
        """Locate the one scheduled job without relying on submission state."""
        return ctx.step_dir / "experiment"

    def artifact(self, ctx: StepContext) -> Path:
        """Locate the descriptor that commits this experiment's complete output."""
        return self.run_dir(ctx) / "artifact.json"

    def prepare(self, ctx: StepContext) -> StepInputs:
        """Render a thin worker with the scheduler's granted CPU budget."""
        options = self._options(ctx).model_copy(update={"cores": self.slurm_layout(ctx)[1]})
        script = self.run_dir(ctx) / "experiment.py"
        serialized = json.dumps(options.model_dump(mode="json"), allow_nan=False)
        write_tree_file(
            script,
            "from pathlib import Path\nimport json\n"
            "from chemrefine.engines.qiskit.experiment import run_experiment\n"
            f"run_experiment(json.loads({serialized!r}), Path('artifact.json'))\n",
        )
        return StepInputs(files=((script, self.artifact(ctx), "experiment"),))

    def submit(self, inputs: StepInputs, ctx: StepContext) -> JobBatch:
        """Use ChemRefine's common local/SLURM dispatch and resource accounting."""
        from chemrefine.engines import _execution

        return _execution.run_batch(self, inputs, ctx)

    def validate_outputs(self, inputs: StepInputs, ctx: StepContext) -> None:
        """Validate bundle integrity and the selected scientific product without providers."""
        from chemrefine.engines.qiskit.experiment_outputs import validate_experiment_output

        options = self._options(ctx)
        bundle = read_bundle(self.artifact(ctx), max_bytes=options.max_output_bytes)
        validate_experiment_output(
            options.experiment.name,
            bundle,
            EXPERIMENTS.options_for(options.experiment).model_dump(mode="json"),
        )

    def parse(self, inputs: StepInputs, ctx: StepContext) -> StepResults:
        """Validate the product and return the prior structures without new lineage."""
        self.validate_outputs(inputs, ctx)
        return StepResults(structures=ctx.prev_state.structures)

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
        return (("experiment", self._options(ctx).experiment.name),)


load_experiments()
