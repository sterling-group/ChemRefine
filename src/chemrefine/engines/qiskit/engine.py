"""Template-driven ChemRefine engine that launches the modular Qiskit runner."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar, cast

from chemrefine.config import Config, StepConfig
from chemrefine.engines._script import ScriptEngine
from chemrefine.engines._script.contract import SCRIPT_OUTPUT, OutputField
from chemrefine.engines._script.render import json_placeholder
from chemrefine.engines.api import (
    CalculationEngine,
    ComponentCategory,
    InputLink,
    OperationProfile,
    ParsedResult,
    RunBlock,
    register,
)
from chemrefine.engines.qiskit.backend import QiskitBackend
from chemrefine.engines.qiskit.experiment import (
    EXPERIMENTS,
    REPORT_OPERATIONS,
    SOURCE_FIELDS,
    ReportOptions,
)
from chemrefine.engines.qiskit.input_files import typed_input_references
from chemrefine.engines.qiskit.journal import read_journal
from chemrefine.engines.qiskit.options import QiskitOptions
from chemrefine.engines.qiskit.workflow import validate_options
from chemrefine.errors import ConfigError
from chemrefine.ids import StepTemplate
from chemrefine.state import StepContext, StepInputs


@register("qiskit")
class QiskitEngine(
    QiskitBackend,
    ScriptEngine[QiskitOptions],
):
    """Single Qiskit entry point for molecular energies and scientific reports."""

    name: ClassVar[str] = "qiskit"
    gui_module: ClassVar[str] = __package__ + ".gui"
    qualification_module: ClassVar[str] = __package__ + ".qualification"
    operations: ClassVar[tuple[str, ...]] = ("sp", *REPORT_OPERATIONS)
    label: ClassVar[str] = "Qiskit Nature"
    provider_journal = staticmethod(read_journal)
    options_cls: ClassVar[type[QiskitOptions]] = QiskitOptions
    output_globs: ClassVar[tuple[str, ...]] = ("*.json", "*.xyz", "*.npz", "*.qpy")
    output_fields: ClassVar[tuple[OutputField, ...]] = (
        *SCRIPT_OUTPUT,
        OutputField("engine_metadata", field=None, finite=False),
    )
    """Keep Qiskit diagnostics in its raw JSON without extending structure records."""
    template_starter: ClassVar[str] = (
        "# Qiskit Nature single-point calculation; scientific choices come from options.\n"
        "$OUTPUT_CONTRACT"
        "import json\n"
        "\n"
        "from chemrefine.engines.qiskit.workflow import run_job\n"
        "\n"
        "result = run_job(\n"
        '    "$XYZ_PATH",\n'
        "    charge=$CHARGE,\n"
        "    multiplicity=$MULTIPLICITY,\n"
        '    options=json.loads("$OPTIONS_JSON"),\n'
        '    artifact_dir=".",\n'
        ")\n"
        "\n"
        "energy_hartree = result.energy_hartree\n"
        "engine_metadata = result.as_metadata()\n"
        "if result.converged is not None:\n"
        "    converged = result.converged\n"
    )
    preflight_refuses: ClassVar[str] = (
        "unknown Qiskit components, mismatched operations, invalid sources or "
        "incompatible algorithm, ansatz and estimator selections"
    )

    def for_step(self, step: StepConfig) -> CalculationEngine:
        """Select a lifecycle without reading files, constructing providers or mutating state."""
        if step.operation not in REPORT_OPERATIONS:
            return self
        from chemrefine.engines.qiskit.experiment import report_jobs

        return report_jobs(step)

    def input_link(self, config: Config, step: StepConfig) -> InputLink | None:
        """Request only the upstream products that this report will consume."""
        if step.options.get("source") is None:
            return None
        from chemrefine.engines.qiskit.links import plan_link

        return plan_link(config, step)

    def hardware_targets(self, step: StepConfig) -> tuple[str, ...]:
        """Keep simulated and explicit retrieval paths separate from new QPU submissions."""
        from chemrefine.engines.qiskit.estimates import runtime_controls

        return tuple(
            provider.backend_name
            for provider in runtime_controls(step).values()
            if provider.backend_name and not provider.retrieve_job_ids
        )

    def describe_work(self, step: StepConfig) -> str:
        """Show the selected method and provider, including automatically planned exports."""
        from chemrefine.engines.api import ProvisionableEngine

        adapter = self.for_step(step)
        raw = step.engine_options()
        if step.operation in REPORT_OPERATIONS:
            report = ReportOptions.from_raw(raw)
            selected = report.algorithm
            settings = EXPERIMENTS.options_for(report.worker_options(preflight=True).experiment)
            budgets = settings.model_dump()
            parts = [selected.name]
            if selected.name == "pauli_estimation":
                from chemrefine.engines.qiskit.runtime_options import RuntimeEstimatorOptions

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
                        "subexperiment"
                        if key == "cutting"
                        else "structure"
                        if report.source
                        else "job"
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
        if step_targets := self.hardware_targets(step):
            from chemrefine.engines.qiskit.estimates import runtime_controls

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

    @staticmethod
    def role_methods() -> dict[str, tuple[str, ...]]:
        """Read live method names without building any option schemas."""
        from chemrefine.engines.qiskit.registry import ALGORITHMS

        return {
            "sp": tuple(sorted(ALGORITHMS.names())),
            **{
                op: tuple(
                    sorted(n for n in EXPERIMENTS.names() if EXPERIMENTS.spec(n).operation == op)
                )
                for op in REPORT_OPERATIONS
            },
        }

    def operation_profiles(self) -> dict[str, OperationProfile]:
        """Describe each operation with its own options and compatible methods."""
        registered = self.role_methods()
        profiles = {
            "sp": OperationProfile(
                True,
                self.options_cls.model_json_schema(),
                ("provisionable", "streaming"),
                registered["sp"],
                default=True,
            )
        }
        for op in REPORT_OPERATIONS:
            methods = registered[op]
            profiles[op] = OperationProfile(
                False,
                ReportOptions.model_json_schema(),
                ("artifact", "provisionable"),
                methods,
                tuple(n for n in methods if n in SOURCE_FIELDS),
            )
        return profiles

    def component_catalog(self) -> dict[str, ComponentCategory]:
        """Describe the current registry using the same defaults as job validation."""
        from chemrefine.engines.qiskit.registry import REGISTRIES

        defaults = self.options_cls().component_selections()
        categories = {
            category: registry.describe(defaults[category].name)
            for category, registry in REGISTRIES.items()
        }
        categories["experiment"] = EXPERIMENTS.describe("lattice_dynamics")
        return categories

    def check_step(self, step_cfg: StepConfig, *, charge: int, multiplicity: int) -> None:
        """Validate the existing component graph before any pipeline step submits."""
        opts = self.options_cls.from_raw(step_cfg.engine_options())
        if opts.algorithm.name in EXPERIMENTS.names():
            operation = EXPERIMENTS.spec(opts.algorithm.name).operation
            raise ConfigError(f"algorithm {opts.algorithm.name!r} requires operation: {operation}")
        validate_options(opts)

    def input_file_options(self, options: Mapping[str, Any]) -> tuple[tuple[str | int, ...], ...]:
        """Declare molecular integral inputs through the shared typed file capability."""
        return tuple(
            reference.location
            for reference in typed_input_references(self.options_cls.from_raw(options))
        )

    def input_file_dependencies(
        self, options: Mapping[str, Any], files: Mapping[str, Path]
    ) -> Mapping[str, Path]:
        """Include integral bundle payloads in content-sensitive pipeline identity."""
        from chemrefine.engines.qiskit.bundles import bundle_dependencies
        from chemrefine.input_files import option_pointer

        references = typed_input_references(self.options_cls.from_raw(options))
        pointers = {
            option_pointer(reference.location)
            for reference in references
            if reference.file_format == "quantum_bundle"
        }
        return {
            f"{pointer.lstrip('/')}/{key}": payload
            for pointer, path in files.items()
            if pointer in pointers
            for key, payload in bundle_dependencies(path).items()
        }

    def prepare(self, ctx: StepContext) -> StepInputs:
        """Repeat the preflight checks for recovery callers, then render the inputs."""
        self.check_step(ctx.step_cfg, charge=ctx.charge, multiplicity=ctx.multiplicity)
        return super().prepare(ctx)

    def validate_outputs(self, inputs: StepInputs, ctx: StepContext) -> None:
        """Validate referenced state bundles before serving cached results."""
        for _input_path, output_path, _identity in inputs.files:
            self._validate_output(output_path, ctx)

    def _validate_output(self, output_path: Path, ctx: StepContext) -> None:
        """Check the native descriptor and its required state or circuit payloads."""
        from chemrefine.engines.qiskit.state_io import validate_state_references

        resolved = self.options_cls.from_raw(ctx.step_cfg.engine_options())
        circuit_limit = resolved.circuit_export.max_bytes if resolved.circuit_export else 33554432
        validate_state_references(output_path, circuit_max_bytes=circuit_limit, options=resolved)

    def parse_one(
        self, output_path: Path, structure_id: str, ctx: StepContext
    ) -> list[ParsedResult]:
        """Parse a new or rebuilt structure and validate its required native payloads."""
        parsed = super().parse_one(output_path, structure_id, ctx)
        self._validate_output(output_path, ctx)
        return parsed

    def output_dirs(self, ctx: StepContext) -> tuple[str, ...]:
        """Preserve reusable states, checkpoints and provider records from scratch."""
        return ("checkpoints", "provider_jobs")

    def run_block(self, ctx: StepContext, inp_path: Path, out_path: Path) -> RunBlock:
        """Keep provider job records in the durable directory before scratch copy-back."""
        block = super().run_block(ctx, inp_path, out_path)
        return replace(
            block,
            body='export CHEMREFINE_PROVIDER_JOURNAL_DIR="$OUTPUT_DIR/provider_jobs"\n'
            + block.body,
        )

    def build_input(
        self,
        *,
        xyz_path: Path,
        template: StepTemplate,
        input_path: Path,
        output_path: Path,
        ctx: StepContext,
    ) -> None:
        """Render the worker with the scheduler's granted CPU budget.

        Aer explicitly sets ``max_parallel_threads`` from the worker options, so the
        thread environment alone cannot enforce the scheduler's clamp. Give the shared
        renderer a copied context with that same grant; both JSON placeholders then
        agree, while the user's requested options and standalone runner remain unchanged.
        """
        ntasks, cpus_per_task = self.slurm_layout(ctx)
        worker_step = ctx.step_cfg.model_copy(
            update={"options": {**ctx.step_cfg.options, "cores": ntasks * cpus_per_task}}
        )
        super().build_input(
            xyz_path=xyz_path,
            template=template,
            input_path=input_path,
            output_path=output_path,
            ctx=replace(ctx, step_cfg=worker_step),
        )

    def _vars_from(self, opts: QiskitOptions) -> dict[str, object]:
        """Preserve the original Qiskit placeholder using the shared JSON escaping."""
        validate_options(opts)
        return {"QISKIT_OPTIONS_JSON": json_placeholder(opts.as_job_spec())}
