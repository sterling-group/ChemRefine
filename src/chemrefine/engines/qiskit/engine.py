"""Template-driven ChemRefine engine that launches the modular Qiskit runner."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar

from chemrefine.config import StepConfig
from chemrefine.engines._input_files import TypedInputReference, typed_input_references
from chemrefine.engines._script import ScriptEngine
from chemrefine.engines._script.contract import SCRIPT_OUTPUT, OutputField
from chemrefine.engines._script.render import json_placeholder
from chemrefine.engines.api import ComponentCategory, RunBlock, register
from chemrefine.engines.qiskit.backend import QiskitBackend, QiskitInputs
from chemrefine.engines.qiskit.options import QiskitOptions
from chemrefine.engines.qiskit.workflow import validate_options
from chemrefine.ids import StepTemplate
from chemrefine.state import StepContext, StepInputs


@register("qiskit")
class QiskitEngine(QiskitInputs, QiskitBackend, ScriptEngine[QiskitOptions]):
    """Direct Qiskit Nature electronic-structure engine."""

    name: ClassVar[str] = "qiskit"
    label: ClassVar[str] = "Qiskit Nature"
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
        "unknown Qiskit components, invalid component options, or incompatible "
        "algorithm, ansatz and estimator selections"
    )

    def component_catalog(self) -> dict[str, ComponentCategory]:
        """Describe the current registry using the same defaults as job validation."""
        from chemrefine.engines.qiskit.registry import REGISTRIES

        defaults = self.options_cls().component_selections()
        return {
            category: registry.describe(defaults[category].name)
            for category, registry in REGISTRIES.items()
        }

    def check_step(self, step_cfg: StepConfig, *, charge: int, multiplicity: int) -> None:
        """Validate the existing component graph before any pipeline step submits."""
        validate_options(self.options_cls.from_raw(step_cfg.engine_options()))

    def input_references(self, options: Mapping[str, Any]) -> tuple[TypedInputReference, ...]:
        """Locate the selected molecular input files."""
        return typed_input_references(self.options_cls.from_raw(options))

    def validate_outputs(self, inputs: StepInputs, ctx: StepContext) -> None:
        """Validate referenced state bundles locally on completion and recovery."""
        from chemrefine.engines.qiskit.artifacts.state_io import validate_state_references

        resolved = self.options_cls.from_raw(ctx.step_cfg.engine_options())
        circuit_limit = resolved.circuit_export.max_bytes if resolved.circuit_export else 33554432
        for _input_path, output_path, _identity in inputs.files:
            validate_state_references(output_path, circuit_max_bytes=circuit_limit)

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
