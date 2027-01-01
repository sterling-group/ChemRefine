"""``QchemEngine`` — Q-Chem as a per-structure job engine, registered as ``"qchem"``.

A :class:`~chemrefine.engines._job.JobEngine`: it supplies only Q-Chem-specific primitives —
write the ``.in`` (:mod:`chemrefine.engines.qchem.input`), give the run command, parse the
``.out`` (:mod:`chemrefine.engines.qchem.output`) — while the shared base handles
``prepare`` / ``submit`` / ``parse`` and :mod:`chemrefine.engines._execution` runs the batch.

What shapes this engine, and how each is answered:

* **Parallelism is CLI-side** (``-nt`` threads, ``-mpi -np`` ranks), never in the input
  file — so the numbers live in the YAML (``options.cores`` / ``options.nprocs``) and
  :meth:`QchemEngine.slurm_layout` spells them to SLURM as ``(1, threads)`` or
  ``(ranks, threads)``.
* **The install is an environment**, not one binary: the ``qchem`` wrapper needs ``QC`` (and
  ``QCAUX``, which Q-Chem itself defaults to ``$QC/qcaux`` when unset — the manual says so,
  and the run block spells that default visibly). Both come from the config's
  ``executables`` map (machine facts); a cluster with
  ``module load qchem`` in its header needs neither.
* **Scratch is ``QCSCRATCH`` + a savename**: the per-job ``$WORK_DIR`` *is* the QCSCRATCH
  role, and the savename (the structure stem, derived in bash so the array sentinel
  survives) is what makes Q-Chem keep its key scratch files instead of deleting them —
  ``options.save`` then copies that directory home via the run block's cleanup.
* **Memory is ``mem_total``** in the ``$rem`` block — declared to the scheduler through
  :meth:`memory_mb`, no headroom factor (qqchem accepts a
  ``mem_total`` up to the full allocation).

NMS-capable: :meth:`nms_input_info` reads the template's ``JOBTYPE`` facts, and
the frequency values ride on each parsed structure (see the output module's mode-index
contract).
"""

from __future__ import annotations

import shlex
from pathlib import Path
from typing import ClassVar

from chemrefine.config import StepConfig
from chemrefine.engines._job import JobEngine
from chemrefine.engines.api import NmsInputInfo, ParsedResult, RunBlock, register
from chemrefine.engines.qchem import input as qchem_input
from chemrefine.engines.qchem import inspect, output
from chemrefine.engines.qchem.options import QchemOptions
from chemrefine.errors import ConfigError
from chemrefine.ids import StepTemplate, require_template, step_relative
from chemrefine.state import StepContext


@register("qchem")
class QchemEngine(JobEngine):
    """Q-Chem engine — one job per structure, threads by default, MPI opt-in."""

    name: ClassVar[str] = "qchem"
    monitor_format: ClassVar[str] = "orientation"
    label: ClassVar[str] = "Q-Chem"

    @staticmethod
    def role_intent(text: str) -> str:
        """Interpret a stationary search or a standalone frequency request."""
        info = inspect.inspect_template(text)
        if info.is_ts:
            return "T13"
        if info.has_freq and info.operation == "sp":
            return "T20"
        return info.operation

    template_suffix: ClassVar[str] = "in"
    output_suffix: ClassVar[str] = "out"
    # The comment deliberately never spells a section name: the input writer's block regexes
    # are line-anchored, but a starter that does not mention them is one whose rendering can
    # never depend on that anchoring.
    template_starter: ClassVar[str] = (
        "$comment\n"
        "Q-Chem starter — ChemRefine swaps each structure's geometry into the first\n"
        "coordinate block below.\n"
        "$end\n"
        "\n"
        "$molecule\n"
        "0 1\n"
        "H 0.0 0.0 0.0\n"
        "$end\n"
        "\n"
        "$rem\n"
        "  jobtype     opt\n"
        "  method      b3lyp\n"
        "  basis       def2-svp\n"
        "  ! Q-Chem runs at 2000 MB without the next line, however much SLURM grants\n"
        "  mem_total   4000\n"
        "$end\n"
    )
    """What ``chemrefine scaffold`` writes for a missing ``stepN.in`` — see
    :attr:`~chemrefine.engines.api.TemplateDriven.template_starter`."""
    preflight_refuses: ClassVar[str] = (
        "a `device: cuda` or `backend_python` the shared options accept but nothing here "
        "reads, refused before a GPU is charged or an interpreter named for a job that "
        "launches the same command either way; and a template a structure's geometry cannot "
        "be put into faithfully — `input_bohr`, or a job-1 `$molecule` split into fragments"
    )
    operations: ClassVar[tuple[str, ...]] = tuple(sorted(output.known_operations()))
    """The ``operation:`` vocabulary this engine interprets — the parser dispatch's own
    set (see :class:`~chemrefine.engines.api.OperationsDeclaring`), derived rather than
    restated so the dropdown, the schema document and the t=0 check cannot disagree with
    what :func:`~chemrefine.engines.qchem.output.parse_output` accepts."""
    desktop_setup: ClassVar[dict[str, dict[str, str]]] = {
        "qchem": {
            "title": "Q-Chem",
            "provider": "Q-Chem, Inc.",
            "access": (
                "Have your order number and registration email ready. "
                "ChemRefine can download the official installer for you."
            ),
            "primary": "View requirements",
            "url": "https://www.q-chem.com/install/",
            "alternative": "Request a trial",
            "alternative_url": "https://www.q-chem.com/try/",
            "guide": "https://www.q-chem.com/install/",
            "installer": "qcinstall.sh",
            "destination_mode": "prompt",
            "terms": "https://www.q-chem.com/purchase/license/",
            "folder_prompt": (
                r"(?m)^ *Please specify the path of the new Q-Chem (?:installation )?directory,"
                r" *\n *(?:or type 'x' to exit|type 'x' to exit program, <Enter> to use "
                r"\(/usr/local/qchem\)) *\n\s*>\s*\Z"
            ),
            "sha256": "87c13f3950ca7d76e8c97af34f8ecfe7fefef3324c063ca193531faa06abc87d",
            "license_name": "qchem.license.dat",
            "download": "https://downloads.q-chem.com/qcinstall.sh",
            "pattern": r"qcinstall\.sh",
            "hint": "Choose the installation folder containing bin/qchem and qcaux.",
        }
    }
    desktop_programs: ClassVar[dict[str, tuple[str, ...]]] = {"qchem": ()}
    desktop_folders: ClassVar[dict[str, tuple[str, ...]]] = {
        "qchem": ("qchem", "Q-Chem", "QChem", "qchem6", "qchem7", "qchem630", "qchem700"),
    }
    desktop_directories: ClassVar[dict[str, tuple[str, str]]] = {"qchem": ("qc", "qcaux")}
    """The desktop checks the executable, its installation root and the auxiliary directory."""
    executable_keys: ClassVar[tuple[str, ...]] = ("qchem", "qc", "qcaux")
    """Satisfies :class:`~chemrefine.engines.api.ExecutablesDeclaring`: the launcher, then
    the two install roots the run block exports as ``QC`` and ``QCAUX``."""
    frequency_request: ClassVar[str] = (
        "`jobtype freq`, alone or chained after another job with @@@, or "
        "`final_vibrational_analysis true` in the $geom_opt block"
    )
    """Satisfies :class:`~chemrefine.engines.api.NmsCapableEngine`: every spelling
    :func:`~chemrefine.engines.qchem.inspect.inspect_template` counts as a frequency job."""
    output_globs: ClassVar[tuple[str, ...]] = ("*.out", "*.fchk")
    """Result files copied back out of ``$WORK_DIR``.

    The ``.out`` is written straight to ``$OUTPUT_DIR`` (a redirect, so it live-tails); the
    glob still covers a template that writes extra ``.out`` artifacts.
    ``.fchk`` is what a ``GUI=2`` job leaves beside the run for visualisation tooling."""

    options_cls: ClassVar[type[QchemOptions]] = QchemOptions

    # -- input -------------------------------------------------------------

    def build_input(
        self,
        *,
        xyz_path: Path,
        template: StepTemplate,
        input_path: Path,
        output_path: Path,
        ctx: StepContext,
    ) -> None:
        """Write one Q-Chem ``.in`` — the geometry into job 1's ``$molecule`` block."""
        qchem_input.build_input(
            xyz_path=xyz_path,
            template=template,
            output_path=input_path,
            charge=ctx.charge,
            multiplicity=ctx.multiplicity,
        )

    # -- preflight ---------------------------------------------------------

    def check_step(self, step_cfg: StepConfig, *, charge: int, multiplicity: int) -> None:
        """Refuse what is decidable from the config alone, before any job runs.

        The two knobs the shared options model accepts that nothing here reads:
        ``device: cuda`` would charge a GPU against ``max_gpus`` and pick the cuda header
        (:func:`chemrefine.engines._execution._header_name`) for a job that launches the
        same command whatever the device — Q-Chem's own GPU path, the wrapper's ``-gpu``
        flag, is not wired — and ``backend_python`` names an interpreter for a program that
        is not a Python backend. Both fire at the run's t=0 walk and in ``chemrefine
        validate``. ``charge`` / ``multiplicity`` are unread — the signature is the
        capability's.
        """
        opts = self.options_cls.from_raw(step_cfg.engine_options())
        if opts.device != "cpu":
            raise ConfigError(
                f"step {step_cfg.step}: `device: {opts.device}` on a Q-Chem step — the engine "
                f"launches the same command whatever the device and reads no GPU, so the knob "
                f"would only charge a GPU against max_gpus and pick the cuda header for a job "
                f"that uses neither. Leave it unset."
            )
        if opts.backend_python is not None:
            raise ConfigError(
                f"step {step_cfg.step}: `backend_python` on a Q-Chem step — Q-Chem is a program "
                f"named in `executables`, not a Python backend, so nothing reads it. Remove it."
            )

    def check_template(self, ctx: StepContext, template: StepTemplate) -> None:
        """Satisfies :class:`~chemrefine.engines.api.TemplateChecking`: the template must be
        one each structure's geometry can be put into faithfully
        (:func:`~chemrefine.engines.qchem.input.require_fillable`), refused by the run's t=0
        walk and by ``chemrefine validate`` before anything runs. ``ctx`` is unread — the
        signature is the capability's."""
        qchem_input.require_fillable(template)

    # -- run ---------------------------------------------------------------

    def _opts(self, ctx: StepContext) -> QchemOptions:
        """This step's validated options — the single reader of the YAML knobs.

        Strict, over the engine's share of the mapping (:meth:`~chemrefine.config.StepConfig.
        engine_options`, which keeps the NMS knobs out of the read): every knob here reaches
        the command line and the SLURM layout, and nothing else reads the mapping, so a
        misspelled one has no reader to fall back on. Read leniently, ``core: 8`` would be
        dropped and the job would run on one thread at full wall-clock cost.
        """
        return self.options_cls.from_raw(ctx.step_cfg.engine_options())

    def pal(self, ctx: StepContext) -> int:
        """Total cores one job uses: threads, times MPI ranks when the step opts in."""
        opts = self._opts(ctx)
        return opts.cores * (opts.nprocs or 1)

    def slurm_layout(self, ctx: StepContext) -> tuple[int, int]:
        """Threads are ``(1, cores)``; MPI is ``(nprocs, cores)``.

        The pure-OpenMP case clamps to ``max_cores`` like every default layout — one
        process can use fewer threads than asked. An MPI layout is **not** clamped: its
        factorization is the job's shape, so exceeding the budget is refused
        (:func:`~chemrefine.engines.check_batch`, at the run's start) rather than silently
        reshaped.
        """
        opts = self._opts(ctx)
        if opts.nprocs is None:
            return (1, min(opts.cores, ctx.max_cores))
        return (opts.nprocs, opts.cores)

    def memory_mb(self, ctx: StepContext) -> int | None:
        """The peak ``mem_total`` the template declares.

        No headroom factor: ``mem_total`` is the whole job's
        declaration and qqchem accepts one up to the full SLURM allocation. ``None`` when
        the template declares nothing — the header's memory policy stands.
        """
        return inspect.inspect_template(
            require_template(ctx.template, label=self.label).text
        ).mem_total_mb

    def _executable(self, ctx: StepContext) -> str:
        """The qchem invocation: explicit ``executables.qchem`` → ``$QC/bin/qchem`` → bare.

        The middle form is spelled with the *variable*, not the configured path: the run
        block exports ``QC`` (quoted) just above, so the command stays readable in the
        script and cannot disagree with the environment Q-Chem's own wrapper reads.
        """
        explicit = ctx.executables.get("qchem")
        if explicit:
            return shlex.quote(explicit)
        if ctx.executables.get("qc"):
            return '"$QC/bin/qchem"'
        return "qchem"

    def _parallel_flags(self, ctx: StepContext) -> str:
        """qqchem's exact emission: ``-nt N`` for threads; ``-mpi -np P [-nt N]`` for MPI.

        ``-mpi`` selects Q-Chem's MPI build and its own ``mpirun_qchem``; without it ``-np``
        is ignored and the serial binary runs threaded, which is why the two flags travel
        together.
        """
        ntasks, threads = self.slurm_layout(ctx)
        if self._opts(ctx).nprocs is None:
            return f"-nt {threads}"
        if threads > 1:
            return f"-mpi -np {ntasks} -nt {threads}"
        return f"-mpi -np {ntasks}"

    def run_block(self, ctx: StepContext, inp_path: Path, out_path: Path) -> RunBlock:
        """The Q-Chem environment, the invocation, and the opt-in scratch copy-back.

        ``QCSCRATCH`` is the job's own ``$WORK_DIR``; the savename (structure stem, derived
        in bash so the job-array ``$INP_NAME`` sentinel still expands) makes Q-Chem keep its
        key scratch files there. ``QCAUX`` is exported only when configured or derivable:
        an explicit ``executables.qcaux`` wins (installs that keep qcaux *beside* the QC
        root), else ``$QC/qcaux`` — Q-Chem's own documented default, spelled visibly. The
        cleanup line runs inside the script's single EXIT trap, so a ``save: true`` step
        keeps its scratch on every exit path.
        """
        opts = self._opts(ctx)
        _ntasks, threads = self.slurm_layout(ctx)
        lines: list[str] = []
        qc = ctx.executables.get("qc")
        qcaux = ctx.executables.get("qcaux")
        if qc:
            lines.append(f"export QC={shlex.quote(qc)}")
            lines.append(
                f"export QCAUX={shlex.quote(qcaux)}" if qcaux else 'export QCAUX="$QC/qcaux"'
            )
            lines.append('export PATH="$PATH:$QC/bin:$QC/bin/perl"')
        elif qcaux:
            lines.append(f"export QCAUX={shlex.quote(qcaux)}")
        lines += [
            'export QCSCRATCH="$WORK_DIR"',
            f"export OMP_NUM_THREADS={threads}",
            f"export QC_THREADS={threads}",
            f'QCSAVE="{inp_path.name}"; QCSAVE="${{QCSAVE%.*}}"',
            f"{self._executable(ctx)} {self._parallel_flags(ctx)} "
            f'{inp_path.name} "$OUTPUT_DIR/{out_path.name}" "$QCSAVE"',
        ]
        # Guarded expansions, because the exit trap is armed *before* the body runs under
        # `set -u`: a TERM landing in that window reaches this cleanup with QCSAVE unset,
        # and a bare `$QCSAVE` is then a nounset abort *inside the handler* — taking the
        # copy-back, the output_dirs copy and the runlog footer with it (`set +e` does not
        # suppress nounset). The `-n` test also keeps an empty QCSAVE from turning the
        # source into a bare scratch root. The rule is held for every engine by
        # `test_every_cleanup_survives_the_armed_trap_window`.
        # A save directory the job never wrote is nothing to copy; one it wrote and cannot
        # bring home is a result left in scratch, which the handler is told the way it
        # tells itself (`scratch_kept`, see `RunBlock.cleanup`).
        cleanup = (
            'if [ -n "${QCSAVE:-}" ] && [ -e "${QCSCRATCH:-}/${QCSAVE:-}" ]; then '
            'cp -r -- "${QCSCRATCH:-}/${QCSAVE:-}" "$OUTPUT_DIR/" || scratch_kept=true; fi'
            if opts.save
            else ""
        )
        return RunBlock(body="\n".join(lines), cleanup=cleanup)

    def extra_header_fields(self, ctx: StepContext) -> tuple[tuple[str, object], ...]:
        """Record which qchem binary ran in the runlog header — as raw text, never ``$QC``.

        The configured path text itself, derived by the same precedence
        :meth:`_executable` uses, and deliberately not its quoted invocation; never
        ``$QC``. The header executes *before* the run block that exports ``QC``, under the
        script's ``set -euo pipefail``, where an unset ``$QC`` in a heredoc is fatal, so
        every job configured the documented way (``executables: {qc: …}``, no explicit
        ``qchem``) would die at its own header, before the trap is armed: no footer, no
        copy-back, the whole step ledgered ``output missing``.
        :func:`chemrefine.job_log.bash_header` refuses any ``$``-carrying field value
        outright.
        """
        explicit = ctx.executables.get("qchem")
        qc = ctx.executables.get("qc")
        recorded = explicit or (f"{qc}/bin/qchem" if qc else "qchem")
        return (("qchem_executable", recorded),)

    # -- parse -------------------------------------------------------------

    def infer_operation(self, template: StepTemplate) -> str:
        """Satisfies :class:`~chemrefine.engines.api.OperationInferring`: the run type the
        template's ``JOBTYPE`` facts name, through the one reader
        :mod:`~chemrefine.engines.qchem.inspect` already is."""
        return inspect.inspect_template(template.text).operation

    def reads_alike(self, first: str, second: str) -> bool:
        """Satisfies :class:`~chemrefine.engines.api.OperationInferring`: always, because one
        assembler (:mod:`~chemrefine.engines.qchem.output`) reads every operation's output,
        and a job type with no reader of its own yet, as its final structure."""
        return True

    def parse_one(
        self, output_path: Path, structure_id: str, ctx: StepContext
    ) -> list[ParsedResult]:
        """Parse one Q-Chem output — energy, final geometry, and the NMS frequency feed.

        The output is read as the step's operation (:attr:`~chemrefine.state.StepContext.
        operation`), resolved once with its context and keyed by every row, so no output
        re-reads the template. One the parser dispatch has no reader for yet — a scan's
        ``pes``, a reaction path's ``irc``, a trajectory's ``md`` — is read as its final
        structure, as the run said when it started
        (:func:`~chemrefine.engines.api.operation_notice`): a job type runs and yields
        something usable the day it appears in a template, and fans out into its geometries
        the day its reader joins the dispatch, with no edit here. An explicit ``operation:``
        is held to :attr:`operations` at the run's t=0 walk
        (:func:`~chemrefine.engines.api.check_operation`), so only an inferred one is read this
        way. A context built while its template could not be read carries no operation; the
        output then reads the template itself, through the reader that refuses it by name.

        A reason for an output it cannot use names that output relative to the step
        (:func:`~chemrefine.ids.step_relative`), so it still points at the file once the
        tree is copied or moved.
        """
        operation = ctx.operation
        if operation is None:
            operation = self.infer_operation(require_template(ctx.template, label=self.label))
        src = step_relative(output_path, ctx.step_dir)
        if ctx.step_cfg.operation is None and operation not in output.known_operations():
            return output.parse_qchem(output_path, src=src)
        return output.parse_output(output_path, operation, src=src)

    # -- nms hook (the only engine-specific half of chemrefine.nms) --------

    def nms_input_info(self, ctx: StepContext) -> NmsInputInfo:
        """Whether the template runs a TS search and computes frequencies (``JOBTYPE`` scan)."""
        info = inspect.inspect_template(require_template(ctx.template, label=self.label).text)
        return NmsInputInfo(is_transition_state=info.is_ts, computes_frequencies=info.has_freq)

    def parse_frequency_output(self, output_path: Path) -> list[ParsedResult]:
        """Re-parse one finished ``.out`` ctx-free — the viewer half of NMS capability."""
        return output.parse_qchem(output_path)
