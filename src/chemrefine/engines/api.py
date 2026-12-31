"""The engine plugin contract + the ``ENGINES`` registry — the public face of ``engines/``.

This is the one module the flat pipeline imports from the engine subsystem: the
:class:`CalculationEngine` / :class:`NmsCapableEngine` / :class:`ProvisionableEngine` Protocols,
the :class:`JobExecutable` provision contract, the DTOs (:class:`ParsedResult`,
:class:`NmsInputInfo`, :class:`BackendRequirement`), and the registry (:data:`ENGINES` /
:func:`register` / :func:`get_engine`). Importing :mod:`chemrefine.engines` registers every
bundled engine, so the orchestrator looks engines up by name and never imports a concrete
engine module.

chemrefine **declares** a small contract; an engine **provides** it. Reusable building blocks
(underscored, never edited to add an engine) live in the subsystem: :class:`._job.JobEngine`
(the per-structure lifecycle), :mod:`._execution` (the scheduler), :class:`._script.ScriptEngine`
(the user-Python-script kind), :mod:`._backend_server` (the ExtOpt server). Plugins are the
bare-named packages under ``engines/``.

Adding a new engine — pick a *kind* and provide the requested pieces
---------------------------------------------------------------------

============================  ==============================  =====================================
Kind                          Base                            The engine provides
============================  ==============================  =====================================
Per-structure program         :class:`._job.JobEngine`        ``build_input`` / ``run_block`` /
(own input format)                                            ``parse_one`` / ``pal`` / ``gpus``
                                                              + the ClassVars
User Python script            :class:`._script.ScriptEngine`  ``template_starter``, usually
                                                              ``_vars_from``
One job, one product          :class:`CalculationEngine` +    ``prepare`` / ``submit`` / ``parse`` /
(a training step)             :class:`ArtifactEngine`         ``artifact`` (+ ``JobExecutable`` to
                                                              run through the scheduler, +
                                                              :class:`TemplateDriven`'s ClassVars
                                                              when it reads a template)
============================  ==============================  =====================================

An engine package may publish a base of its own for the engines that plug into it; the
developer guide lists each shipped one.

* **Capabilities** — never a flag, always a Protocol detected via ``isinstance``. NMS:
  implement :class:`NmsCapableEngine`'s ``nms_input_info`` hook and populate
  ``imaginary_freqs`` / ``frequencies`` / ``normal_modes`` on each parsed ``Structure`` (the
  generic coordinator is :mod:`chemrefine.nms`). Managed backend envs: implement
  :class:`ProvisionableEngine`'s ``backend_requirement`` (the generic provisioner is
  :mod:`chemrefine.engines._provision`).
* **YAML knobs** — a Pydantic model in ``engines/<name>/options.py`` subclassing
  :class:`~chemrefine.engines._options.EngineOptions`; read it in the primitives and declare
  it as ``options_cls`` (the :class:`OptionsDeclaring` capability), so second readers —
  provisioning, schema introspection — resolve the knobs through the engine's own model.
* **Register** — import the class in ``engines/<name>/__init__.py``; the bare-named package is
  **auto-discovered** when :mod:`chemrefine.engines` loads (registration is a side effect), so
  registering changes nothing outside the new package. Legacy YAML spellings map to the
  canonical name in :func:`chemrefine.config_legacy.normalize`.
* **Resources** — an external binary reads its path from ``ctx.executables.get("<key>")``, a
  key the engine declares (:class:`ExecutablesDeclaring`); an importable backend ships as a
  ``pip install chemrefine[<name>]`` extra (imported lazily).
* **Tests** go in ``tests/test_engines_<name>*.py``, and every engine ships a trimmed
  real-output contract fixture under ``tests/data/engines/<name>/`` (enforced by
  ``test_every_registered_engine_ships_a_contract_case``).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from chemrefine.config import Config, StepConfig, fold_engine_name
from chemrefine.engines._options import EngineOptions
from chemrefine.errors import ConfigError, EngineNotFoundError
from chemrefine.ids import StepTemplate, require_template
from chemrefine.state import JobBatch, RowInput, StepContext, StepInputs, StepResults

# Part of the contract this module publishes, not an implementation detail of it: an engine
# returns one from `run_block`, so it reads the type from the same place it reads the
# Protocol. The redundant alias is how a re-export is spelled explicitly, which
# `no_implicit_reexport` requires — importing it for our own annotations would not say that
# the engines importing it from here are meant to.
from chemrefine.state import JobTriple as JobTriple
from chemrefine.state import RunBlock as RunBlock


@runtime_checkable
class CalculationEngine(Protocol):
    """Structural contract every engine must satisfy.

    Three methods, and that is the whole of it: :meth:`prepare` → :meth:`submit` (which
    blocks until the jobs finish) → :meth:`parse`. An engine turns a step's specification
    into a calculation and the calculation's output back into structures. How a run is
    resumed, what a cache key is, whether the template changed since yesterday — none of
    that is an engine's business, which is why nothing here mentions caching.

    Everything else is a *capability*, detected via ``isinstance`` so there is no flag to
    keep in sync: :class:`TemplateDriven` (reads a per-step template),
    :class:`NmsCapableEngine`, :class:`ProvisionableEngine`, :class:`StructureArtifacts`.
    Per-structure *job* engines get the three methods from
    :class:`chemrefine.engines._job.JobEngine` and supply only primitives.
    """

    name: ClassVar[str]
    """The canonical YAML ``engine:`` spelling, on the class.

    A ``ClassVar``, not an instance attribute, because that is what every engine declares
    and what :func:`register` requires: the gate runs on the class without constructing
    anything, so an engine's ``__init__`` never runs at import of the package that defines
    it. Declared as a plain ``name: str``, the Protocol would say an *instance* variable —
    which no engine has — so ``type[Engine]`` would not satisfy it, and a function
    annotating this Protocol would have to take ``object`` instead. That is a typing lie in
    the load-bearing direction: it is the contract every consumer narrows from.
    """

    def prepare(self, ctx: StepContext) -> StepInputs:
        """Write engine-specific input files for this step's seed structures."""
        ...

    def submit(self, inputs: StepInputs, ctx: StepContext) -> JobBatch:
        """Run the prepared inputs (locally or via SLURM); block until all finish."""
        ...

    def parse(self, inputs: StepInputs, ctx: StepContext) -> StepResults:
        """Parse each output file into a :class:`~chemrefine.state.Structure`."""
        ...


class CompletionSink(Protocol):
    """What a scheduler tells when one job finishes, and asks for more work.

    The seam that lets :func:`chemrefine.engines._execution.run_batch` parse and re-run as it
    goes without knowing anything about chemistry: it hands over a finished job and enqueues
    whatever comes back. Everything about *why* a follow-up exists — parsing, classification,
    the one-attempt budget, lineage — belongs to the implementation
    (:class:`chemrefine.lifecycle._QueueSink`).

    Deliberately **not** ``runtime_checkable``: nothing tests it with ``isinstance``, and the
    engine capability that *is* tested is :class:`StreamingSubmit`.
    """

    def on_complete(self, job: JobTriple) -> tuple[JobTriple, ...]:
        """Handle one finished job; return follow-up jobs to enqueue (usually empty)."""
        ...


class _NullSink:
    """A sink that wants to hear nothing and asks for nothing back."""

    def on_complete(self, job: JobTriple) -> tuple[JobTriple, ...]:
        """Discard the completion; there is no follow-up work."""
        return ()


NULL_SINK: CompletionSink = _NullSink()
"""The sink for a caller that only wants the batch run.

``run_batch`` takes a sink always, never ``None``, and this is what "no sink" means. That is
what lets there be **one** submission loop: a queue driven by a sink that never adds to it
submits exactly what it was given and drains it — a fixed batch is that case, not a second loop.
Keeping the two apart would mean two loops answering the same questions about the same budget,
differing only in whether anyone was listening.
"""


@runtime_checkable
class StreamingSubmit(CalculationEngine, Protocol):
    """An engine that can report each job's completion as it happens.

    A capability, detected with ``isinstance`` like every other one here. It is a **separate
    method** rather than an optional argument to :meth:`CalculationEngine.submit` because
    ``runtime_checkable`` only checks that a method *exists*, not its signature — an optional
    parameter would make every engine answer yes and the narrowing would mean nothing.

    Extending :class:`CalculationEngine` is what keeps the check honest in the other
    direction: a satisfying engine must also have ``name`` / ``prepare`` / ``submit`` /
    ``parse``, so a bare object with one convenient method cannot pass.
    """

    def submit_streaming(
        self, inputs: StepInputs, ctx: StepContext, sink: CompletionSink
    ) -> JobBatch:
        """Run the prepared inputs, calling ``sink.on_complete`` as each job finishes."""
        ...


def sweep(inputs: StepInputs, sink: CompletionSink) -> tuple[JobTriple, ...]:
    """Hand every job of an already-drained batch to ``sink``; return its follow-ups.

    What a scheduler that cannot report completions *individually* does instead — the SLURM
    job-array path and :func:`chemrefine.lifecycle._drain`. One function rather than one per
    caller: they are the same three lines, and two copies of "drive the sink over a finished
    batch" would be two places for a follow-up to go missing.
    """
    return tuple(f for job in inputs.files for f in sink.on_complete(job))


@runtime_checkable
class TemplateDriven(CalculationEngine, Protocol):
    """An engine whose step input is rendered from a per-step template.

    **Declarations only — no methods.** This says *which file the engine reads*, not
    anything it does differently, so it costs an implementer three ClassVars and no code.
    :func:`chemrefine.step.build_context` reads the file's name once per step and puts the
    resolved path on :attr:`~chemrefine.state.StepContext.template`; everything downstream —
    the engine rendering it, the cache digesting it — reads that field, and ``chemrefine
    scaffold`` writes :attr:`template_starter` where the file is missing. :func:`register`
    refuses a class that declares some of the three but not all: ``isinstance`` would answer
    no, and the engine would silently read no template.

    A capability rather than part of :class:`CalculationEngine`, because being
    template-driven is genuinely optional: an artifact engine may read a template but write
    no per-structure inputs, and an engine that fabricates or passes structures through
    reads none at all.

    ``template_suffix`` means the template's extension and only that. Declared on
    :class:`~chemrefine.engines._job.JobEngine` instead, it would have to mean the
    per-structure input's extension too, and an engine with one and not the other could not
    declare it at all. ``JobEngine`` reuses it for artifact naming — not by coincidence, but
    because that artifact *is* a copy of the template and shares its extension.
    """

    template_suffix: ClassVar[str]
    """Extension of this engine's step template (``inp`` / ``py``), without the dot."""

    label: ClassVar[str]
    """Human name for this engine's inputs, used in "…​ template not found" errors."""

    template_starter: ClassVar[str]
    """The text ``chemrefine scaffold`` writes for a missing template.

    A minimal echo of the engine's shipped example, with ``$OUTPUT_CONTRACT`` where a script
    engine's harvest comment goes (:mod:`chemrefine.scaffold` fills it from the engine's own
    output contract). Declared on the engine rather than keyed by name in the scaffold, so
    the starter travels with the engine and no central list is edited to add one."""


@runtime_checkable
class WhitespacePathIntolerant(Protocol):
    """An engine whose generated input cannot express a path containing whitespace.

    **Declarations only**, like :class:`TemplateDriven` — one ClassVar carrying the reason,
    so a caller can say *why* without importing the engine that knows. It exists because the
    constraint belongs to the input formats that read a geometry through a
    whitespace-delimited path field, or exec a wrapper through ``sh``, and is invisible
    everywhere else: a format that inlines the geometry, or quotes the path it substitutes,
    is unaffected, and the generated bash quotes everything it interpolates.

    A capability rather than a rule in :mod:`chemrefine.config`, and that placement is the
    whole point. Held at config load it would make *validity depend on where a project sits
    on disk*: a relative ``output_dir`` inherits the config file's directory, so a workflow
    none of whose engines is affected, under ``~/My Drive`` — which runs perfectly well —
    would be refused, and this repository's own example suite would fail whenever the
    checkout path contains a space.
    The rule is :func:`require_whitespace_free`, asked of each such step's *resolved*
    directory before any step runs (:func:`chemrefine.step.check_step_dir`) — resolved,
    which closes the symlinked-parent case a check on the configured value cannot see — and
    again by the engine of each path it writes, at the moment of writing.
    :mod:`chemrefine.validate` reports the same refusal early, as a warning rather than an
    error, because the config is well-formed and only this engine family cannot run under
    that path.
    """

    whitespace_path_reason: ClassVar[str]
    """Why this engine cannot take a path with whitespace — quoted verbatim in the refusal."""


def require_whitespace_free(path: Path, *, what: str, reason: str) -> None:
    """Raise :class:`~chemrefine.errors.ConfigError` if ``path`` contains whitespace.

    The one rule of :class:`WhitespacePathIntolerant`; ``reason`` is the engine's own
    (:attr:`~WhitespacePathIntolerant.whitespace_path_reason`), quoted verbatim, and ``what``
    names the path. Any whitespace counts, not the space alone: a field split on whitespace
    splits on a tab too.
    """
    if re.search(r"\s", str(path)):
        raise ConfigError(
            f"{what} contains whitespace: {str(path)!r}. {reason} — so this step cannot run "
            f"from here. Point `output_dir` at a path without whitespace (a relative one "
            f"inherits the config file's own directory), or move the project. Steps whose "
            f"engine can take such a path are unaffected and need no change."
        )


@runtime_checkable
class AuxFileConsuming(Protocol):
    """An engine whose templates can name auxiliary input files the jobs then read.

    A template can quote a file beside its method settings — a guest geometry, a
    point-charge file — and the job's result then depends on that file's *bytes* exactly
    as it depends on the template text. The template digest covers only the path string,
    so without this hook an edit to the referenced file would change every job's answer
    while every fingerprint stands still, and ``resume`` would serve results computed from
    the old file.

    A capability rather than a rule in :mod:`chemrefine.cache` because only the engine
    knows its template grammar: what counts as a reference is a question each input format
    answers its own way, and the cache module keys
    values it does not interpret. :func:`chemrefine.step.derive_step_key` asks with
    ``isinstance``, the way it asks :class:`OptionsDeclaring` for the options reading,
    and folds the named files' digests into :meth:`chemrefine.cache.StepKey.of`.
    """

    def template_aux_files(self, template: Path) -> Mapping[str, Path]:
        """``template``'s references: as the template writes them → the file jobs read.

        Keyed by the written reference rather than the resolved path so the cache key
        derived from it survives a relocated tree — the resolved path is absolute and
        moves; the written spelling travels with the template.
        """
        ...


@runtime_checkable
class InputFileOptions(Protocol):
    """An engine that declares file-valued leaves in its nested options.

    Paths are tuples of dictionary keys and list indices, relative to ``options``.
    Declare only present, nonempty file references, not output destinations or backend
    interpreters. The core resolves them against the config directory and fingerprints
    their contents; the engine neither imports the cache nor rewrites user options.
    """

    def input_file_options(self, options: Mapping[str, Any]) -> tuple[tuple[str | int, ...], ...]:
        """Return the option paths whose values are input filenames."""
        ...


@runtime_checkable
class InputFileDependencies(Protocol):
    """An engine that reads payload references from declared input manifests.

    The core supplies resolved options and existing declared files keyed by JSON-pointer
    option location. Interpret formats using only the selected component's typed model.
    Return all transitive payloads, keyed by stable logical names and with absolute
    paths resolved relative to their owning manifest. Missing upstream manifests are
    omitted from the input mapping: existence is a preparation-time requirement, not
    a reason to reject a config before an earlier step has produced them. Engines own
    their manifest grammar; the core owns content hashing.
    """

    def input_file_dependencies(
        self, options: Mapping[str, Any], files: Mapping[str, Path]
    ) -> Mapping[str, Path]:
        """Interpret payloads with the selected options, without hashing or mutation."""
        ...


@runtime_checkable
class OptionsDeclaring(Protocol):
    """An engine that declares the Pydantic model validating its ``step.options``.

    Declarations only, like :class:`TemplateDriven` — one ClassVar naming the
    :class:`~chemrefine.engines._options.EngineOptions` subclass the engine itself reads
    its knobs through. A *second* reader of those knobs — provisioning's
    ``backend_python`` (:func:`chemrefine.engines._provision._backend_python`), the GPU
    demand (:attr:`~chemrefine.engines._options.EngineOptions.gpu_demand`), schema
    introspection — resolves aliases and defaults through the same model the engine
    will, so two readers of one knob cannot disagree.

    A capability and a **claim**, not boilerplate: declaring a model asserts the engine
    reads its fields, and the cross-engine invariants hold every declaring engine's
    ``gpus()`` to its model's ``device``. That is why an engine configured entirely
    through its template declares nothing — its ``options:`` dict is read only by NMS, and
    a model here would advertise a ``device`` knob the engine ignores. A consumer meeting a
    non-declaring engine reports "no engine options" (introspection) or falls back to
    the base :class:`~chemrefine.engines._options.EngineOptions` for the shared knobs
    (provisioning), rather than inventing a schema the engine does not honour.
    """

    options_cls: ClassVar[type[EngineOptions]]
    """The model validating this engine's ``step.options`` — the engine's one reader."""


@dataclass(frozen=True)
class ComponentDescriptor:
    """One selectable component, described without importing its compute provider."""

    options_schema: dict[str, Any]
    capabilities: tuple[str, ...] = ()
    requires: tuple[str, ...] = ()
    backend_extra: str | None = None
    execution: str | None = None
    status: str = "standard"
    supported_domains: tuple[str, ...] = ()


@dataclass(frozen=True)
class ComponentCategory:
    """Choices for one engine option accepting ``{name, options}`` or a name string."""

    default: str
    components: dict[str, ComponentDescriptor]


@runtime_checkable
class ComponentCatalogDeclaring(Protocol):
    """An engine publishing its registered nested component options for consumers.

    Keys name fields in the engine's options model. Each field accepts a component name
    or a mapping with ``name`` and ``options``. The catalog is derived from the same
    registries runtime validation uses; producing it must not load compute providers.
    """

    def component_catalog(self) -> dict[str, ComponentCategory]:
        """Return current categories, defaults, schemas and component requirements."""
        ...


@runtime_checkable
class OperationsDeclaring(Protocol):
    """An engine that declares which ``operation:`` values it interprets.

    Declarations only, like :class:`TemplateDriven`. The config schema keeps
    ``operation`` a free string because engines interpret it themselves; this ClassVar
    is how an engine *publishes* its vocabulary, and the declaration is the whole rule:
    introspection (and the GUI's dropdown) offers exactly these values, and
    :func:`check_operation` refuses any other explicit one before the run starts, with no
    hook of the engine's own. A parser family declares its dispatch's own set, a script
    engine that treats the field as a label declares nothing, and a future engine with
    operations of its own declares them here without touching any consumer.
    """

    operations: ClassVar[tuple[str, ...]]
    """The ``operation:`` names this engine interprets, lower case with ``_``: the spelling
    the config folds every value to (:meth:`~chemrefine.config.StepConfig._fold_operation`)."""


@runtime_checkable
class ExecutablesDeclaring(Protocol):
    """An engine that reads the paths of programs from the config's ``executables:`` map.

    Declarations only, like :class:`OperationsDeclaring`. The map stays a free
    ``dict[str, str]`` in the config, because it holds facts about the machine that every
    step shares; this ClassVar is how an engine *publishes* the keys it reads, so the schema
    document carries them to the GUI's executables row and the engine table lists them, with
    no list of program names kept in core. A test holds every literal key an engine package
    reads through ``executables.get`` to the keys its engines declare.
    """

    executable_keys: ClassVar[tuple[str, ...]]
    """The ``executables:`` keys this engine reads: its program first, then any keys of
    its own (an install root, say)."""


@runtime_checkable
class OperationInferring(TemplateDriven, Protocol):
    """An engine whose template names the operation it reads a step's outputs as.

    The declared ``operation:`` wins; omitted, the engine's own template decides.
    :func:`resolve_operation` applies that rule once per step, over the template as read,
    and :func:`chemrefine.step.build_context` puts the answer on the context
    (:attr:`~chemrefine.state.StepContext.operation`), where the cache key and every parse
    of the step read it: spelling out what the template implies moves no key, a change in
    what it infers does, and each output is read by the reader its row is keyed by. A
    declared operation that reads the outputs unlike what the template runs is said once,
    when the run starts (:func:`operation_notice`) — a warning, since the value declared is
    the user's to give. An engine that treats ``operation:`` as a label does not implement
    this, and the field is keyed and read as written.
    """

    def infer_operation(self, template: StepTemplate) -> str:
        """The operation ``template`` implies for this engine's outputs."""
        ...

    def reads_alike(self, first: str, second: str) -> bool:
        """Whether an output is read the same way as operation ``first`` and as ``second``:
        by the same reader, into the same structures.

        True to the engine's own parser dispatch, where an operation with no reader of its
        own yet is read as the output's final structure.
        """
        ...


@dataclass(frozen=True)
class NmsInputInfo:
    """What an engine's configured input does, for the generic NMS coordinator.

    ``is_transition_state`` drives the default NMS target (``ts`` vs ``minimum``);
    ``computes_frequencies`` gates NMS (a step that won't produce frequencies cannot be
    resolved). Both are read from the engine's own input (its template, for a
    template-driven engine).
    """

    is_transition_state: bool
    computes_frequencies: bool


@dataclass(frozen=True)
class ParsedResult:
    """One structure extracted from an engine's output, before lineage is assigned.

    The DTO a :class:`JobEngine`'s ``parse_one`` returns; the assembler
    (:func:`chemrefine.engines._job.build_structures`) turns a step's
    ``ParsedResult``s into :class:`~chemrefine.state.Structure` objects with IDs +
    parents. ``terminated_normally`` / ``converged`` are run-status flags (``None`` when the
    engine doesn't report them, e.g. sidecar ensemble frames); a structure is a
    *failure* only when one is explicitly ``False``. The thermochemistry + frequency
    fields are populated only by a frequency run: ``imaginary_freqs`` maps a mode index to
    its frequency (cm⁻¹) — ``None`` = no frequency table at all (distinct from ``{}`` = a
    table with zero imaginary modes) — and ``normal_modes`` is the displacement tensor NMS
    displaces along.

    ``frequencies`` is the whole mode table in the same index space, of which
    ``imaginary_freqs`` is a subset: NMS needs the imaginary ones, and anything naming a
    mode afterwards (a viewer's mode list, :func:`chemrefine.agent_tools.analyze_mode`)
    needs a cm⁻¹ beside every index.
    """

    symbols: tuple[str, ...]
    positions: NDArray[np.float64]
    energy_hartree: float
    forces_ev_per_a: NDArray[np.float64] | None
    converged: bool | None = None
    terminated_normally: bool | None = None
    gibbs_hartree: float | None = None
    enthalpy_hartree: float | None = None
    energy_zpe_hartree: float | None = None
    imaginary_freqs: dict[int, float] | None = None
    frequencies: dict[int, float] | None = None
    normal_modes: NDArray[np.float64] | None = None


@runtime_checkable
class JobExecutable(Protocol):
    """The primitives :func:`chemrefine.engines._execution.run_batch` needs from an engine.

    The narrow provision surface a :class:`~chemrefine.engines._job.JobEngine` exposes so
    the flat scheduler can run one job per structure without knowing the engine's type —
    Interface Segregation: ``run_batch`` depends on the members below and not the whole
    engine. ``JobEngine`` satisfies it structurally. The members are listed rather than
    counted, so a new one does not date the sentence above it.
    """

    @property
    def output_globs(self) -> tuple[str, ...]:
        """Loose files to copy back out of the job's scratch directory.

        A read-only property declaration rather than a ``ClassVar``, so an engine may
        *compute* the answer at read time — an engine may derive it from a registry
        populated only after its class body has run. A plain
        class attribute satisfies it just the same, and that is what every other engine
        declares. Read on instances only, without a :class:`~chemrefine.state.
        StepContext` — which is why it cannot be exact per step the way
        :meth:`output_dirs` can.
        """
        ...

    def run_block(self, ctx: StepContext, inp_path: Path, out_path: Path) -> RunBlock:
        """The bash that runs one job inside ``$WORK_DIR``, plus any teardown it needs."""
        ...

    def pal(self, ctx: StepContext) -> int:
        """Per-job core count (PAL) before the scheduler clamps it to ``max_cores``."""
        ...

    def slurm_layout(self, ctx: StepContext) -> tuple[int, int]:
        """How this job's cores are spelled to SLURM: ``(ntasks, cpus_per_task)``.

        The same core count means different directives to different programs: MPI ranks
        are ``(pal, 1)``, one threaded process is ``(1, pal)``, and a hybrid MPI+OpenMP job
        is ``(ranks, threads)``. The scheduler charges the
        product against ``max_cores`` and writes both directives, so the allocation and
        the program's own idea of its parallelism cannot disagree.
        """
        ...

    def single_node(self, ctx: StepContext) -> bool:
        """Whether this job's processes must share one node, whatever its task count.

        ``False`` for almost everything: a threaded program is one task with N CPUs,
        which cannot be split, and an MPI program's ranks may land anywhere. ``True`` for
        a job that is both at once — an MPI program driven by a gradient server in the same
        job runs its ranks *and* a server threading the same count in one process, so the
        ranks need the tasks and the server needs them on one machine. The script
        then carries ``#SBATCH --nodes=1`` itself, so no header has to remember it.
        """
        ...

    def gpus(self, ctx: StepContext) -> int:
        """GPUs one job needs (``0`` = CPU)."""
        ...

    def memory_mb(self, ctx: StepContext) -> int | None:
        """Total MB one job requires, or ``None`` when the engine declares nothing.

        Read from the step's own input where the program reads it — a per-core or whole-job
        memory setting in its template — and already carrying the engine's headroom rule, so
        the script builder can compare it against the header's allocation whole. ``None``
        leaves the header's memory policy untouched.
        """
        ...

    def output_dirs(self, ctx: StepContext) -> tuple[str, ...]:
        """Scratch sub-directories to copy back wholesale."""
        ...

    def extra_header_fields(self, ctx: StepContext) -> tuple[tuple[str, object], ...]:
        """Engine-specific ``(key, value)`` rows for the runlog header."""
        ...


@runtime_checkable
class StructureArtifacts(Protocol):
    """An engine whose per-structure input and output live at paths the caller can compute.

    Separate from :class:`CalculationEngine` because it is a different claim: an engine can
    produce structures without every one of them having a file of its own — a training step
    prepares no per-structure inputs at all. And separate from :class:`JobExecutable`, whose
    members are about *how* a job runs (cores, GPUs, the bash it executes) rather than where
    its files land.

    :class:`NmsCapableEngine` requires it because the two-round algorithm has to find a
    round-2 child's output without being told the engine's file extensions.
    """

    def artifact_paths(self, ctx: StepContext, structure_id: str) -> tuple[Path, Path]:
        """This structure's ``(input, output)`` paths under ``ctx.step_dir``."""
        ...


@runtime_checkable
class OutputValidating(Protocol):
    """An engine whose native outputs reference required external payloads.

    This read-only hook validates complete native products, including descriptor/payload
    pairing, on completion, cache consumption and rebuild. It must not fetch provider
    results, submit work, rewrite files, or inspect ChemRefine's cache. Raise
    :class:`~chemrefine.errors.OutputParseError` for missing, corrupt or inconsistent
    products. ``inputs`` can contain one job or the whole completed step.
    """

    def validate_outputs(self, inputs: StepInputs, ctx: StepContext) -> None:
        """Validate the native products for these jobs, or raise ``OutputParseError``."""
        ...


@runtime_checkable
class NmsCapableEngine(CalculationEngine, StructureArtifacts, Protocol):
    """An engine that supports normal-mode sampling, via one input-introspection hook.

    The two-round NMS algorithm — displacement, round-2 submission, resolution, retry — is
    engine-independent and lives in :mod:`chemrefine.nms`, which drives any engine through this
    hook plus the standard lifecycle. The *output* half is no hook at all: the engine's
    :meth:`parse` already carries ``imaginary_freqs``, ``frequencies`` and ``normal_modes`` on
    each :class:`~chemrefine.state.Structure` (parsed in the same single pass as
    energy/geometry), so NMS reads them off the structures it already holds. A new NMS-capable
    engine implements ``nms_input_info`` and :meth:`~StructureArtifacts.artifact_paths` —
    which :class:`~chemrefine.engines._job.JobEngine` already provides — and populates those
    three structure fields; capability is detected with ``isinstance``.

    ``normal_modes`` is indexed by the same mode indices as ``frequencies``, the table of
    vibrations (and imaginary modes) the parse names: ``random`` sampling draws from that
    table's keys, so the engine, not the coordinator, decides which modes are translations
    and rotations.
    """

    frequency_request: ClassVar[str]
    """How this engine's input asks for the frequencies sampling resolves from, as a user
    writes it. :func:`chemrefine.nms.require_frequencies` quotes it when a step's input asks
    for none, so it names only spellings :meth:`nms_input_info` counts."""

    def nms_input_info(self, ctx: StepContext) -> NmsInputInfo:
        """Introspect this step's configured input (TS search? computes frequencies?)."""
        ...


@runtime_checkable
class FrequencyOutputParsing(Protocol):
    """An engine whose native output re-parses into frequency frames without a step context.

    The mode-viewer tools (``analyze_mode``, ``get_structure(mode_index=...)``) work on a
    *finished* step: the normal-mode tensor is deliberately not cached (see
    :mod:`chemrefine.cache`), so they re-read the output file on demand. ``parse_one``
    cannot serve them — it needs the live run's :class:`~chemrefine.state.StepContext` —
    so this hook is the ctx-free entry: one output path in, the parsed frames out.

    Every :class:`NmsCapableEngine` must also declare this capability — its ``parse_one``
    already populates ``imaginary_freqs``/``normal_modes``, so an output it produced is
    viewable by definition; the invariant suite holds the two together. An engine whose
    outputs carry no frequency section simply declares nothing, and mode analysis
    refuses it by name.
    """

    def parse_frequency_output(self, output_path: Path) -> list[ParsedResult]:
        """Re-parse one finished output file into its frames, no step context needed."""
        ...


@runtime_checkable
class ArtifactEngine(CalculationEngine, Protocol):
    """An engine whose product is one **artifact**, and whose structures pass straight through.

    Training is the shape this exists for: a step that submits a single job over the whole
    prior ensemble, writes a model, and hands the *same* structures to the next step. Nothing
    about that fits the per-structure lifecycle — there is no input per structure to prepare,
    no output per structure to parse, and no lineage to assign — so an artifact step runs
    through :func:`chemrefine.step._run_artifact_step` instead of
    :func:`~chemrefine.step._run_full_step`.

    A capability detected via ``isinstance``, like every other one here, and one hook for the
    same reason :class:`NmsCapableEngine` has one: ``prepare`` / ``submit`` / ``parse`` are
    already :class:`CalculationEngine`'s, and the only thing the orchestrator cannot work out
    for itself is *where the product is*.

    That hook is what makes the step's outcome decidable. A job that leaves the queue having
    written nothing is indistinguishable, to the scheduler, from one that succeeded — so the
    success test is the product at :meth:`artifact` *and* the job's own word that it finished
    and brought its results home, the footer of the runlog its script writes
    (:func:`chemrefine.step._unfinished`). A run that fails it raises
    :class:`~chemrefine.errors.JobFailureError` **before** any cache is written. No cache is
    the whole point: ``resume`` then runs the job again rather than serving a model that was
    never produced, or never finished — unless what is on disk has by then been proven a
    finished job's, which it adopts (:func:`chemrefine.step._adopt_product`).

    The job therefore runs through the ordinary scheduler
    (:func:`chemrefine.engines._execution.run_batch`), whose script writes that footer: an
    engine that ran its job some other way would leave a product nothing vouches for, and
    the step would refuse it.
    """

    def run_dir(self, ctx: StepContext) -> Path:
        """The directory this step's single job runs in, under ``ctx.step_dir``.

        Declared rather than assumed, because the orchestrator needs it and cannot derive it.
        :func:`chemrefine.step._run_artifact_step` moves the previous run aside before
        re-executing, and that archive is what makes the success test usable: a product and
        a runlog at the canonical path cannot say which submission left them, so a re-run
        whose job dies having written nothing would otherwise find the *previous* model,
        digest it into the sidecar, and cache it under the **new** fingerprint — a run that is
        internally consistent and describes a training that never happened. The job's
        runlog lives in this directory for the same reason: archived with the product, the
        footer at the canonical path is the verdict on the product beside it.

        A constant named in ``step.py`` would answer for whichever engine happens to use that
        directory and be silently wrong for any other: its run directory would go unarchived,
        and the guard would pass while protecting nothing. A capability the orchestrator acts
        on belongs in the contract, like every other one here.
        """
        ...

    def artifact(self, ctx: StepContext) -> Path:
        """Where this step's product lives once its job has run.

        Called both to decide success and — by ``resume`` and ``rebuild-cache`` — to adopt a
        product whose job finished with no driver left to cache it, so it must be derivable
        from ``ctx`` alone rather than from anything the submission returned.

        May sit *inside* :meth:`run_dir` rather than directly in it — a library that names
        its own checkpoint directory puts it there — which is why the two are separate
        questions.
        """
        ...


@dataclass(frozen=True)
class BackendRequirement:
    """The environment a step's compute backend needs, for the provisioner.

    ``extra`` is the pip extra that provides the backend — ``chemrefine[<extra>]`` installs
    it; ``import_name`` is the backend's top-level module, probed to decide whether the
    backend is usable at all. Which *directory* the extra installs into is
    :func:`chemrefine.engines._provision.backend_env_path`'s to decide, not a field here:
    the CLI provisions from a bare extra name and has no requirement object to read.
    """

    extra: str
    import_name: str


@runtime_checkable
class ProvisionableEngine(CalculationEngine, Protocol):
    """An engine whose compute backend can live in its own managed environment.

    Python backends' dependency trees can conflict (torch and e3nn pins), so one process
    hosts one backend family; a *provisionable* engine names the environment it needs
    (:class:`BackendRequirement`) and the generic provisioner
    (:mod:`chemrefine.engines._provision`) checks it before any job submits and launches the
    step's Python from the matching managed env. Like NMS, this is a capability detected via
    ``isinstance`` — an engine that runs a binary rather than a Python backend simply
    doesn't implement it.
    Both methods are required for the capability to be detected.
    """

    def backend_requirement(self, options: Mapping[str, Any] | None) -> BackendRequirement:
        """The backend env this step needs, derived from its ``step.options``."""
        ...

    def backend_extras(self) -> frozenset[str]:
        """Every extra this engine can require (drives ``chemrefine backends`` listing)."""
        ...


@runtime_checkable
class PreflightChecking(Protocol):
    """An engine that can vet a step's configuration before the run starts.

    The refusals an engine would otherwise make in ``prepare`` — a required knob left
    unset, an option combination its backend cannot serve — fire there only when the
    step's own turn comes, which for a late step is after every earlier one has been
    computed and paid for. This hook is the sanctioned earlier moment:
    :func:`preflight_steps` calls it for every submittable step before anything runs
    (the walk that already checks backend envs), and ``chemrefine validate`` reports
    the same refusals without running anything. Every action that may submit runs that
    walk before any step (:func:`chemrefine.pipeline.run`), so the hook is asked once,
    there, and ``prepare`` does not ask it again.

    A capability detected via ``isinstance`` like every other one here, and an opt-in
    deliberately, never a generic strict pass over every options model: the direct
    script engines read their options leniently by documented design (a ``step{N}.py``
    template may carry knobs no model declares), so only an engine that *owns* a
    fail-fast refusal declares the hook.
    """

    preflight_refuses: ClassVar[str]
    """One sentence naming what the engine refuses before the run starts.

    What ``check_step`` refuses and, for an engine that is also
    :class:`TemplateChecking`, what ``check_template`` refuses: one sentence per engine,
    whichever hook makes the refusal. The claim that a hook is a *targeted* refusal and not
    boilerplate, carried by the engine itself — in the declarations-only style of
    :class:`WhitespacePathIntolerant` — rather than by a list of engine names pinned in a
    test. :func:`register` refuses a member declared without the rest of its capability,
    because a Protocol member left unset would not fail loudly: ``isinstance`` would answer
    no and the engine would silently leave the preflight walk. The invariants hold it
    non-empty and unrepeated across engines, and
    :func:`chemrefine.introspect.describe_engines` exposes it."""

    def check_step(self, step_cfg: StepConfig, *, charge: int, multiplicity: int) -> None:
        """Raise :class:`~chemrefine.errors.ConfigError` if this step cannot run as configured.

        ``charge`` and ``multiplicity`` are the step's **effective** values — the
        config defaults with any per-step override applied — because a refusal may
        hinge on them: an open-shell step asking for a closed-shell-only extraction is
        decidable from the config alone, but only from the resolved species.
        """
        ...


@runtime_checkable
class TemplateChecking(Protocol):
    """An engine that can vet a step's template, as read, before the run starts.

    A rule about what a template must say — a placeholder its backend must be handed —
    applied only in ``prepare`` fires at the step's own turn, after every earlier step has
    been computed and paid for. The run's t=0 walk (:func:`chemrefine.step.preflight_batches`)
    reads each step's template once (:func:`chemrefine.ids.require_template`) and hands it
    here, and ``chemrefine validate`` reports the same refusal on the template's row.
    ``prepare`` reads the template again at the step's turn and asks ``check_template`` on
    that read, so an edit made after the run started meets the same rule.

    Shares :attr:`PreflightChecking.preflight_refuses` with that capability, so an engine
    names what it refuses before the run in one sentence, whichever hook refuses it.
    """

    preflight_refuses: ClassVar[str]

    def check_template(self, ctx: StepContext, template: StepTemplate) -> None:
        """Raise :class:`~chemrefine.errors.ConfigError` if ``template`` cannot serve this step.

        ``ctx`` is the context the step will run with, less the structures no template rule
        reads; ``template`` is its template as :func:`~chemrefine.ids.require_template` read it.
        """
        ...


ENGINES: dict[str, type[CalculationEngine]] = {}
"""Registry mapping the YAML ``engine:`` string to a concrete engine class.

Only **canonical** names live here, each the spelling ``engine:`` is folded to
(:func:`~chemrefine.config.fold_engine_name`; :func:`register` refuses any other).
v1.3.1's spellings are rewritten to canonical names by the config normalizer
(:func:`chemrefine.config_legacy.normalize`) — the single place that knows the legacy
vocabulary — before any lookup, so the registry stays alias-free.
"""


def contract_members(protocol: type) -> frozenset[str]:
    """Every member a Protocol declares — its methods plus its annotated attributes, its
    own and those of every Protocol it extends.

    Derived rather than restated, so the gate below cannot come to disagree with the contract
    it enforces. Written out by hand instead of read from ``__protocol_attrs__`` because that
    is a 3.12 addition and ``requires-python`` is ``>=3.11``; the two are asserted equal, for
    every Protocol here, by ``test_engines_base.py`` wherever the interpreter offers both.
    ``dir`` finds the inherited methods; a class's ``__annotations__`` holds only its own,
    so the annotated attributes are gathered along the MRO.
    """
    return frozenset(n for n in dir(protocol) if not n.startswith("_")) | frozenset(
        name for base in protocol.__mro__ for name in getattr(base, "__annotations__", {})
    )


_CONTRACT_MEMBERS = contract_members(CalculationEngine)


def _own_members(capability: type) -> frozenset[str]:
    """The members ``capability`` adds to the Protocols it extends — the ones that take it."""
    extended = (base for base in capability.__mro__[1:] if getattr(base, "_is_protocol", False))
    return contract_members(capability) - frozenset[str]().union(
        *(contract_members(base) for base in extended)
    )


_CAPABILITIES: tuple[tuple[type, frozenset[str]], ...] = tuple(
    (capability, _own_members(capability))
    for capability in (
        TemplateDriven,
        OperationInferring,
        PreflightChecking,
        TemplateChecking,
        NmsCapableEngine,
    )
)
"""The capabilities an engine takes by declaring members, each with its own members — those
it adds to the Protocols it extends, which are what take it; :func:`register` holds a
capability taken to the members it extends too.

Derived from the Protocols, like :data:`_CONTRACT_MEMBERS`, so the gate cannot come to
disagree with the contracts it enforces."""


def register(name: str) -> Callable[[type[CalculationEngine]], type[CalculationEngine]]:
    """Decorator: register ``cls`` under ``name`` in :data:`ENGINES`, if it qualifies.

    **The decorator is the gate**: a class that cannot serve as an engine is refused
    *here*, at its own decorator line during discovery, naming what is missing — rather than
    at the first step that submits, by which time ``run_step`` has built a context, derived
    a cache key and created a directory.
    Four ways a class can fail to qualify, each with its own reason:

    * **It does not satisfy the contract.** ``ENGINES`` is annotated
      ``dict[str, type[CalculationEngine]]`` and :func:`get_engine` hands what it holds to the
      pipeline as one. The signature above is what makes that claim checkable statically —
      typed over ``type``, the decorator would accept anything, since ``type`` is ``type[Any]``
      and mypy has nothing to compare a decorated class against. The runtime check below is the
      other half, for a plugin whose author does not run the type checker.
    * **It inherits the Protocol.** :class:`CalculationEngine` is ``runtime_checkable``, and a
      subclass of it inherits every method as an ellipsis body returning ``None`` — so
      ``isinstance`` says yes, ``prepare`` returns ``None``, and every structural check in the
      codebase passes. A structural contract used as a base defeats the checks that stand in
      for this gate, which is why it is refused rather than merely discouraged.
    * **It leaves a declaration the machinery reads unset.** The engine bases declare ClassVars
      with no default, and no ``ABCMeta`` machinery watches those: ``abstractmethod`` covers the
      *methods* only. A base names its own in ``required_declarations``, which is the
      ``required = [...]`` list ``@trainer`` checks, one subsystem over. Unset, ``output_suffix``
      surfaces as a bare ``AttributeError`` inside ``prepare``, and ``template_suffix`` is
      worse: the engine simply stops satisfying :class:`TemplateDriven`, and the user is told
      their template does not exist while it sits on disk.
    * **It takes a capability in part.** :class:`TemplateDriven`,
      :class:`OperationInferring`, :class:`PreflightChecking`, :class:`TemplateChecking` and
      :class:`NmsCapableEngine` are taken by declaring their members, and ``isinstance``
      answers no to a class that declares only some — so a template engine without its
      starter would silently read no template, an ``infer_operation`` without
      ``reads_alike`` would silently key and read ``operation:`` as written, a ``check_step``
      or ``check_template`` without the sentence that says what it refuses would silently
      drop out of the walk it meant to join, and an NMS hook without the sentence its
      refusal quotes would silently run a plain step. Every member a class declares must
      belong to a capability it declares whole (:data:`_CAPABILITIES`); the sentence two
      capabilities share is held by either one declared whole. A capability declared whole
      must also have what it extends, which ``isinstance`` asks too: an NMS hook without the
      artifact paths sampling writes its children beside, or an inference hook without a
      template to infer from, would go undetected the same way.

    A name is held as well as the class: one registered to another class is refused, and so
    is one :func:`~chemrefine.config.fold_engine_name` would change — ``engine:`` is folded
    to that spelling as a step is read, so no config could look the engine up.

    The check runs on the class, never on an instance: constructing one to interrogate it would
    make an engine's ``__init__`` run at import of the package that defines it.
    """

    def decorator(cls: type[CalculationEngine]) -> type[CalculationEngine]:
        if (folded := fold_engine_name(name)) != name:
            raise ValueError(
                f"engine {name!r}: `engine:` is read in any case and looked up as {folded!r}, "
                f"so no config could reach {name!r}; register it as {folded!r}"
            )
        if name in ENGINES and ENGINES[name] is not cls:
            raise ValueError(f"engine {name!r} is already registered to {ENGINES[name]!r}")
        if CalculationEngine in getattr(cls, "__mro__", ()):
            raise TypeError(
                f"engine {name!r}: {cls.__name__} inherits CalculationEngine, which is a "
                f"structural contract — inheriting it supplies every method as a no-op "
                f"returning None, so isinstance would pass a class that does nothing. "
                f"Satisfy it structurally, or subclass a base such as JobEngine."
            )
        missing = sorted(m for m in _CONTRACT_MEMBERS if not hasattr(cls, m))
        if missing:
            raise TypeError(
                f"engine {name!r}: {cls.__name__} does not satisfy CalculationEngine — "
                f"missing {missing}. Members are looked for on the class, so declare them "
                f"there: an attribute bound in __init__ is not visible to this check, which "
                f"runs without constructing anything. See chemrefine.engines.api."
            )
        undeclared = sorted(
            d for d in getattr(cls, "required_declarations", ()) if not hasattr(cls, d)
        )
        if undeclared:
            raise TypeError(
                f"engine {name!r}: {cls.__name__} is missing declaration(s) {undeclared} — "
                f"the machinery reads them; see the base it inherits from."
            )
        declared = {m for _, members in _CAPABILITIES for m in members if hasattr(cls, m)}
        held = frozenset[str]().union(*(m for _, m in _CAPABILITIES if m <= declared))
        for capability, members in _CAPABILITIES:
            if (members & declared) - held:
                raise TypeError(
                    f"engine {name!r}: {cls.__name__} declares {sorted(members & declared)} "
                    f"of {capability.__name__} but not {sorted(members - declared)}: a "
                    f"capability declared in part is not detected, so the engine would "
                    f"silently go without it. See {capability.__name__}."
                )
            extended = contract_members(capability) - _CONTRACT_MEMBERS - members
            if members <= declared and (
                lacking := sorted(m for m in extended if not hasattr(cls, m))
            ):
                raise TypeError(
                    f"engine {name!r}: {cls.__name__} declares {capability.__name__} "
                    f"({sorted(members)}) but not {lacking}, which it extends: a capability "
                    f"without what it extends is not detected, so the engine would silently "
                    f"go without it. See {capability.__name__}."
                )
        ENGINES[name] = cls
        return cls

    return decorator


def get_engine(name: str) -> CalculationEngine:
    """Look up an engine by its canonical name and return a fresh instance.

    Raises :class:`~chemrefine.errors.EngineNotFoundError` if ``name`` isn't
    registered. A name read from a config arrives canonical — the v1 layer rewrites a
    legacy spelling and :class:`~chemrefine.config.StepConfig` folds the case — so
    nothing here folds again.
    """
    engine_cls = ENGINES.get(name)
    if engine_cls is None:
        raise EngineNotFoundError(f"unknown engine {name!r}; registered: {sorted(ENGINES)}")
    return engine_cls()


@dataclass(frozen=True)
class OperationProfile:
    """One operation's input form and execution capabilities for schema clients."""

    template_driven: bool
    options_schema: dict[str, Any]
    capabilities: tuple[str, ...]
    methods: tuple[str, ...]
    linked_methods: tuple[str, ...] = ()
    default: bool = False


@runtime_checkable
class StepVariants(Protocol):
    """An engine with different workflows behind one registry name."""

    def for_step(self, step: StepConfig) -> CalculationEngine:
        """Select the capabilities used by this step before any template lookup."""
        ...

    def operation_profiles(self) -> dict[str, OperationProfile]:
        """Describe the forms offered alongside the default engine descriptor."""
        ...

    def describe_work(self, step: StepConfig) -> str:
        """Summarize selected providers, budgets and outputs without running a worker."""
        ...


@dataclass(frozen=True)
class InputLink:
    """A declared upstream source, its requested exports and a local reader."""

    producer: StepConfig
    description: str
    bind: Callable[[StepConfig, str, Path, str], RowInput]


@runtime_checkable
class LinkedInputs(Protocol):
    """An engine that can request a matching earlier product for each survivor."""

    def input_link(self, config: Config, step: StepConfig) -> InputLink | None:
        """Check the declaration without accessing worker files or providers."""
        ...


def get_step_engine(step: StepConfig) -> CalculationEngine:
    """Select the workflow once the operation and options are known."""
    engine = get_engine(step.engine)
    return engine.for_step(step) if isinstance(engine, StepVariants) else engine


def input_link(config: Config, step: StepConfig) -> InputLink | None:
    """Discover dependencies without constructing unrelated or unknown plugins."""
    cls = ENGINES.get(step.engine)
    if cls is None or not isinstance(cls, LinkedInputs):
        return None
    return cls().input_link(config, step)


def plan_inputs(config: Config) -> Config:
    """Propagate requested exports upstream without modifying authored options.

    Work backwards so multiple consumers share their producer's accumulated
    requirements. A link may request exports only from an earlier step.
    """
    steps = list(config.steps)
    planned = config
    for index in reversed(range(len(steps))):
        link = input_link(planned, steps[index])
        if link is not None:
            steps[link.producer.step - 1] = link.producer
            planned = config.model_copy(update={"steps": steps})
    return planned


@runtime_checkable
class HardwareTargeting(Protocol):
    """An engine able to identify external targets that may consume an allocation."""

    def hardware_targets(self, step: StepConfig) -> tuple[str, ...]:
        """List real submission targets without reading credentials or opening a service."""
        ...


def require_hardware_access(steps: Sequence[StepConfig]) -> None:
    """Gate only steps allowed to submit work, before provisioning or cache invalidation."""
    from chemrefine.hardware_access import require_hardware

    for step in steps:
        cls = ENGINES.get(step.engine)
        if cls is not None and isinstance(cls, HardwareTargeting):
            for target in cls().hardware_targets(step):
                require_hardware(target)


@runtime_checkable
class AgentGuide(Protocol):
    """An optional, packaged contribution to the shared agent and MCP instructions."""

    @staticmethod
    def agent_guide() -> str:
        """Return static engine guidance without reading a workflow or loading providers."""
        ...


def preview_work(config: Config) -> dict[int, str]:
    """Explain conditional job counts, dependencies and costs without provisioning."""
    from chemrefine import io
    from chemrefine.config import MaxSample, MinSample

    planned = plan_inputs(config)
    notes: dict[int, str] = {}
    limit: int | None = None
    for step in planned.steps:
        cls = ENGINES.get(step.engine)
        if cls is not None and isinstance(cls, StepVariants):
            preflight_steps([step], charge=planned.charge, multiplicity=planned.multiplicity)
            if (
                step.step == 1
                and config.input
                and config.input.suffix.lower() == ".xyz"
                and io.file_there(config.input)
            ):
                try:
                    limit = len(io.read_xyz_frames(config.input))
                except (ValueError, OSError, IndexError, KeyError) as exc:
                    raise ConfigError(f"cannot read input geometries: {exc}") from exc
            jobs = "one job per survivor" if limit is None else f"up to {limit} job(s)"
            if isinstance(get_step_engine(step), ArtifactEngine):
                jobs = "one standalone job"
            parts = [jobs, cls().describe_work(step)]
            link = input_link(planned, step)
            if link is not None:
                parts.append(link.description)
                if link.producer.options != config.steps[link.producer.step - 1].options:
                    parts.append("new exports may require recomputing the source")
            notes[step.step] = ", ".join(parts)
        else:
            limit = None
        sample = step.sample
        if isinstance(sample, (MinSample, MaxSample)) and sample.count and not sample.by_parent:
            limit = min(limit, sample.count) if limit is not None else sample.count
    return notes


def check_operation(engine: CalculationEngine, step_cfg: StepConfig) -> None:
    """Refuse an explicit ``operation:`` outside the vocabulary ``engine`` declares.

    ``operation`` picks the reader of a step's outputs and changes nothing a job runs, so a
    value no reader has fails only once the outputs are read: after every job of the step
    has run at full cost, each output ledgered ``UNPARSEABLE``, with the paid outputs
    unadoptable after the fix because the operation is part of every row key. The
    vocabulary is the engine's own declaration (:class:`OperationsDeclaring`), so the rule
    is this one check, made by the run's t=0 walk (:func:`preflight_steps`) and by
    ``chemrefine validate``. An engine that declares none reads the field as a label, and
    an omitted ``operation`` is the engine's to infer; neither is refused.
    """
    if step_cfg.operation is None or not isinstance(engine, OperationsDeclaring):
        return
    if step_cfg.operation not in engine.operations:
        raise ConfigError(
            f"step {step_cfg.step}: unknown operation {step_cfg.operation!r} for engine "
            f"{step_cfg.engine!r}, which reads {', '.join(sorted(engine.operations))}. "
            f"Correct it, or omit `operation:`."
        )


def resolve_operation(
    engine: CalculationEngine, step_cfg: StepConfig, template: Path | None
) -> str | None:
    """The operation a step's outputs are read as: the declared one, else its template's.

    The rule :class:`OperationInferring` names, applied once per step by
    :func:`chemrefine.step.build_context`. An engine that infers nothing reads
    ``operation:`` as a label, and the label is the answer. A template that cannot be read
    — not there, not UTF-8 text, another account's — infers nothing (``None``), so the
    context still builds and its key still derives, as they do for a missing template
    (:func:`chemrefine.cache.template_digest`); :func:`chemrefine.ids.require_template`
    refuses it by name wherever its text is needed — the run's t=0 walk, ``prepare``, a
    parse of the step's outputs.
    """
    if step_cfg.operation is not None or not isinstance(engine, OperationInferring):
        return step_cfg.operation
    try:
        read = require_template(template, label=engine.label)
    except ConfigError:
        return None
    return engine.infer_operation(read)


def operation_notice(
    engine: CalculationEngine, step_cfg: StepConfig, template: StepTemplate
) -> str | None:
    """What the run should say, once, about the operation a step's outputs are read as.

    Said when the run starts (:func:`chemrefine.step.preflight_batches`) and by
    ``chemrefine validate``, once per step rather than once per output, and never a
    refusal. A declared operation that reads the outputs unlike what the template runs
    (:meth:`OperationInferring.reads_alike`) — one structure read off a conformer search,
    whose product is the ensemble — is read as declared, and said. An operation the
    template infers that the engine has no reader of its own for — a reaction path, a band,
    a trajectory — runs, and each output is read as its final structure until a reader
    joins the engine's dispatch. ``None`` when there is nothing to say: the engine infers
    nothing, the declared operation reads like the template's, or a reader of the engine's
    own reads what the template infers.
    """
    if not isinstance(engine, OperationInferring):
        return None
    inferred = engine.infer_operation(template)
    if step_cfg.operation is not None:
        if engine.reads_alike(step_cfg.operation, inferred):
            return None
        return (
            f"step {step_cfg.step}: operation {step_cfg.operation!r} reads each output unlike "
            f"the {inferred!r} run its {engine.label} template names — omit `operation:` to "
            f"read what the template runs"
        )
    if not isinstance(engine, OperationsDeclaring) or inferred in engine.operations:
        return None
    return (
        f"step {step_cfg.step}: the {engine.label} template infers operation {inferred!r}, "
        f"which has no reader of its own yet — each output is read as its final structure"
    )


def preflight_steps(steps: Sequence[StepConfig], *, charge: int, multiplicity: int) -> None:
    """Ask every step's engine to vet its configuration before anything runs.

    Called from :func:`chemrefine.pipeline.run` beside ``preflight_backends``, over the
    same submittable steps and for the same reason: a refusal decidable from the config
    alone must not wait for the failing step's own turn — in a pipeline that spends
    days computing labels before a training step, that is the difference between a
    typo caught in seconds and one caught on Thursday. Each explicit ``operation`` is held
    to its engine's declared vocabulary first (:func:`check_operation`); then an engine
    with the :class:`PreflightChecking` hook is asked for its own refusals, and one without
    has nothing to check.

    ``charge`` / ``multiplicity`` are the config-wide defaults; each step's own
    override is applied here (:meth:`~chemrefine.config.StepConfig.effective_charge`),
    so a hook always sees the effective values its step would run with — the same
    resolution :func:`chemrefine.step.build_context` performs for the run itself.
    """
    from chemrefine.input_files import resolve_input_file_options

    for step_cfg in steps:
        engine = get_step_engine(step_cfg)
        step_cfg = resolve_input_file_options(step_cfg, engine)
        check_operation(engine, step_cfg)
        if isinstance(engine, PreflightChecking):
            engine.check_step(
                step_cfg,
                charge=step_cfg.effective_charge(charge),
                multiplicity=step_cfg.effective_multiplicity(multiplicity),
            )
