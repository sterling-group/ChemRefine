"""Config validation as a structured report — the non-raising twin of ``load_config``.

:func:`chemrefine.config.load_config` answers "give me a runnable config or raise"; a
GUI highlighting the offending field and an agent deciding what to fix next both need
the *other* shape: every finding at once, each anchored to the location that caused it.
:func:`validate_config_text` / :func:`validate_config_file` produce that shape without
ever raising — parse and model failures become :class:`ValidationIssue` rows (pydantic's
``loc`` tuples survive structurally), and the checks a run would only surface later
become issues or warnings up front:

* an ``engine:`` name not in this environment's registry (the run would exit with
  :class:`~chemrefine.errors.EngineNotFoundError`),
* an explicit ``operation:`` outside the vocabulary its engine declares, on its own
  field — the check the run's t=0 walk makes
  (:func:`~chemrefine.engines.api.check_operation`),
* a bad value for a knob the engine's declared options model reads — through
  ``from_raw_lenient``, the engine's own read, so validation and the run cannot
  disagree,
* a backend selection no registered backend answers to (a typo in the option that picks
  it) — the registry half of the run's ``preflight_backends``, and only that half: the lookup
  imports no backend, so a config authored on a laptop for a cluster still validates
  without the cluster's environments,
* invalid NMS knobs on an ``nms: true`` step — and ``nms: true`` on an engine that
  cannot NMS, which the run would silently skip (warning),
* option keys no reader of this step declares (warning — nothing reads them, so a typo
  of a real knob looks exactly the same; the run logs the same sentence at its start,
  through :func:`undeclared_options`),
* step templates and SLURM headers that do not exist yet (warnings —
  ``chemrefine scaffold`` creates starters; the header is resolved the way dispatch
  resolves it, per-step override first, cuda header when the step's validated options
  request a GPU),
* a template that is there but that its engine's own rules refuse — one the trainer
  could not hand what the step decided — on the template's row, the check the run's t=0
  walk makes (:class:`~chemrefine.engines.api.TemplateChecking`),
* a step whose jobs the scheduler would refuse against the budget the config states —
  more cores than ``max_cores``, more GPUs than an explicit ``max_gpus`` — through the
  run's own :func:`~chemrefine.engines.check_batch` (warnings, because ``--maxcores``
  and ``--maxgpus`` can raise that budget for the run).

Registry-aware checks live here rather than in :mod:`chemrefine.config` because config
must stay importable by the engine subsystem — importing the registry from there would
be a cycle.
"""

from __future__ import annotations

import contextlib
import dataclasses
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from chemrefine import config_legacy, io, slurm
from chemrefine.config import (
    STEP_OPTION_PATHS,
    Config,
    StepConfig,
    resolve_relative_paths,
)
from chemrefine.engines import check_batch
from chemrefine.engines.api import (
    ENGINES,
    CalculationEngine,
    JobExecutable,
    NmsCapableEngine,
    OptionsDeclaring,
    PreflightChecking,
    ProvisionableEngine,
    TemplateChecking,
    TemplateDriven,
    check_operation,
    get_step_engine,
    input_link,
    operation_notice,
)
from chemrefine.errors import ChemRefineError, ConfigError
from chemrefine.ids import StepTemplate, require_template, step_template_path
from chemrefine.input_files import resolve_input_file_options
from chemrefine.nms import NmsOptions, read_options, require_frequencies
from chemrefine.state import PipelineState, StepContext
from chemrefine.step import build_context, check_step_dir


@dataclasses.dataclass(frozen=True)
class ValidationIssue:
    """One finding, anchored to the config location that caused it.

    ``loc`` follows pydantic's convention — a path of keys/indices into the YAML
    (``("steps", 1, "options")``) — so a GUI walks it to the field to highlight and an
    agent quotes it verbatim. ``kind`` is a short machine-checkable class of finding
    (``yaml`` / ``io`` / ``legacy`` / a pydantic error type / ``deprecated`` /
    ``executable`` / ``input`` / ``engine`` / ``options`` /
    ``backend`` / ``preflight`` / ``operation`` / ``nms`` / ``template`` /
    ``whitespace-path`` / ``budget`` / ``slurm-header``); the message alone is for
    humans.
    """

    loc: tuple[str | int, ...]
    kind: str
    message: str


@dataclasses.dataclass(frozen=True)
class ValidationReport:
    """Everything one validation pass found, split by severity.

    ``issues`` mean the config cannot run (``ok`` is their absence); ``warnings`` mean
    it can, but something is worth a look before it does — a template that does not
    exist yet, an option key nothing declares. ``config`` is the validated model when
    the issues list is empty, so a caller that validated text does not parse it twice.
    """

    issues: tuple[ValidationIssue, ...]
    warnings: tuple[ValidationIssue, ...]
    config: Config | None

    @property
    def ok(self) -> bool:
        """Whether the config is runnable — no issues (warnings do not block)."""
        return not self.issues

    def to_json(self) -> dict[str, Any]:
        """The report as a JSON-serializable dict (the MCP/GUI wire shape)."""
        return {
            "ok": self.ok,
            "issues": [dataclasses.asdict(issue) for issue in self.issues],
            "warnings": [dataclasses.asdict(warning) for warning in self.warnings],
        }


def _failed(kind: str, message: str) -> ValidationReport:
    """A report that died before a model existed — one issue, no config."""
    issue = ValidationIssue(loc=(), kind=kind, message=message)
    return ValidationReport(issues=(issue,), warnings=(), config=None)


def validate_config_text(text: str, *, base_dir: Path | None = None) -> ValidationReport:
    """Validate YAML config text; never raises.

    The same pipeline as :func:`~chemrefine.config.load_config` — ``yaml.safe_load``,
    mapping check, ``Config.model_validate(raw)`` (legacy normalization included) and,
    when ``base_dir`` is given, the copy anchored to it, validated again by the model — but
    every failure becomes a report row. Model validation errors keep pydantic's per-error
    ``loc``; the step-level checks described in the module docstring run only once a model
    exists.
    """
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as e:
        return _failed("yaml", f"malformed YAML: {e}")
    if not isinstance(raw, dict):
        return _failed("yaml", "config is not a YAML mapping")
    deprecations: list[ValidationIssue] = []
    try:
        # A reporting-only pass over the legacy vocabulary, before the model runs. The
        # rewrites happen anyway inside `Config.model_validate` below; this pass puts them
        # in the report, which is the whole contract for the agent, the GUI's Validate
        # button and every MCP client — heard only by a logger, a config using a spelling
        # slated for removal in 3.0 would come back `ok` with no warnings. `normalize`
        # is idempotent and pure, so running it twice costs a dict copy and nothing else;
        # `report=` suppresses its logging so the pass below still speaks exactly once.
        # The suppress is for a refusal (`options: 3`), not a deprecation — and *here*
        # only: `model_validate` below re-runs the same normalizer under pydantic, which
        # wraps the identical ValueError into a proper ValidationError row, while from
        # this bare call it would escape a function documented never to raise.
        with contextlib.suppress(ValueError):
            config_legacy.normalize(
                raw,
                report=lambda loc, message: deprecations.append(
                    ValidationIssue(loc=loc, kind="deprecated", message=message)
                ),
            )
        # `model_validate`, not `Config(**raw)`: splatting imposes a str-keys rule pydantic
        # never sees, so a non-string key — YAML 1.1 reads an unquoted `on:` as a boolean —
        # would raise a bare TypeError past both handlers below. pydantic's own answer is a
        # ValidationError row ("Keys should be strings") like any other finding.
        config = Config.model_validate(raw)
        if base_dir is not None:
            # Validated again once anchored, so a rule the paths as read could not break — a
            # parent directory name carrying what the shell rule refuses — is a row like any.
            config = resolve_relative_paths(config, base=base_dir.resolve())
    except ValidationError as e:
        issues = tuple(
            ValidationIssue(loc=tuple(err["loc"]), kind=str(err["type"]), message=str(err["msg"]))
            for err in e.errors()
        )
        return ValidationReport(issues=issues, warnings=tuple(deprecations), config=None)
    except ConfigError as e:
        # The legacy normalizer refuses some v1 spellings before pydantic runs.
        return _failed("legacy", str(e))
    issues_list, warnings_list = _inspect_steps(config)
    # A report row, not only the load-time log line: `chemrefine validate`, the GUI and
    # every MCP client read this report and nothing else, and a log-only warning would
    # tell them all `ok` — the class the deprecation sink closes for legacy spellings.
    warnings_list += [
        ValidationIssue(loc=("executables", tool), kind="executable", message=warning)
        for tool, warning in config.missing_executables()
    ]
    # The seed is the first file every run reads and the one file the per-step checks never
    # look at: without this row, a seed that is not there would be `ok` here and a refusal
    # at the run — under either of its names, `input:` or the default a config that
    # declares none falls back to. A warning like the template's, not an issue — the file
    # may be written later (`build_structures`) or exist only on the cluster the config is
    # for, and `save_config` must still be able to write the config. A seed the filesystem
    # will not answer for is the same row with the system's reason, as the run refuses it.
    if config.input is None:
        # The default is a file's name; a declared seed may be a directory of them.
        seed, named = config.default_input(), "no 'input' declared and default"
        found = io.file_there(seed)
    else:
        seed, named = config.input, "input"
        found = io.file_there(seed) or io.dir_there(seed)
    seed_problem: str | None = None
    if (why := io.unreachable(seed)) is not None:
        seed_problem = f"cannot be reached from here ({why})"
    elif not found:
        seed_problem = "does not exist yet"
    if seed_problem is not None:
        warnings_list.append(
            ValidationIssue(
                loc=("input",),
                kind="input",
                message=f"{named} {seed} {seed_problem}; a run refuses to start without it",
            )
        )
    # First in the list: a deprecation is about the vocabulary the file is written in, which
    # is the thing to fix before anything the filesystem checks below have to say.
    warnings_list = deprecations + warnings_list
    report_config = config if not issues_list else None
    return ValidationReport(
        issues=tuple(issues_list), warnings=tuple(warnings_list), config=report_config
    )


def validate_config_file(path: Path) -> ValidationReport:
    """Validate a config file on disk — :func:`validate_config_text` plus the read.

    Relative paths resolve against the file's own directory, exactly as
    :func:`~chemrefine.config.load_config` resolves them.
    """
    try:
        text = io.read_utf8(path, what="config")
    except ConfigError as e:
        # Missing, unreadable or not UTF-8 text: the reader's own refusal, as a row.
        return _failed("io", str(e))
    return validate_config_text(text, base_dir=path.parent)


def undeclared_options(step: StepConfig) -> str | None:
    """The warning for keys in ``step.options`` that no reader declares; ``None`` if all are read.

    Every reader of a step's options is a declared model — the engine's, when it is
    :class:`~chemrefine.engines.api.OptionsDeclaring`, and :class:`~chemrefine.nms.NmsOptions`
    when ``nms: true`` — and each reads only its own fields: a strict model refuses a stranger, a
    lenient one ignores it, and a template placeholder is only ever filled from a field the
    engine's model declares. So a key outside every declared set changes nothing, and a typo of
    a real knob looks exactly like one. The sentence is shared by :func:`validate_config_text`'s
    report and the run's own preflight walk (:func:`chemrefine.pipeline.run`), so the two cannot
    describe the same mistake differently — or one of them fail to mention it.

    The engine is resolved here rather than passed in because both callers have already
    established it resolves: the report skips an unregistered engine before this point and the
    run's ``preflight_backends`` has refused it.
    """
    engine = get_step_engine(step)
    declared: set[str] = set()
    readers: list[str] = []
    if isinstance(engine, OptionsDeclaring):
        declared |= engine.options_cls.accepted_names()
        readers.append(f"engine {step.engine!r}")
    if step.nms:
        declared |= set(NmsOptions.model_fields)
        readers.append("NMS")
    undeclared = sorted(set(step.options or {}) - declared)
    if not undeclared:
        return None
    read_by = (
        f"read by {' and '.join(readers)}"
        if readers
        else f"engine {step.engine!r} declares no options and nothing else reads them"
    )
    return (
        f"keys {undeclared} are not declared by any reader of this step's options ({read_by}), "
        "so they change nothing — and a typo of a real knob looks exactly the same"
    )


def shared_template_clash(config: Config) -> str | None:
    """Why two steps of different engines naming one template file cannot both be served.

    ``None`` when no template is shared across an engine boundary. Steps may share a
    ``template:`` name — reusing one input across steps is ordinary — but engines read
    different formats, so one file cannot be the starter for both: the scaffold snapshots
    ``exists`` before writing, and the second starter would silently replace the first.
    The planner (:func:`chemrefine.scaffold.plan_templates`) refuses on this answer and
    every template tool plans through it; the validator reports the same answer as a
    warning. One function, so a config ``validate`` calls OK cannot be one ``scaffold``
    and the template editor turn away. A step whose engine is not registered is skipped
    — that is the validator's own issue row, and the planner's own error.
    """
    claimed: dict[Path, StepConfig] = {}
    for step in config.steps:
        if step.engine not in ENGINES:
            continue
        engine = get_step_engine(step)
        if not isinstance(engine, TemplateDriven):
            continue
        path = step_template_path(
            config.template_dir, step.step, template=step.template, suffix=engine.template_suffix
        )
        earlier = claimed.setdefault(path, step)
        if earlier.engine != step.engine:
            return (
                f"steps {earlier.step} ({earlier.engine}) and {step.step} "
                f"({step.engine}) both name {path.name} as their template, and the "
                f"two engines read different formats — one starter would silently "
                f"overwrite the other. Give each engine's steps a template of its own."
            )
    return None


def _inspect_steps(config: Config) -> tuple[list[ValidationIssue], list[ValidationIssue]]:
    """The registry-aware per-step checks; returns ``(issues, warnings)``."""
    issues: list[ValidationIssue] = []
    warnings: list[ValidationIssue] = []
    headers: dict[str, list[int]] = {}
    for index, step in enumerate(config.steps):
        engine_cls = ENGINES.get(step.engine)
        if engine_cls is None:
            issues.append(
                ValidationIssue(
                    loc=("steps", index, "engine"),
                    kind="engine",
                    message=(
                        f"unknown engine {step.engine!r}; registered in this environment: "
                        f"{sorted(ENGINES)}"
                    ),
                )
            )
            continue
        engine = get_step_engine(step)
        try:
            # The run's t=0 walk makes the same check (`preflight_steps`); it reads no
            # option, so it is asked whatever the options read below finds.
            check_operation(engine, step)
        except ConfigError as e:
            issues.append(
                ValidationIssue(loc=("steps", index, "operation"), kind="preflight", message=str(e))
            )
        try:
            step = resolve_input_file_options(step, engine)
        except ConfigError as e:
            issues.append(
                ValidationIssue(loc=("steps", index, "options"), kind="options", message=str(e))
            )
            continue
        try:
            input_link(config, step)
        except ConfigError as e:
            issues.append(
                ValidationIssue(
                    loc=("steps", index, "options", "source"), kind="preflight", message=str(e)
                )
            )
            continue
        options_ok = True
        declared = None  # the engine's own reading of the step's options, when it has one
        if isinstance(engine, OptionsDeclaring):
            try:
                declared = engine.options_cls.from_raw_lenient(step.options)
            except ConfigError as e:
                options_ok = False
                issues.append(
                    ValidationIssue(loc=("steps", index, "options"), kind="options", message=str(e))
                )
        # Whether the step's plan can be built from here: the template rules below read
        # it, and the plan reads the options and the backend selection, so a row on either
        # would come back a second time through the template's.
        plan_ok = options_ok
        if options_ok and isinstance(engine, PreflightChecking):
            # The engine's own preflight refusals — the same hook the run's t=0 walk
            # calls (`preflight_steps`), so `chemrefine validate` and the run cannot
            # disagree about whether a step is runnable. Skipped when the lenient read
            # already failed: the strict read inside the hook would repeat that issue.
            try:
                engine.check_step(
                    step,
                    charge=step.effective_charge(config.charge),
                    multiplicity=step.effective_multiplicity(config.multiplicity),
                )
            except ConfigError as e:
                plan_ok = False
                issues.append(
                    ValidationIssue(
                        loc=("steps", index, "options"), kind="preflight", message=str(e)
                    )
                )
        if options_ok and isinstance(engine, ProvisionableEngine):
            # The registry half of the run's `preflight_backends`, and only that half:
            # `backend_requirement` resolves the selection by name with no backend
            # import, so a `task_name` typo, or a `model_name` its library does not
            # release, becomes a row here instead of `ok: true` followed by the run
            # refusing one second in. The installed-env probes stay
            # out on purpose — a config authored on a laptop for a cluster must not fail
            # validation over an environment only the cluster has. Skipped when the
            # lenient read already failed: the lookup reads the same model, and would
            # repeat that issue.
            try:
                engine.backend_requirement(step.options)
            except ConfigError as e:
                plan_ok = False
                issues.append(
                    ValidationIssue(loc=("steps", index, "options"), kind="backend", message=str(e))
                )
        if step.nms and isinstance(engine, NmsCapableEngine):
            # The walk's own read of the knobs; an engine that cannot sample never reads them.
            try:
                read_options(step)
            except ConfigError as e:
                issues.append(
                    ValidationIssue(loc=("steps", index, "options"), kind="nms", message=str(e))
                )
        elif step.nms:
            # The run silently skips NMS for an incapable engine (step.py narrows and moves
            # on) — the one silent no-op a pre-run check can catch.
            warnings.append(
                ValidationIssue(
                    loc=("steps", index, "nms"),
                    kind="nms",
                    message=(
                        f"engine {step.engine!r} cannot normal-mode sample; "
                        "nms: true will be ignored"
                    ),
                )
            )
        if (silent := undeclared_options(step)) is not None:
            warnings.append(
                ValidationIssue(loc=("steps", index, "options"), kind="options", message=silent)
            )
        read: StepTemplate | None = None
        if isinstance(engine, TemplateDriven):
            template = step_template_path(
                config.template_dir,
                step.step,
                template=step.template,
                suffix=engine.template_suffix,
            )
            if io.unreachable(template) is None and not io.file_there(template):
                warnings.append(
                    ValidationIssue(
                        loc=("steps", index, "template"),
                        kind="template",
                        message=(
                            f"{engine.label} template {template} does not exist yet "
                            "(chemrefine scaffold creates starters)"
                        ),
                    )
                )
            else:
                # The run's own read of the file, as every consumer reads it — a template
                # that is there but is not UTF-8 text, or one the filesystem will not let
                # this account reach, is refused before the run starts, so it is an issue
                # here, not a row the run contradicts.
                try:
                    read = require_template(template, label=engine.label)
                except ConfigError as e:
                    issues.append(
                        ValidationIssue(
                            loc=("steps", index, "template"), kind="template", message=str(e)
                        )
                    )
        # The step's context as the run builds it, once, for every check below.
        ctx = build_context(config, step, PipelineState(), engine)
        if read is not None:
            if (notice := operation_notice(engine, step, read)) is not None:
                warnings.append(
                    ValidationIssue(
                        loc=("steps", index, "operation"), kind="operation", message=notice
                    )
                )
            if plan_ok and isinstance(engine, TemplateChecking):
                # The engine's own rules for what the template says, as the t=0 walk asks them.
                try:
                    engine.check_template(ctx, read)
                except ConfigError as e:
                    issues.append(
                        ValidationIssue(
                            loc=("steps", index, "template"), kind="template", message=str(e)
                        )
                    )
        if (
            step.nms
            and isinstance(engine, NmsCapableEngine)
            and (read is not None or not isinstance(engine, TemplateDriven))
        ):
            # The walk's own refusal of a sampling step whose input computes no frequencies —
            # asked of an input that can be read, whose absence is the template's row.
            try:
                require_frequencies(engine, ctx)
            except ConfigError as e:
                issues.append(
                    ValidationIssue(loc=("steps", index, "nms"), kind="nms", message=str(e))
                )
        # The same "does not exist yet" the input, the template and the header get, for the
        # option values the config declares to be paths — keyed to that declaration, so the
        # next path-valued knob is covered by being declared, and read off the engine's own
        # model rather than the raw dict, like every declared knob. A warning and never a
        # refusal: the shipped tutorials point `model_path` at a product an earlier step
        # trains, which does not exist until that step has run. A typo, by contrast, would
        # otherwise pass every pre-run check and fail inside the job's library loader —
        # after the labelling steps upstream of a training step have run for days.
        for key in STEP_OPTION_PATHS:
            value = getattr(declared, key, None)
            if not isinstance(value, str) or io.file_there(Path(value)):
                continue
            why = io.unreachable(Path(value))
            if why is not None:
                # Nothing here reads the file, so this row is the one place that can say so.
                missing = f"cannot be reached from here ({why}); the job has to be able to read it"
            else:
                missing = (
                    "does not exist yet (fine if an earlier step produces it; a typo here "
                    "fails only inside the job)"
                )
            warnings.append(
                ValidationIssue(
                    loc=("steps", index, "options", key),
                    kind="options",
                    message=f"{key} {value} {missing}",
                )
            )
        try:
            check_step_dir(engine, ctx)
        except ConfigError as e:
            # The run's own refusal, before any step runs — reported as a warning, not an
            # issue: the config is well-formed and every other engine runs fine from here,
            # so validity must not depend on where a project sits on disk. This is the early
            # word, for the GUI and an agent deciding what to fix.
            warnings.append(
                ValidationIssue(
                    loc=("steps", index, "engine"), kind="whitespace-path", message=str(e)
                )
            )
        if isinstance(engine, JobExecutable):
            # Only scheduler-run engines resolve a header (locally too); an inline engine
            # like the test fake never reads one, and warning about it would be noise.
            headers.setdefault(effective_header(config, step, engine), []).append(step.step)
        # After the options read clean: the layout reads the same options, and would only
        # repeat that row in the scheduler's words.
        if options_ok and (over := _over_budget(config, engine, ctx)):
            warnings.append(
                ValidationIssue(loc=("steps", index, "options"), kind="budget", message=over)
            )
    for name, steps in sorted(headers.items()):
        path = config.template_dir / name
        if io.unreachable(path) is None and not io.file_there(path):
            warnings.append(
                ValidationIssue(
                    loc=("template_dir",),
                    kind="slurm-header",
                    message=(
                        f"SLURM header {path} (used by step(s) {steps}) does not exist yet "
                        "(chemrefine scaffold creates a starter)"
                    ),
                )
            )
            continue
        # Read as a batch reads it, which the run's t=0 walk does too.
        try:
            slurm.read_header(path)
        except ConfigError as e:
            issues.append(
                ValidationIssue(
                    loc=("template_dir",),
                    kind="slurm-header",
                    message=f"{e} (used by step(s) {steps})",
                )
            )
    if (clash := shared_template_clash(config)) is not None:
        # A run serves both steps the same file, so the config is runnable; the scaffold
        # and the template editor refuse it. A warning here, because the run is not
        # broken — and a row, because otherwise the very next command would be the first to
        # say.
        warnings.append(ValidationIssue(loc=("steps",), kind="template", message=clash))
    return issues, warnings


def _over_budget(config: Config, engine: CalculationEngine, ctx: StepContext) -> str | None:
    """Why the run would refuse this step's jobs against the budget the config states.

    :func:`~chemrefine.engines.check_batch` — the check the run applies at t=0 and again
    per batch — against the part of the budget no host decides: ``max_cores``, an explicit
    ``max_gpus``, an explicit ``dispatch: local``. ``dispatch: auto`` and an unset
    ``max_gpus`` are for the host to answer, so they bound nothing here; a config authored
    on a laptop for a cluster must not be judged by the laptop.

    A layout the engine cannot compute from here is another row's to report, so it gets no
    row of its own: one read off a template that does not exist yet or cannot be read (the
    template row), or off options the strict read refuses (the preflight row). Budgeted
    without this probe, either refusal would come back a second time as a "budget" warning.
    An engine the scheduler does not run (an inline one) has no jobs to budget.
    """
    if not isinstance(engine, JobExecutable):
        return None
    try:
        engine.slurm_layout(ctx)
    except ChemRefineError:
        return None
    try:
        check_batch(engine, ctx, local=config.dispatch == "local", gpu_budget=config.max_gpus)
    except ChemRefineError as e:
        return str(e)
    return None


def effective_header(config: Config, step: StepConfig, engine: CalculationEngine) -> str:
    """The header the run would pick, by the run's own rule, without a :class:`StepContext`.

    :func:`chemrefine.slurm.header_name_for_step` is the rule — the one the scheduler
    dispatches with — fed the GPU demand read through the engine's declared options model
    (:attr:`~chemrefine.engines._options.EngineOptions.gpu_demand`, the same read the
    scheduler performs). Options too broken to read count as no demand: the breakage is
    the validation report's own row, and a second exception here would bury it. Shared
    with :mod:`chemrefine.scaffold`, so the plan names the file the run will open.
    """
    gpus = 0
    if isinstance(engine, OptionsDeclaring):
        try:
            gpus = engine.options_cls.from_raw_lenient(step.options).gpu_demand
        except ConfigError:
            gpus = 0
    return slurm.header_name_for_step(step.slurm_template, gpus=gpus, default=config.slurm_template)
