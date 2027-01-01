"""The tool layer agents drive ChemRefine through — framework-neutral, JSON-shaped.

One module holds every operation an AI agent (or any remote caller) performs against a
ChemRefine tree, so the MCP server (:mod:`chemrefine.mcp_server`) and the embedded chat
agent register *the same functions* and cannot drift apart. Nothing here imports an
agent framework; every function takes JSON-compatible arguments, returns a
JSON-serializable dict, and raises :class:`~chemrefine.errors.ChemRefineError`
subclasses — whose documented ``exit_code`` taxonomy doubles as the structured failure
signal a caller branches on. How a harness hands such a refusal back to the model is one
rule too, :func:`answering`, so the two cannot disagree about that either.

Two design rules, both taken from what breaks agent/HPC integrations in practice:

* **Submitting never blocks.** :func:`start_run` launches a *detached* ``python -m
  chemrefine`` child that owns the run lock and outlives the caller, and returns
  immediately; progress is read back by :func:`run_status` / :func:`get_results` /
  :func:`get_failures`, which are pure filesystem reads of what the pipeline already
  persists (``steps.csv``, ``failed_jobs.json``, the run lock, the child's log).
* **Results are paginated.** A refinement tree can hold thousands of structures;
  :func:`get_results` returns a slice with a total, never the whole ensemble, so a tool
  result cannot flood a model's context window.

Everything else delegates to the library seams built for exactly this:
:mod:`chemrefine.introspect` (schema), :mod:`chemrefine.validate` (structured report),
:mod:`chemrefine.scaffold` (starter templates), :func:`chemrefine.pipeline.lock_status`.
"""

from __future__ import annotations

import contextlib
import csv
import dataclasses
import functools
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from chemrefine import cache, ids, introspect, io, pipeline, runtime, scaffold
from chemrefine.cache import load_failure_records
from chemrefine.config import Config, StepConfig, load_config
from chemrefine.engines.api import FrequencyOutputParsing, ParsedResult, get_engine
from chemrefine.errors import (
    ENDPOINT_UNREACHABLE,
    EXIT_CODES,
    ChemRefineError,
    ConfigError,
    JobSubmissionError,
    RunLockError,
    fetch,
    refusal_text,
)
from chemrefine.io import expand_user_path
from chemrefine.recovery import Action, resolve_target
from chemrefine.state import Structure
from chemrefine.validate import validate_config_file, validate_config_text

_ACTIONS = tuple(action.value for action in Action)
"""CLI actions :func:`start_run` may launch — :class:`~chemrefine.recovery.Action`'s
spellings, read off the enum so a new action needs no second roster here."""

_WHOLE_PIPELINE: frozenset[str] = frozenset(a.value for a in Action if not a.takes_target)
"""The actions that drive the whole pipeline — read off the enum, like ``_ACTIONS``."""

_MAX_ROWS = 200
"""Hard ceiling on :func:`get_results`' page size — the module's pagination rule, enforced.

The rule is stated at the top of this module ("a tool result cannot flood a model's
context window"), and this ceiling holds it: a ``limit`` handed to a bare slice would return
the whole ensemble for ``limit=10**9``. A refinement
tree holds thousands of structures, and the caller is usually a model that pays for every
row twice — once reading, once quoting.

Truncation is never silent: ``total`` is the unpaginated count and the answer echoes the
``limit`` actually applied, so a caller can always see there is more and page for it."""

_MAX_TAIL_LINES = 2000
"""Hard ceiling on the log tail :func:`run_status` returns — the same rule, for the log.

Held by :func:`_tail_budget`, which is the one place the bound is spelled: the primitive
that reads the tail applies it, and the answer echoes it, so no caller of either can reopen
it. Two thousand lines is more than a panel or a model will read and less than a driver log
grows in a day; the file's path is in the answer for anyone who needs the rest."""


def _tail_budget(wanted: int) -> int:
    """The lines a tail request is actually granted: ``0`` and below mean none, and there
    is a ceiling. Both ends of the rule in one function, so the reader and the echo agree."""
    return min(max(0, wanted), _MAX_TAIL_LINES)


# ---------------------------------------------------------------------------
# Introspection + validation (thin re-exposures of the library seams)
# ---------------------------------------------------------------------------


def get_schema() -> dict[str, Any]:
    """The machine-readable schema document — read this before writing a config."""
    return introspect.schema_document()


def list_engines() -> list[dict[str, Any]]:
    """One descriptor per registered engine (capabilities, declared options schema)."""
    return [dataclasses.asdict(d) for d in introspect.describe_engines()]


def validate_config(yaml_text: str, base_dir: str | None = None) -> dict[str, Any]:
    """Validate config YAML text; every finding at once, never raises.

    ``base_dir`` resolves relative paths (and locates templates) as if the text lived in
    that directory — pass the directory the config will be saved to. It is a user-typed
    path like every other one this module takes, and goes through :func:`expand_user_path`
    like them: handed to ``Path`` raw, a ``~/proj`` would be looked for under a literal
    ``~`` in the working directory and its templates reported missing, while
    ``save_config`` resolves the same string.
    """
    base = expand_user_path(base_dir) if base_dir is not None else None
    return validate_config_text(yaml_text, base_dir=base).to_json()


def validate_config_path(config_path: str) -> dict[str, Any]:
    """Validate a config file on disk — the report shape, not an exception."""
    return validate_config_file(_config_path(config_path)).to_json()


def summarize_config(config_path: str) -> dict[str, Any]:
    """A loaded config's execution summary: settings plus one row per step."""
    config = load_config(_config_path(config_path))
    return {
        "output_dir": str(config.output_dir),
        "template_dir": str(config.template_dir),
        "input": str(config.input) if config.input is not None else None,
        "charge": config.charge,
        "multiplicity": config.multiplicity,
        "max_cores": config.max_cores,
        "max_gpus": config.max_gpus,
        "dispatch": config.dispatch,
        "steps": [
            {
                "step": s.step,
                "name": s.name,
                "dir": s.dir_name(),
                "engine": s.engine,
                "operation": s.operation,
                "template": s.template,
                "options": s.options,
                "sample": s.sample.model_dump() if s.sample is not None else None,
                "nms": s.nms,
                "on_failure": s.on_failure,
            }
            for s in config.steps
        ],
    }


# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------


def _step_template_plan(config: Config, step: int | str) -> scaffold.TemplatePlan:
    """The template plan row for one step, or the :class:`ConfigError` saying why not."""
    step_cfg = resolve_target(config, step)
    for plan in scaffold.plan_templates(config):
        if plan.kind == "step" and plan.step == step_cfg.step:
            return plan
    raise ConfigError(f"step {step_cfg.step} (engine {step_cfg.engine!r}) does not read a template")


def read_template(config_path: str, step: int | str) -> dict[str, Any]:
    """One step's template text — the file the engine will actually render.

    A file this account cannot read is a :class:`~chemrefine.errors.ConfigError` naming
    the path (:func:`chemrefine.io.read_utf8`'s refusal) — the module's contract, held for
    the read as :func:`write_template` holds it for the write — rather than an
    :class:`OSError` the GUI would answer as a 500 and the MCP server as a generic tool
    failure.
    """
    plan = _step_template_plan(load_config(_config_path(config_path)), step)
    if not plan.exists:
        raise ConfigError(
            f"template {plan.path} does not exist yet (scaffold_templates writes a starter)"
        )
    return {"path": str(plan.path), "text": io.read_utf8(plan.path, what="template")}


def write_template(config_path: str, step: int | str, text: str) -> dict[str, Any]:
    """Replace one step's template with ``text`` (creating template_dir if needed).

    Replaced whole or not at all (:func:`chemrefine.io.write_user_file`): a kill or a
    full disk between truncating the file and writing it would leave an empty template
    where an edited one was, and :func:`~chemrefine.ids.require_template` would hand that
    stub to the engine on the next run — the rule :func:`save_config` holds for the config
    a run is pointed at, held here for the template it renders.

    A destination the filesystem refuses is :class:`~chemrefine.errors.WriteRefusedError`
    naming the file, and the template that was there is there still.
    """
    plan = _step_template_plan(load_config(_config_path(config_path)), step)
    io.write_user_file(plan.path, text)
    return {"path": str(plan.path), "bytes": len(text.encode("utf-8"))}


def scaffold_templates(config_path: str, overwrite: bool = False) -> dict[str, Any]:
    """Write starter templates into every gap the config expects; report both sides."""
    config = load_config(_config_path(config_path))
    written = set(scaffold.scaffold_templates(config, overwrite=overwrite))
    plans = scaffold.plan_templates(config)
    return {
        "written": sorted(str(p) for p in written),
        "kept": sorted(str(p.path) for p in plans if p.path not in written),
    }


# ---------------------------------------------------------------------------
# Runs — detached submit, filesystem-read status
# ---------------------------------------------------------------------------


def start_run(
    config_path: str,
    action: str = "run",
    target: int | str | None = None,
    max_cores: int | None = None,
    max_gpus: int | None = None,
    *,
    compute_profile: str | None = None,
) -> dict[str, Any]:
    """Launch a detached ``python -m chemrefine <action>`` and return immediately.

    The child owns the run lock, logs to ``output_dir/agent_runs/``, and survives this
    process exiting — an agent session ending must not kill a three-day refinement.
    Refuses while a live driver holds the lock (:func:`~chemrefine.pipeline.lock_status`),
    and validates ``action`` / ``target`` and the two budgets before anything launches, so
    the likeliest mistakes fail here with a message rather than in a log nobody is
    watching yet.
    A log the run's output tree will not take — a full disk, a read-only mount — is
    :class:`~chemrefine.errors.OutputTreeError`, raised before anything launches; a child
    the OS will not start is :class:`~chemrefine.errors.JobSubmissionError`.
    ``target`` is a step number or name — the two spellings every step selector takes,
    and the tool schema says so, so an agent need not spell a number as text.
    ``compute_profile`` selects a saved local or Slurm target for the whole run.
    Its CPU and GPU limits cap the workflow budgets after any overrides.
    Rebuilds only read prior outputs and ignore this selection.
    """
    runtime.require_execution()
    if action not in _ACTIONS:
        raise ConfigError(f"unknown action {action!r}; one of {list(_ACTIONS)}")
    if target is not None and action in _WHOLE_PIPELINE:
        # The CLI's `run`/`resume` take no positional target, so the child would exit 2 on
        # "unexpected extra argument" — *after* this returned a pid and a log path, leaving
        # an agent polling a run that never started. The schema shows `action` and `target`
        # side by side; this is the validation the docstring promises for that pairing.
        targeted = [name for name in _ACTIONS if name not in _WHOLE_PIPELINE]
        raise ConfigError(
            f"action {action!r} drives the whole pipeline and takes no target; "
            f"aim at a step with one of {targeted}"
        )
    path = _config_path(config_path)
    config = load_config(path)
    # The budgets are validated the way the child will apply them — by the config
    # model's own floors, through `with_budgets` — so a refusal lands here, before a
    # pid is returned, rather than as exit 2 in a log nobody is watching yet.
    config = config.with_budgets(max_cores=max_cores, max_gpus=max_gpus)
    if action in (Action.REBUILD_CACHE, Action.REBUILD_NMS):
        compute_profile = None
    if compute_profile is not None:
        from chemrefine.compute_run import bind_compute

        config = bind_compute(config, compute_profile)
    from chemrefine.engines.api import plan_inputs, require_hardware_access
    from chemrefine.hardware_access import allow_hardware

    selected = resolve_target(config, target) if target is not None else config.steps[-1]
    if action not in (Action.REBUILD_CACHE, Action.REBUILD_NMS):
        # A rerun may also resume earlier steps. Only rerun-errors makes the
        # prefix cache-only. Match recovery before promising a pid to a caller.
        steps = plan_inputs(config).steps
        if action == Action.RERUN_ERRORS:
            steps = [step for step in steps if step.step >= selected.step]
        with allow_hardware(None):
            require_hardware_access(steps)
    argv = [runtime.python(), "-m", "chemrefine", action]
    if max_cores is not None:
        argv += ["--maxcores", str(max_cores)]
    if max_gpus is not None:
        argv += ["--maxgpus", str(max_gpus)]
    if compute_profile is not None:
        argv += ["--compute", compute_profile]
    # `--` ends option parsing, so the positionals after it can never be read as flags —
    # belt and braces under the config model's own leading-hyphen refusal, for the argv
    # a *child* process parses after this call has already returned a pid.
    argv.append("--")
    argv.append(str(path))
    if target is not None:
        # A step number arrives as an `int`. Rendered here, so it reaches the child the
        # way a shell would spell it — appended raw, an `int` would make `Popen` raise
        # `TypeError` *after* the log file below exists: a 500, and an empty log that
        # `run_status` would serve as the newest.
        argv.append(str(target))
    return launch_driver(config, action, argv)


def launch_driver(
    config: Config,
    action: str,
    argv: list[str],
    *,
    on_start: Callable[[subprocess.Popen[bytes], Path], None] | None = None,
) -> dict[str, Any]:
    """Start a validated driver with the standard lock check and per-run log.

    Internal callers build argv and validate the action. A local observer can retain
    the process handle before the child takes the lock. This is never an agent tool.
    """
    status = pipeline.lock_status(config.output_dir)
    if status.held:
        # A held lock with no holder fields is the unreadable-file case — refused with
        # its remedy, exactly as `run_lock` would refuse it in the child; read as "not
        # held", it would return a pid and a log path for a detached child that exits 10
        # into an unwatched log.
        holder = (
            f"pid {status.pid} on {status.host}, started {status.started}"
            if status.host is not None
            else "an unreadable lock file — delete it if that run is known dead"
        )
        if status.host is not None and status.alive is None:
            holder += (
                "; it cannot be probed from here — delete the lock file if that run is known dead"
            )
        raise RunLockError(f"a driver already holds {config.output_dir} ({holder})")
    log_dir = ids.agent_runs_dir(config.output_dir)
    # Microseconds, not seconds: the lock check above is check-then-act — the *child*
    # claims the lock, so two calls close together can both pass it — and at one-second
    # resolution they could resolve to one filename, where `open("wb")` would truncate the
    # first child's log out from under it while it is still writing.
    log_path = log_dir / f"{datetime.now(UTC):%Y%m%dT%H%M%S.%fZ}-{action}.log"
    with contextlib.ExitStack() as stack:
        with io.tree_write(log_path):
            log_dir.mkdir(parents=True, exist_ok=True)
            log = stack.enter_context(log_path.open("wb"))
        try:
            # The caller builds the command from validated arguments. Never use a shell.
            proc = subprocess.Popen(  # noqa: S603
                argv, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
        except OSError as e:
            # The log exists for the child alone. With no child it is an empty file that
            # `run_status` would serve as the newest run, so it goes with the failure — as
            # cleanup: a removal the tree refuses is logged, and the spawn's refusal stands.
            with io.cleanup():
                io.remove_tree_file(log_path)
            raise JobSubmissionError(f"could not start `chemrefine {action}`: {e}") from e
    if on_start is not None:
        on_start(proc, log_path)
    return {"pid": proc.pid, "log": str(log_path), "output_dir": str(config.output_dir)}


def _steps_csv_rows(output_dir: Path) -> list[dict[str, str]]:
    """Every row of the cumulative ``steps.csv`` (``[]`` before the first step reports)."""
    path = ids.steps_report_path(output_dir)
    if not path.is_file():
        return []
    try:
        with path.open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    except OSError as e:
        raise ConfigError(f"cannot read {path}: {e}") from e


def _latest_log(output_dir: Path) -> Path | None:
    """The newest ``agent_runs`` log, or ``None`` when no agent ever started a run."""
    log_dir = ids.agent_runs_dir(output_dir)
    logs = sorted(log_dir.glob("*.log")) if log_dir.is_dir() else []
    return logs[-1] if logs else None


_TAIL_CHUNK = 64 * 1024
"""How much of a log to pull back per step when tailing it — comfortably over
:func:`run_status`'s default tail."""


def _tail_lines(path: Path, wanted: int) -> list[str]:
    """The last ``wanted`` lines of ``path``, read from the end rather than whole.

    Read from the end because a slice of ``read_text()`` would materialise the whole log,
    and then a list of every line in it, to keep a few. That is a driver log for a run that
    can span days, and the GUI re-asks for the tail every five seconds for the whole of
    that run — so the cost would be the file's size, paid again on every poll.

    Decoding happens once, after the blocks are joined, never per block: a multi-byte
    character straddling a chunk boundary would otherwise be split into replacement
    characters by the very ``errors="replace"`` that is meant to make partial output safe.

    ``wanted`` is clamped by :func:`_tail_budget` here, in the primitive, rather than by
    whoever calls it: bounded only by a caller, the backwards read would run to the start
    of the file for a request of a billion lines and hand back the whole driver log — the
    one payload the module's pagination rule exists to forbid.
    """
    wanted = _tail_budget(wanted)
    if wanted <= 0:
        return []
    try:
        end = path.stat().st_size
        block = b""
        with path.open("rb") as handle:
            # One newline more than asked for: the first line in the block is usually a
            # fragment, and stopping at exactly `wanted` could hand back a truncated line.
            while end > 0 and block.count(b"\n") <= wanted:
                step = min(_TAIL_CHUNK, end)
                end -= step
                handle.seek(end)
                block = handle.read(step) + block
    except OSError as e:
        raise ConfigError(f"cannot read {path}: {e}") from e
    return block.decode("utf-8", errors="replace").splitlines()[-wanted:]


def run_status(config_path: str, log_tail_lines: int = 40) -> dict[str, Any]:
    """Where the tree stands: lock holder, per-step progress, the latest log's tail.

    Everything is read from what the pipeline persists — nothing here talks to the
    driver, so the answer is the same whether the run is live, finished, or died.

    ``log_tail_lines`` of ``0`` (or below) means *no tail*: an empty list, with the log's
    path still reported. It cannot mean anything larger — Python's ``-0 == 0``, so a
    bare slice would read ``[-0:]`` as "the whole file", inverting a zero into the one value
    the module's pagination rule exists to forbid (a multi-MB driver log in a tool result).
    Nor can a large number: the request is granted up to :data:`_MAX_TAIL_LINES`, and the
    answer echoes the budget actually applied as ``log_tail_lines``, the way
    :func:`get_results` echoes its ``limit``. The tail itself is read backwards from the
    end (:func:`_tail_lines`) rather than by reading the log and slicing it, because the
    GUI re-asks for this every five seconds for the length of the run.
    """
    config = load_config(_config_path(config_path))
    status = pipeline.lock_status(config.output_dir)
    reported: dict[int, int] = {}
    for row in _steps_csv_rows(config.output_dir):
        step = int(row["Step"])
        reported[step] = reported.get(step, 0) + 1
    steps = []
    for s in config.steps:
        step_dir = config.step_dir(s)
        steps.append(
            {
                "step": s.step,
                "dir": s.dir_name(),
                "engine": s.engine,
                "reported_survivors": reported.get(s.step, 0),
                "failures": len(load_failure_records(step_dir)),
                "cached": cache.has_results(step_dir),
            }
        )
    log_path = _latest_log(config.output_dir)
    tail: list[str] | None = None
    if log_path is not None:
        tail = _tail_lines(log_path, log_tail_lines)
    return {
        "running": status.held,
        "holder": (
            # `alive` is the three-valued liveness a caller cannot re-derive: True/False
            # for a same-host holder, null for one no status read can probe — a foreign
            # host's, a record naming a number no process can have — which is what tells
            # an agent "held by a live run" from "held, unverifiable".
            {
                "host": status.host,
                "pid": status.pid,
                "started": status.started,
                "alive": status.alive,
            }
            if status.host is not None
            else None
        ),
        "steps": steps,
        "log": str(log_path) if log_path is not None else None,
        "log_tail": tail,
        "log_tail_lines": _tail_budget(log_tail_lines),
    }


def _steps_for(config: Config, step: int | str | None) -> tuple[StepConfig, ...]:
    """The step(s) a query names — all of them, or exactly the one that matches."""
    if step is None:
        return tuple(config.steps)
    return (resolve_target(config, step),)


def get_results(
    config_path: str,
    step: int | str | None = None,
    limit: int = 20,
    offset: int = 0,
) -> dict[str, Any]:
    """A paginated slice of ``steps.csv`` — survivors with energies and weights.

    Rows are exactly what the pipeline reported (already sorted by energy within each
    step, with the ``Energy type`` column naming which energy that step filtered on).
    ``total`` counts the filtered rows so a caller pages without fetching everything.

    ``limit`` and ``offset`` are clamped into range, for the reason ``run_status`` clamps
    ``log_tail_lines``: handed to a bare slice, a negative counts from the *end* instead
    of failing. ``limit=-1`` — an ordinary spelling of "no limit" — would return every row
    but the last while ``total`` reports them all, so the payload would disagree with itself
    and the caller would be one row short; a negative ``offset`` would re-serve the tail
    under an offset a pager cannot page from. Above, ``limit`` is capped at
    :data:`_MAX_ROWS`. Both the clamped ``offset`` and the applied ``limit`` come back, so
    the answer always describes the slice actually returned and never implies it is
    everything.
    """
    config = load_config(_config_path(config_path))
    rows = _steps_csv_rows(config.output_dir)
    if step is not None:
        wanted = {s.step for s in _steps_for(config, step)}
        rows = [row for row in rows if int(row["Step"]) in wanted]
    start = max(0, offset)
    applied = min(max(0, limit), _MAX_ROWS)
    return {
        "total": len(rows),
        "offset": start,
        "limit": applied,
        "rows": rows[start : start + applied],
    }


# ---------------------------------------------------------------------------
# Chemistry grounding — structures in, spectroscopic judgment calls out
# ---------------------------------------------------------------------------

_PUBCHEM_URL = (
    "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{}/property/CanonicalSMILES/TXT"
)
_NO_SMILES: tuple[type[BaseException], ...] = (*ENDPOINT_UNREACHABLE, ValueError, IndexError)
"""What makes a PubChem lookup answer nothing: the endpoint, or the body it did send.

The endpoint half is :data:`chemrefine.errors.ENDPOINT_UNREACHABLE`, shared with every
other fetch. The body half is this lookup's own: not UTF-8 (``UnicodeDecodeError`` — a
proxy's interception page in a legacy encoding) or empty (``IndexError`` on its first
line). Named rather than spelled in the ``except``, because a starred tuple there is
one mypy cannot type.
"""


def lookup_smiles(name: str) -> dict[str, Any]:
    """A compound name → its canonical SMILES, via PubChem's PUG REST service.

    The one tool here that needs the network, kept separate so everything else works on
    an offline compute node; a failed lookup says so and names the offline alternative
    (pass a SMILES to :func:`build_structures` directly).
    """
    from urllib.parse import quote
    from urllib.request import Request

    from chemrefine import USER_AGENT

    # `safe=""`: the name is one path segment, and `quote`'s default keeps `/` unescaped
    # for whole URLs — a name carrying one would go as two segments, and PubChem's 404 for
    # a name it knows would read as "offline or unknown".
    url = _PUBCHEM_URL.format(quote(name, safe=""))
    # A `Request` rather than a bare URL for one reason: the header. urllib's default
    # announces `Python-urllib/3.x`, and NCBI's E-utilities usage policy asks callers to
    # identify themselves — an unnamed client is the one they throttle first, and other
    # edges (Groq's, for instance) reject that token outright.
    request = Request(url, headers={"User-Agent": USER_AGENT})  # noqa: S310 — scheme is fixed https
    try:
        smiles = fetch(request, timeout=15).decode("utf-8").strip().splitlines()[0]
    except _NO_SMILES as e:
        raise ConfigError(
            f"PubChem lookup for {name!r} failed ({e}); offline or unknown name — "
            "pass a SMILES to build_structures instead"
        ) from e
    return {"name": name, "smiles": smiles}


def _parity_warning(symbols: tuple[str, ...], charge: int, multiplicity: int) -> str | None:
    """The impossibility message when electron count and multiplicity disagree, else None.

    ``multiplicity - 1`` unpaired electrons must share parity with the electron count —
    a neutral even-electron molecule cannot be a doublet. This is the classic silent
    setup error: every engine will happily run it and produce garbage.
    """
    from ase.data import atomic_numbers

    electrons = sum(atomic_numbers[s] for s in symbols) - charge
    if electrons % 2 != (multiplicity - 1) % 2:
        return (
            f"{electrons} electrons (charge {charge}) cannot have multiplicity "
            f"{multiplicity}: unpaired-electron parity does not match"
        )
    return None


def build_structures(
    out_dir: str,
    smiles: list[str] | None = None,
    xyz_text: str | None = None,
    charge: int = 0,
    multiplicity: int = 1,
) -> dict[str, Any]:
    """Build seed ``.xyz`` structures from SMILES or raw XYZ text, sanity-checked.

    Writes ``structure_{i}.xyz`` files into ``out_dir`` — point the config's ``input:``
    at that directory. SMILES go through ChemRefine's own embedding path
    (:func:`chemrefine.io.embed_smiles`: RDKit, deterministic seed, UFF clean-up), and a
    bad SMILES raises rather than skips — the caller named this exact molecule. Raw XYZ
    text is written then re-read through the pipeline's reader, so a malformed block
    fails here instead of at step 1. Both paths check the charge/multiplicity electron
    parity per structure (:func:`_parity_warning`) and, for SMILES, that RDKit's formal
    charge agrees with ``charge`` — warnings, not errors, because open-shell intent is
    the caller's call.

    **A call owns the whole seed set.** ``input:`` directory-seeding reads every ``.xyz``
    in ``out_dir``, so a ``structure_*.xyz`` an earlier call left behind — a longer list, a
    failed attempt — would seed the run with a molecule this call never reported. The
    stale set is cleared before writing, and a call that stops partway — a bad molecule, a
    file the filesystem refuses (:class:`~chemrefine.errors.WriteRefusedError`) — takes
    back what it wrote: no part of its set stays behind to be read as the ensemble.

    Which is why an empty ``smiles`` list is refused before anything is deleted. Owning the
    seed set means an empty call would empty the directory and report ``written: []`` as a
    success — the caller's seeds gone, and the payload saying the tool did its job. The XYZ
    branch refuses its own spelling of this, an ``xyz_text`` that parses to zero frames,
    where the reader says so: after the clear, as a molecule that will not embed is, and
    with its file taken back.
    """
    if (smiles is None) == (xyz_text is None):
        raise ConfigError("provide exactly one of smiles or xyz_text")
    if smiles is not None and not smiles:
        # Before `out.mkdir` and the clear below, which is the whole point: a refusal that
        # ran after them would already have destroyed what it refused to replace.
        raise ConfigError(
            "smiles is empty — name at least one molecule to build "
            "(this call would otherwise clear the seed set in out_dir and write nothing)"
        )
    # `expand_user_path`, like every path argument here: handed to `Path` raw, a `~/seeds`
    # would make a directory literally named `~` under the cwd and report paths beginning
    # with it, which the readers next door expand to somewhere else.
    out = expand_user_path(out_dir)
    with io.user_write(out):
        out.mkdir(parents=True, exist_ok=True)
    for stale in out.glob("structure_*.xyz"):
        io.remove_user_file(stale)
    written: list[Path] = []
    build_warnings: list[str] = []
    try:
        if smiles is not None:
            from rdkit import Chem

            for i, one in enumerate(smiles):
                try:
                    rows = io.embed_smiles(one)
                except ValueError as e:
                    raise ConfigError(str(e)) from e
                path = out / f"structure_{i}.xyz"
                # On the list before it is on disk, so a call stopped between the two takes
                # it back with the rest.
                written.append(path)
                io.write_user_file(path, io.plain_xyz_text(rows, comment=f"SMILES: {one}"))
                mol = Chem.MolFromSmiles(one)
                formal = Chem.GetFormalCharge(mol)
                if formal != charge:
                    build_warnings.append(
                        f"structure_{i}: SMILES formal charge {formal} != requested {charge}"
                    )
                parity = _parity_warning(tuple(row[0] for row in rows), charge, multiplicity)
                if parity is not None:
                    build_warnings.append(f"structure_{i}: {parity}")
        else:
            path = out / "structure_0.xyz"
            written.append(path)
            io.write_user_file(path, xyz_text or "")
            try:
                frames = io.read_xyz_frames(path)
            except (ValueError, IndexError, KeyError, OSError) as e:
                raise ConfigError(f"xyz_text is not valid XYZ: {e}") from e
            if not frames:
                # An empty string parses to zero frames without error, and a zero-byte
                # "seed set" reported as written is a success this tool's contract says
                # must fail here — not later, at a step that finds nothing to compute.
                raise ConfigError("xyz_text contains no structures")
            for i, atoms in enumerate(frames):
                parity = _parity_warning(tuple(atoms.get_chemical_symbols()), charge, multiplicity)
                if parity is not None:
                    build_warnings.append(f"frame {i}: {parity}")
    except BaseException:
        # Whatever stopped the call, the seed set is whole or absent: a part of it left
        # behind is read by directory-seeding as the ensemble. Each removal is cleanup — one
        # the filesystem refuses is logged, and what stopped the call is what leaves.
        for done in written:
            with io.cleanup():
                io.remove_user_file(done)
        raise
    return {
        "written": [str(path) for path in written],
        "warnings": build_warnings,
        "charge": charge,
        "multiplicity": multiplicity,
    }


def _mode_payload(table: dict[int, float] | None) -> dict[str, float] | None:
    """A mode table as JSON, sorted by index — ``None`` stays ``None``, never ``{}``.

    Sorted because these are read by people and by models, in the order they are printed;
    ``None`` preserved because "no frequency table" and "a table with nothing in it" are
    different answers about whether a structure is a verified minimum.
    """
    return None if table is None else {str(mode): cm1 for mode, cm1 in sorted(table.items())}


def get_frequencies(
    config_path: str, step: int | str, structure_id: str | None = None
) -> dict[str, Any]:
    """Cached frequency and thermochemistry facts for a step's structures.

    Read from the step cache — the mode tables and the thermochemistry fields are persisted
    with every parsed structure, so this answers "is it a minimum (0 imaginary) or a TS
    (exactly 1)?" without touching output files. ``imaginary_count: null`` means the
    calculation produced no frequency table at all — distinct from a table with zero
    imaginary modes, and not evidence of a minimum.

    ``frequencies`` is every mode, of which ``imaginary_freqs`` is the subset worth
    alarming about; it is what lets a caller name a mode by its frequency rather than by an
    index alone. Like ``imaginary_count``, it is ``null`` when there is no table at all.
    """
    config = load_config(_config_path(config_path))
    step_cfg = resolve_target(config, step)
    cached = cache.load(config.step_dir(step_cfg))
    if cached is None:
        raise ConfigError(
            f"step {step_cfg.step} has no cached results yet — run it (or rebuild-cache) first"
        )
    structures = cached.results.structures
    if structure_id is not None:
        structures = tuple(s for s in structures if s.id == structure_id)
        if not structures:
            raise ConfigError(f"no structure {structure_id!r} in step {step_cfg.step}'s cache")
    return {
        "step": step_cfg.step,
        "operation": cached.operation,
        "structures": [
            {
                "id": s.id,
                "imaginary_count": None if s.imaginary_freqs is None else len(s.imaginary_freqs),
                "imaginary_freqs": _mode_payload(s.imaginary_freqs),
                "frequencies": _mode_payload(s.frequencies),
                "energy_hartree": s.energy_hartree,
                "gibbs_hartree": s.gibbs_hartree,
                "enthalpy_hartree": s.enthalpy_hartree,
                "energy_zpe_hartree": s.energy_zpe_hartree,
                "converged": s.converged,
                "terminated_normally": s.terminated_normally,
            }
            for s in structures
        ],
    }


def get_structure(
    config_path: str,
    step: int | str | None = None,
    structure_id: str | None = None,
    mode_index: int | None = None,
) -> dict[str, Any]:
    """One structure as extended-XYZ text — geometry, and optionally a mode.

    The geometry half of :func:`get_frequencies`, reading the same step cache: symbols and
    positions are persisted with every parsed structure, so this needs no output file.
    Extended XYZ because it carries three displacement columns for a mode alongside the
    geometry, in one text format a viewer can read directly — see
    :func:`chemrefine.io.extended_xyz_text`.

    That writer also emits the cell as ``Lattice="…"``, but nothing reaching here has one:
    no engine parser captures a cell (:class:`~chemrefine.engines.api.ParsedResult` has no
    such field) and :func:`chemrefine.cache.structure_record` persists only symbols and
    positions, so it is dropped on the way in and again through the cache. The capability
    is groundwork for periodic support, not something this function returns today.

    ``step`` of ``None`` means the **input seeds** — what step 1 will be given, before
    anything has run. That is the one view available on a tree that has never been
    computed, and the question it answers ("did I point this at the molecule I meant?") is
    the cheapest one to get wrong. The seeds come from
    :func:`chemrefine.pipeline.bootstrap`, so the ids here are the ids the run will use.

    ``mode_index`` animates rather than describes: it re-parses the structure's output for
    the normal-mode tensor, exactly as :func:`analyze_mode` does and for the same reason —
    the tensor is a transient the pipeline displaces along and is deliberately not cached
    (see :mod:`chemrefine.cache`). Without it, only the cache is touched.
    """
    config = load_config(_config_path(config_path))
    if step is None:
        return _seed_structure(config, structure_id, mode_index)
    step_cfg = resolve_target(config, step)
    if mode_index is not None:
        # Geometry AND displacement from the same parsed frame, never one of each: the
        # cache is a separate source with its own ordering, and a mode drawn onto
        # positions it was not computed for is a picture of the wrong molecule moving.
        # It is also what lets this work on a tree whose cache was rebuilt away.
        if structure_id is None:
            raise ConfigError("mode_index needs a structure_id — a mode belongs to one structure")
        from ase import Atoms  # deferred like every other ase import in this module

        frame = _mode_frame(config, step_cfg, structure_id)
        displacements = _mode_displacements(frame, mode_index)
        atoms = Atoms(symbols=list(frame.symbols), positions=np.asarray(frame.positions))
        return {
            "step": step_cfg.step,
            "structure_id": structure_id,
            "mode_index": mode_index,
            "format": "extxyz",
            "text": io.extended_xyz_text(atoms, displacements=displacements),
        }
    cached = cache.load(config.step_dir(step_cfg))
    if cached is None:
        raise ConfigError(
            f"step {step_cfg.step} has no cached results yet — run it (or rebuild-cache) first"
        )
    structures = cached.results.structures
    if structure_id is not None:
        structures = tuple(s for s in structures if s.id == structure_id)
        if not structures:
            raise ConfigError(f"no structure {structure_id!r} in step {step_cfg.step}'s cache")
    if not structures:
        raise ConfigError(f"step {step_cfg.step} cached no structures")
    chosen = structures[0]
    return {
        "step": step_cfg.step,
        "structure_id": chosen.id,
        "mode_index": None,
        "format": "extxyz",
        "text": io.extended_xyz_text(chosen.atoms),
    }


def list_structures(config_path: str, step: int | str | None = None) -> dict[str, Any]:
    """What a step actually holds: every structure id, and the modes each one has.

    The enumeration :func:`get_structure` lacks. Without it a caller has to *guess* an id
    and a mode index and read the refusal to find out it guessed wrong, so a mode number
    that belongs to no structure is a request that can only fail.

    ``step`` of ``None`` means the **input seeds**, as everywhere else here. Seeds have no
    modes and report ``modes: {}`` — an empty offering is the honest answer to "which
    mode?" and stops the question being asked at all. A structure whose step computed no
    frequencies (a conformer search, a screen) reports ``modes: null``: no table, as
    :func:`get_frequencies` says it, rather than an empty one.

    Reads the step cache only, never an output file, so it works on a tree copied off a
    cluster: the ids and the mode table are both persisted.
    """
    config = load_config(_config_path(config_path))
    if step is None:
        return {
            "step": None,
            "structures": [
                {"id": s.id, "modes": {}, "imaginary": []} for s in _seeds_for_reading(config)
            ],
        }
    step_cfg = resolve_target(config, step)
    cached = cache.load(config.step_dir(step_cfg))
    if cached is None:
        raise ConfigError(
            f"step {step_cfg.step} has no cached results yet — run it (or rebuild-cache) first"
        )
    return {
        "step": step_cfg.step,
        "structures": [
            {
                "id": s.id,
                "modes": _mode_payload(s.frequencies),
                "imaginary": sorted(s.imaginary_freqs or {}),
            }
            for s in cached.results.structures
        ],
    }


def _config_path(raw: str) -> Path:
    """The ``config_path`` argument every tool here takes, as the one path it means.

    User-expanded and resolved, so the string an agent typed to :func:`save_config` is the
    string every reader accepts back. Spelled per tool, the two would come apart: one tool
    expanding a ``~`` and writing the file, the next handing the same ``~/…`` to ``Path``
    unexpanded and answering "could not read" about the file the tool next door has just
    written — and an agent reusing its own input string, which is the natural thing for
    one to do, would be told its config does not exist.
    """
    return expand_user_path(raw).resolve()


_MAX_STRUCTURE_BYTES = 8 * 1024 * 1024
"""Ceiling on a structure file read for the viewer — a picture, not a trajectory.

ASE will happily read a multi-gigabyte LAMMPS dump into memory, and this is a synchronous
read inside a request. Eight megabytes is far past any single geometry (a 100k-atom PDB is
under ten) and far short of a file that would take the server down with it."""


def read_structure_file(path: str) -> dict[str, Any]:
    """Any structure file ASE can read, as extended-XYZ text for a viewer.

    Deliberately nothing to do with a workflow: no config, no step, no cache, no run tree.
    It answers "what is in this file" and stops there, which is why it is separate from
    :func:`get_structure` rather than another branch inside it.

    ASE reads about ninety formats and most of them are periodic — CIF, VASP ``POSCAR``,
    Quantum Espresso, CASTEP, LAMMPS, FHI-aims. Those carry a cell, and
    :func:`chemrefine.io.extended_xyz_text` emits it as ``Lattice="…"``, so this is the
    first path in ChemRefine that produces one at all: everything else is molecular by
    construction (``pipeline.bootstrap`` accepts only ``.xyz``, a directory or a SMILES
    ``.csv``, no engine parser captures a cell, and the cache stores symbols and positions).
    **Viewing a periodic file is not computing on one** — nothing here makes such a
    structure runnable, and the pipeline would refuse it as an ``input:``.

    The last frame of a multi-frame file, matching every other reader in ChemRefine (the
    energy, the geometry, the frequency table all take the last match): a trajectory's last
    frame is its result.
    """
    target = expand_user_path(path)
    if (why := io.unreachable(target)) is not None:
        raise ConfigError(f"cannot read {target}: {why}")
    if not io.file_there(target):
        raise ConfigError(f"not a file: {target}")
    size = target.stat().st_size
    if size > _MAX_STRUCTURE_BYTES:
        raise ConfigError(
            f"{target} is {size / 1e6:.0f} MB, past the {_MAX_STRUCTURE_BYTES / 1e6:.0f} MB "
            "this reads — it is sized for one geometry, not a trajectory"
        )
    return _structure_payload(target, str(target))


def read_structure_text(name: str, text: str) -> dict[str, Any]:
    """The same read, for a file whose bytes the caller has but whose path is not ours.

    A file dropped onto the page comes from the browser's machine, which over a forwarded
    port is not the machine this server runs on — so there is no path to hand
    :func:`read_structure_file`, only contents and a name. The name still matters: ASE
    picks its parser from the filename, and ``POSCAR`` and ``.cif`` are not guessable from
    a first line.

    Written to a temporary file rather than parsed from a string, so that format detection
    and every one of ASE's ninety readers work exactly as they do for a path — several of
    them seek, and a few open sibling files relative to their own. A temporary directory
    that refuses the copy — full, or not this account's to write — is
    :class:`~chemrefine.errors.WriteRefusedError` naming it, and a machine with no directory
    that takes one is the same refusal, naming the copy.
    """
    import tempfile

    if len(text.encode("utf-8")) > _MAX_STRUCTURE_BYTES:
        raise ConfigError(
            f"{name} is past the {_MAX_STRUCTURE_BYTES / 1e6:.0f} MB this reads — "
            "it is sized for one geometry, not a trajectory"
        )
    # The basename only: this string came from a browser, and a name like `../../etc/passwd`
    # must not become part of a path. It names the temporary file so ASE can see the suffix,
    # inside a directory that is ours and is then removed.
    #
    # `.name` alone is not that guard. It strips the directories off `../../etc/POSCAR`, but
    # a *bare* `..` is a name to pathlib and comes back whole — which would resolve to the
    # parent of the staging directory rather than a file inside it. The three components that
    # are not filenames are named here, rather than trusted to a helper that never claimed
    # to sanitize anything.
    safe = Path(name).name
    if safe in ("", ".", ".."):
        safe = "structure"
    # Asked for inside the net: with no directory that takes a temporary file, the answer
    # is an `OSError` about this copy like any other.
    with io.user_write(Path(safe)):
        staging = Path(tempfile.gettempdir())
    with contextlib.ExitStack() as stack:
        with io.user_write(staging):
            scratch = stack.enter_context(tempfile.TemporaryDirectory(dir=staging))
            target = Path(scratch) / safe
            target.write_text(text, encoding="utf-8")
        return _structure_payload(target, safe)


def _structure_payload(target: Path, shown: str) -> dict[str, Any]:
    """Parse one structure file and shape the viewer's answer; ``shown`` is what to call it.

    The name is passed separately because a dropped file's real home is the user's own
    machine — echoing back the temporary path it was staged at would name somewhere that
    does not exist and will not exist a moment later.
    """
    from ase import Atoms
    from ase.io import read

    try:
        # `index=-1` selects one frame, so this is an Atoms; the signature says
        # `Atoms | list[Atoms]` because the same call with a slice returns the list.
        atoms = cast("Atoms", read(target, index=-1))
    except Exception as e:
        # ASE raises whatever the format's reader raises — a dozen exception types across
        # ninety parsers, none of them documented as a set. The one thing they have in
        # common is that the caller pointed at something ASE could not make a structure
        # from, which is a ConfigError like every other unusable input to this module.
        raise ConfigError(f"cannot read a structure from {shown}: {e}") from e
    if not len(atoms):
        raise ConfigError(f"{shown} parsed, but holds no atoms")
    return {
        "path": shown,
        "format": "extxyz",
        "text": io.extended_xyz_text(atoms),
        "atoms": len(atoms),
        "formula": atoms.get_chemical_formula(),
        # Whether the viewer will draw a box, decided here rather than by the page sniffing
        # the text it was handed.
        "periodic": bool(atoms.cell.rank),
    }


def _seeds_for_reading(config: Config) -> tuple[Structure, ...]:
    """The input seeds, for a caller that is only going to look at them.

    Reuses the real seeder rather than re-reading ``input:``, so the ids shown are the ids
    the run will use — a seed inspected as ``2`` is the ``2`` that appears in ``steps.csv``
    afterwards. It also inherits the seeder's own guards, including the non-finite-coordinate
    check that exists because a seed is the one geometry no parse boundary ever sees.

    The SMILES-CSV form of ``input:`` is refused rather than served: seeding from it
    *embeds* the molecules and writes them under ``output_dir/_seed``, and a read has no
    business doing that — nor importing RDKit to answer a GET. The message says so and names
    the way round it. Every read of the seeds comes through here so that refusal cannot be
    true of one entry point and not the next.
    """
    # The directory question first, in bootstrap's order: it takes a directory as a directory
    # whatever it is called, so testing the suffix first would refuse a folder named
    # `batch.csv` here that bootstrap seeds from.
    seeds_from_smiles = (
        config.input is not None
        and not io.dir_there(config.input)
        and config.input.suffix.lower() == ".csv"
    )
    if seeds_from_smiles:
        raise ConfigError(
            f"{config.input} seeds from SMILES, which has to embed the molecules before "
            "they can be drawn — run the workflow, or use build_structures to write .xyz "
            "seeds and point input: at those"
        )
    return pipeline.bootstrap(config).structures


def _seed_structure(
    config: Config, structure_id: str | None, mode_index: int | None
) -> dict[str, Any]:
    """One of the input seeds, as :func:`chemrefine.pipeline.bootstrap` will number them.

    Reuses the real seeder rather than re-reading ``input:`` here, so the ids the viewer
    shows are the ids the run will use — a seed the user inspects as ``2`` is the ``2``
    that appears in ``steps.csv`` afterwards. It also inherits the seeder's own guards:
    the non-finite-coordinate check that exists because a seed is the one geometry no
    parse boundary ever sees, and the refusal of a seed that is missing, malformed or
    holds no structure — so what comes back here is never empty.

    The SMILES-CSV form of ``input:`` is refused rather than served — see
    :func:`_seeds_for_reading`.
    """
    if mode_index is not None:
        raise ConfigError("the input seeds have no normal modes — name a step to animate one")
    structures = _seeds_for_reading(config)
    if structure_id is not None:
        structures = tuple(s for s in structures if s.id == structure_id)
        if not structures:
            raise ConfigError(f"no seed structure {structure_id!r} in {config.input}")
    chosen = structures[0]
    return {
        "step": None,
        "structure_id": chosen.id,
        "mode_index": None,
        "format": "extxyz",
        "text": io.extended_xyz_text(chosen.atoms),
    }


def _mode_displacements(frame: ParsedResult, mode_index: int) -> NDArray[np.float64]:
    """One normal mode's per-atom displacement, out of a frame's ``(n, 3, modes)`` tensor.

    Takes the frame rather than fetching one, so a caller that already has it — both of
    them do — does not parse the output file a second time to ask about the same mode.
    """
    modes = cast("NDArray[np.float64]", frame.normal_modes)
    n_modes = modes.shape[2]
    if not 0 <= mode_index < n_modes:
        raise ConfigError(f"mode_index {mode_index} out of range (0..{n_modes - 1})")
    return modes[:, :, mode_index]


def _locate_output(step_dir: Path, structure_id: str, recorded: Path) -> Path | None:
    """Where a structure's output is, or ``None`` if it is gone.

    The manifest's own path first: :func:`chemrefine.cache.load_manifest` anchors a
    step-relative entry to ``step_dir``, so the recorded path follows a copied or moved
    tree. Then the structure's ``attemptK/`` directories, **newest attempt first**
    (:func:`chemrefine.ids.attempt_dirs_newest_first`), for an output a retry or NMS moved
    there after the manifest was written — a retried structure has the same basename in
    several of them, and the latest attempt is the one the manifest would be rewritten to
    name.

    By attempt number, never by modification time: a tree copied without timestamps
    carries copy-order mtimes, and a pick by clock would animate a superseded attempt's
    Hessian while :func:`chemrefine.ids.latest_attempt_dir` names the right one.
    """
    if recorded.is_file():
        return recorded
    for attempt in ids.attempt_dirs_newest_first(step_dir / structure_id):
        found = attempt / recorded.name
        if found.is_file():
            return found
    return None


def _mode_frame(config: Config, step_cfg: StepConfig, structure_id: str) -> ParsedResult:
    """The parsed frame carrying a normal-mode tensor, or the reason there is none.

    Shared by :func:`analyze_mode` and :func:`get_structure` — one describes the mode and
    the other draws it, and they must agree about which frame they are talking about.
    """
    step_dir = config.step_dir(step_cfg)
    manifest = cache.load_manifest(step_dir)
    if manifest is None:
        raise ConfigError(f"step {step_cfg.step} has no manifest — it has not run here")
    recorded = next((out for _inp, out, sid in manifest.files if sid == structure_id), None)
    if recorded is None:
        raise ConfigError(f"no structure {structure_id!r} in step {step_cfg.step}'s manifest")
    output = _locate_output(step_dir, structure_id, recorded)
    if output is None:
        raise ConfigError(
            f"cannot find {recorded.name} for structure {structure_id!r}: not at {recorded}, "
            f"nor in an attemptK/ under {step_dir / structure_id}. If this tree was copied or "
            "moved, the outputs did not come with it; otherwise rerun the step to regenerate "
            "them."
        )
    frame = next(
        (f for f in _parse_output_frames(step_cfg.engine, output) if f.normal_modes is not None),
        None,
    )
    if frame is None:
        raise ConfigError(
            f"{output} carries no normal-mode tensor — was this a frequency calculation?"
        )
    return frame


def _parse_output_frames(engine_name: str, output: Path) -> list[ParsedResult]:
    """Re-parse one output file with the engine's own ctx-free parser.

    Dispatch is the :class:`FrequencyOutputParsing` capability, never a name roster, so
    an engine whose outputs carry the frequency/normal-mode sections joins by declaring
    the hook. A name that is not registered at all propagates ``get_engine``'s
    ``EngineNotFoundError`` (exit 3) — the truer refusal, and it lists the registry.
    """
    engine = get_engine(engine_name)
    if isinstance(engine, FrequencyOutputParsing):
        return engine.parse_frequency_output(output)
    raise ConfigError(
        f"mode analysis is not supported for engine {engine_name!r}: "
        "its outputs carry no re-parseable normal-mode section"
    )


def analyze_mode(
    config_path: str,
    step: int | str,
    structure_id: str,
    mode_index: int,
    top_atoms: int = 5,
) -> dict[str, Any]:
    """Which atoms and bonds a normal mode moves — the reaction-coordinate check.

    The semantic half of TS validation: :func:`get_frequencies` says *whether* there is
    exactly one imaginary mode; this says *what that mode does* — the dominant atomic
    displacements and the bond-length change rates along the mode — so the caller can
    judge whether 512i cm⁻¹ is the intended H-transfer coordinate or a methyl rotor.
    The displacement tensor is deliberately not cached (it is a transient the pipeline
    displaces along), so the structure's output file is re-parsed with the engine's own
    parser; a tree whose outputs were cleaned gets told to rerun or rebuild instead.

    ``frequency_cm1`` is that mode's frequency whether or not it is imaginary, and
    ``frequencies`` is the whole table — both from the same re-parse as the displacements,
    so a real mode is named rather than being handed back its own index.

    ``top_atoms`` is clamped at zero for the reason :func:`get_results` clamps its
    pagination: ``[:top_atoms]`` on a negative counts from the end, so ``top_atoms=-1``
    would return every atom *but* the least-displaced one — the opposite of a shorter
    list, and on the tool whose whole job is to say which atoms move most.
    """
    config = load_config(_config_path(config_path))
    step_cfg = resolve_target(config, step)
    frame = _mode_frame(config, step_cfg, structure_id)
    displacement = _mode_displacements(frame, mode_index)
    norms = np.linalg.norm(displacement, axis=1)
    total = float(norms.sum()) or 1.0
    leaders = np.argsort(norms)[::-1][: max(0, top_atoms)]
    imaginary = frame.imaginary_freqs or {}
    # From the whole table, not the imaginary subset, so a real mode is answered with its
    # own frequency.
    table = frame.frequencies or {}
    return {
        "structure_id": structure_id,
        "mode_index": mode_index,
        "frequency_cm1": table.get(mode_index),
        "is_imaginary": mode_index in imaginary,
        "imaginary_freqs": _mode_payload(imaginary) or {},
        "frequencies": _mode_payload(table) or {},
        "top_atoms": [
            {
                "index": int(i),
                "symbol": frame.symbols[int(i)],
                "displacement": float(norms[int(i)]),
                "fraction": float(norms[int(i)] / total),
            }
            for i in leaders
        ],
        "bond_changes": _bond_change_rates(frame, displacement),
    }


def _bond_change_rates(frame: ParsedResult, displacement: Any) -> list[dict[str, Any]]:
    """How fast each bonded distance changes along the mode, largest movers first.

    Bonded = within 1.3x the covalent-radius sum (the conventional slack that keeps
    stretched TS bonds counted). The rate is the directional derivative of the pair
    distance along the mode — sign says forming (negative) vs breaking (positive) —
    which needs no arbitrary displacement magnitude the way a finite step would.
    """
    from ase.data import atomic_numbers, covalent_radii

    positions = np.asarray(frame.positions, dtype=float)
    rates: list[dict[str, Any]] = []
    n = len(frame.symbols)
    for i in range(n):
        for j in range(i + 1, n):
            bond = positions[i] - positions[j]
            distance = float(np.linalg.norm(bond))
            cutoff = 1.3 * (
                covalent_radii[atomic_numbers[frame.symbols[i]]]
                + covalent_radii[atomic_numbers[frame.symbols[j]]]
            )
            if distance > cutoff or distance == 0.0:
                continue
            rate = float(bond @ (displacement[i] - displacement[j]) / distance)
            rates.append(
                {
                    "atoms": f"{frame.symbols[i]}{i}-{frame.symbols[j]}{j}",
                    "distance": distance,
                    "rate": rate,
                }
            )
    rates.sort(key=lambda r: abs(r["rate"]), reverse=True)
    return rates[:5]


def get_failures(config_path: str, step: int | str | None = None) -> dict[str, Any]:
    """Every ledgered failure, with the exit-code taxonomy and the suggested recovery.

    The ledger records *all* failures for visibility; only an ``on_failure: stop``
    step's failures are pending for re-attempt, which is why the suggestion is
    ``rerun-errors`` (re-attempt just those, then continue) rather than a full rerun.
    """
    config = load_config(_config_path(config_path))
    failures = [
        {
            "step": s.step,
            "structure_id": record.structure_id,
            "kind": record.kind.value,
            "reason": record.reason,
        }
        for s in _steps_for(config, step)
        for record in load_failure_records(config.step_dir(s))
    ]
    return {
        "failures": failures,
        "exit_codes": EXIT_CODES,
        "suggested_action": "rerun-errors" if failures else None,
    }


def save_config(path: str, yaml_text: str) -> dict[str, Any]:
    """Validate config YAML text and, only if it is runnable, write it to ``path``.

    The agent-side closer of the authoring loop (draft → validate → **save** →
    scaffold): an MCP client with its own file tools never needs this, but the terminal
    chat and the GUI's agent panel have no other way to put the reviewed artifact on
    disk. Validation gates the write — an unrunnable config is *returned* as its report
    (``written: false``) rather than saved, so no tool call can leave a broken
    ``input.yaml`` where a later ``start_run`` would trip over it; warnings (missing
    templates and the like) do not block, exactly as ``chemrefine validate`` treats
    them. The write itself is atomic (:func:`chemrefine.io.write_user_file`), and
    relative paths inside the text are judged against the file's own directory, the way
    :func:`~chemrefine.config.load_config` will resolve them later. A destination the
    filesystem refuses raises :class:`~chemrefine.errors.WriteRefusedError`: the text is
    not what has to change.
    """
    destination = expand_user_path(path).resolve()
    report = validate_config_text(yaml_text, base_dir=destination.parent)
    payload: dict[str, Any] = {"path": str(destination), "written": False, **report.to_json()}
    if not report.ok:
        return payload
    io.write_user_file(destination, yaml_text)
    payload["written"] = True
    return payload


# ---------------------------------------------------------------------------
# The shared surface — what every harness registers
# ---------------------------------------------------------------------------

TOOLS = (
    get_schema,
    list_engines,
    validate_config,
    validate_config_path,
    summarize_config,
    save_config,
    read_template,
    write_template,
    scaffold_templates,
    start_run,
    run_status,
    get_results,
    get_failures,
    lookup_smiles,
    build_structures,
    get_frequencies,
    analyze_mode,
    get_structure,
    list_structures,
    read_structure_file,
)
"""Every tool this module offers, in working-loop order — the one list both harnesses
register (:mod:`chemrefine.mcp_server` and the embedded agent), living here so neither
optional extra has to import the other's SDK to know the surface."""

MUTATING_TOOLS = frozenset(
    {"save_config", "write_template", "scaffold_templates", "start_run", "build_structures"}
)
"""Tool names that change files or launch work — what a harness gates behind approval.

MCP clients gate on their side (every client confirms tool calls); the embedded chat
agent wraps exactly these in its own confirmation prompt. Every name must match a
member of :data:`TOOLS` — the gate matches by name, so an entry naming nothing gates
nothing, and a mutating tool renamed without this set would silently go ungated. A test
holds the subset relation."""


class ToolCrashed(Exception):
    """A tool's crash, named for the tool: a bug to report, never an answer to the model.

    Raised by :func:`answering` from whatever the tool raised, which is its ``__cause__``.
    Its text is the report — the tool, then the exception's class and message, since a
    ``KeyError`` says only the key — so a harness reporting the failed turn can say whose
    crash it was rather than blame the model endpoint.
    """

    def __init__(self, tool: str, cause: Exception) -> None:
        super().__init__(f"tool {tool} crashed: {type(cause).__name__}: {cause}")


def answering(
    tool: Callable[..., Any], channel: Callable[[str], BaseException]
) -> Callable[..., Any]:
    """``tool`` under the one failure contract every harness applies to it.

    A :class:`~chemrefine.errors.ChemRefineError` is an *answer* to the caller — an
    unknown action, a template not written yet, a lock another driver holds — and its
    message says what to change, so it is re-raised as
    ``channel(`` :func:`~chemrefine.errors.refusal_text` ``)``: the framework's own
    documented way to report a tool's failure to the model, which the model reads and
    adapts to. Anything else is a crash, re-raised as :class:`ToolCrashed` from the
    original: never through the channel, so no harness mistakes a bug for an answer or
    shows the model a traceback, and named for its tool, so the harness that reports the
    failed turn can say which tool it was.

    The channel is passed in, not imported, because this module imports no agent
    framework: the MCP server passes its SDK's ``ToolError``, the embedded agent
    PydanticAI's ``ToolFailed`` — each a failed tool result the model sees, not a request
    to retry. :func:`functools.wraps` keeps the name, docstring and (through
    ``__wrapped__``) the signature, so each framework derives the tool's schema and
    description from the original exactly as it would unwrapped.
    """

    @functools.wraps(tool)
    def answered(*args: Any, **kwargs: Any) -> Any:
        try:
            return tool(*args, **kwargs)
        except ChemRefineError as exc:
            raise channel(refusal_text(exc)) from exc
        except Exception as exc:
            raise ToolCrashed(tool.__name__, exc) from exc

    return answered


def guide_text() -> str:
    """The packaged agent guide (``data/agent_guide.md``) — knowledge beside the tools.

    Read from the wheel so both harnesses serve the identical text: the MCP server as
    the ``chemrefine://guide`` resource, the embedded agent inside its instructions.
    """
    from importlib import resources

    return resources.files("chemrefine").joinpath("data/agent_guide.md").read_text(encoding="utf-8")
