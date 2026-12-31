"""Action dispatcher — run / resume / rerun-errors / rerun / rebuild-cache / rebuild-nms.

The CLI maps each subcommand to an :class:`Action` and calls :func:`execute`.
Failure handling is per step via ``on_failure: stop | skip | best``: ``stop``
(the default) halts the run after caching the step's successes, ``skip`` drops
failures and continues, ``best`` keeps all (backfilling the best geometry).
Only a ``stop`` step leaves failures pending — and these actions recover them:

* ``run`` — wipe every step's cache and re-execute from scratch.
* ``resume`` — honor the on-disk cache and re-attempt the pending failed jobs
  of any ``on_failure: stop`` step (only those: ``skip`` / ``best`` failures are
  already resolved), then continue. The ``failed_jobs.json`` ledger records the
  failures of *every* policy, so they're always visible.
* ``rerun-errors [step]`` — re-attempt one step's pending failed jobs (latest if no step
  given), then continue. Scoped backwards only: the steps before it cache-hit and submit
  nothing, the steps after it resume, because the halt that left the failures pending is
  what stopped them running in the first place.
* ``rerun [step]`` — redo one whole step from scratch; every other step resumes, so one
  whose fingerprint no longer holds re-executes too.
* ``rebuild-cache [step]`` — rebuild one step's cache from outputs already on
  disk (parse only, no submission). The steps after it are re-reported from
  their caches, stopping quietly at the first one the configuration can no
  longer serve.
* ``rebuild-nms [step]`` — the same rebuild, aimed at the NMS step (the one setting
  ``nms: true``, rather than the last step every other action defaults to). Round 1 is
  re-parsed and its displaced children re-read from the ``attemptK/`` they ran in, so
  re-resolving costs a read rather than a re-run of the frequencies.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from enum import StrEnum

from chemrefine import cache, pipeline
from chemrefine.config import Config, StepConfig
from chemrefine.engines.api import plan_inputs, require_hardware_access
from chemrefine.errors import ChemRefineError, ConfigError
from chemrefine.step import RunPlan, StepMode

logger = logging.getLogger(__name__)


class Action(StrEnum):
    """Lifecycle action requested by the CLI — the recovery vocabulary, in one place.

    Everything that speaks it reads it from here: the CLI's subcommands, the agent's
    ``start_run``, the GUI's Run panel (through the schema document, see
    :func:`describe_actions`) and the tests that hold the agent guide to it. What a member
    means to a caller is a property below rather than a roster kept beside the enum, in
    another language, that a new member would have to be added to by hand.
    """

    RUN = "run"
    RESUME = "resume"
    REBUILD_CACHE = "rebuild-cache"
    REBUILD_NMS = "rebuild-nms"
    RERUN = "rerun"
    RERUN_ERRORS = "rerun-errors"

    @property
    def takes_target(self) -> bool:
        """Whether the action aims at one step; ``run`` and ``resume`` drive the whole pipeline.

        Held to the CLI by ``tests/test_cli.py``: the subcommand of the same name declares a
        ``target`` argument exactly when this says so.
        """
        return self not in (Action.RUN, Action.RESUME)

    @property
    def label(self) -> str:
        """The action as a button reads it."""
        return _DESCRIPTIONS[self][0]

    @property
    def blurb(self) -> str:
        """What the action does, in the words a confirmation dialog uses."""
        return _DESCRIPTIONS[self][1]


_DESCRIPTIONS: dict[Action, tuple[str, str]] = {
    Action.RUN: ("Run", "start the full pipeline from step 1, ignoring the cache"),
    Action.RESUME: ("Resume", "carry on where the tree left off, honouring the cache"),
    Action.REBUILD_CACHE: (
        "Rebuild cache",
        "re-parse the outputs already on disk — submits nothing",
    ),
    Action.REBUILD_NMS: ("Rebuild NMS", "redo the normal-mode resolution from the outputs on disk"),
    Action.RERUN: ("Rerun", "recompute, discarding what is cached for it"),
    Action.RERUN_ERRORS: ("Rerun errors", "re-attempt the ledgered failures, then carry on"),
}
"""Label and blurb per action — beside the enum, held complete by ``tests/test_recovery.py``.

A dialog that misdescribes what it confirms is worse than none, so each member's sentence is
its own; a member without one fails the test rather than reaching a page as ``undefined``.
"""


def describe_actions() -> list[dict[str, object]]:
    """The vocabulary as the schema document carries it: one record per action.

    ``name`` is the spelling every entry point takes, ``label`` how a button reads it,
    ``blurb`` what a confirmation says it does, ``takes_target`` whether it aims at a step.
    Served rather than restated: the GUI's Run panel renders its buttons and confirms its
    dialogs from this list, so an action added here reaches the page with no edit there —
    the same way a new engine reaches the engine dropdown.
    """
    return [
        {"name": a.value, "label": a.label, "blurb": a.blurb, "takes_target": a.takes_target}
        for a in Action
    ]


def resolve_target(config: Config, key: str | int) -> StepConfig:
    """Look up a step by number or name; raise :class:`ConfigError` if missing.

    **The one step lookup.** The CLI's targets, the agent tools' ``step`` arguments and
    the GUI behind them all resolve here, so one typo gets one refusal, and the refusal
    lists what would have matched — spelled per caller, the copies would drift. A
    :class:`~chemrefine.errors.ConfigError` — exit 2, the documented "config invalid" code
    — because a target no step matches is a mistake about the config's own vocabulary; as
    the base :class:`ChemRefineError` the same typo would exit 1 from the CLI and 2 from the
    agent tools.
    """
    step = config.find_step(key)
    if step is None:
        raise ConfigError(
            f"no step matches {key!r}; available: {[s.dir_name() for s in config.steps]}"
        )
    return step


def _resolve_target_or_last(config: Config, target: str | int | None) -> StepConfig:
    """Resolve ``target`` to a step, defaulting to the last step when it's None."""
    return config.steps[-1] if target is None else resolve_target(config, target)


def invalidate_step(config: Config, step_cfg: StepConfig) -> None:
    """Discard one step's state so the next run genuinely re-executes it.

    Results *and* manifest (:func:`chemrefine.cache.discard_step`): keeping the manifest
    would leave the step looking merely interrupted rather than deliberately discarded, and
    ``resume`` would then re-parse the outputs from disk instead of resubmitting them —
    which is the opposite of what ``run`` and ``rerun`` ask for.
    """
    step_dir = config.step_dir(step_cfg).resolve()
    cache.discard_step(step_dir)
    logger.info("discarded cached state for %s", step_cfg.dir_name())


def _action_run(config: Config, _target: str | int | None) -> None:
    """Invalidate every step's cache, then run from scratch."""
    for step_cfg in config.steps:
        invalidate_step(config, step_cfg)
    pipeline.run(config, RunPlan(default=StepMode.EXECUTE))


def _action_resume(config: Config, _target: str | int | None) -> None:
    """Run the pipeline honoring whatever caches are on disk.

    Every step is in ``RESUME`` mode, so whichever ``on_failure: stop`` step is
    pending gets its failures re-attempted.
    """
    pipeline.run(config, RunPlan(default=StepMode.RESUME))


def _action_rerun(config: Config, target: str | int | None) -> None:
    """Redo one whole step from scratch (latest if ``target`` is None), then resume.

    Invalidates the target step's cache — results *and* manifest, so an NMS step really
    re-displaces rather than reusing round 1 — and runs the pipeline in ``RESUME``. Prior
    steps therefore behave as they would under ``resume``: served from cache when it is
    valid, brought up to date when it is not. To repair only failed jobs without redoing
    successful ones, use ``resume`` (incremental).
    """
    target_step = _resolve_target_or_last(config, target)
    invalidate_step(config, target_step)
    pipeline.run(config, RunPlan(default=StepMode.RESUME))


def _action_rerun_errors(config: Config, target: str | int | None) -> None:
    """Re-attempt one step's pending failed jobs (latest if ``target`` is None), then continue.

    Scoped *backwards* only: steps before the target cache-hit and submit nothing, the target
    step's still-failed structures are resubmitted (it must be ``on_failure: stop`` to have
    pending failures), and everything after it resumes.

    Later steps resume rather than cache-hit because the run halted at the target — that is
    what left the failures pending — so they have no cache to hit and never ran. Left
    ``CACHE_ONLY`` they would raise from :func:`chemrefine.step.run_step` for a cache that
    cannot exist, which would fail the command after it has repaired what it was pointed at,
    and tell the user to run ``resume`` — the command they just ran.
    """
    target_step = _resolve_target_or_last(config, target)
    step_dir = config.step_dir(target_step).resolve()
    n_failed = len(cache.load_failure_records(step_dir))
    if not n_failed:
        logger.info(
            "rerun-errors: %s has no recorded failures to rerun",
            target_step.dir_name(),
        )
    elif target_step.leaves_failures_pending:
        logger.info(
            "rerun-errors: re-attempting %d failed job(s) in %s",
            n_failed,
            target_step.dir_name(),
        )
    else:
        # The ledger is visibility-only for skip/best — run_step never
        # re-attempts those, so don't claim a re-attempt is happening.
        logger.info(
            "rerun-errors: %s recorded %d failure(s) but on_failure=%s resolved them; "
            "nothing is pending (use `rerun %s` to redo the whole step)",
            target_step.dir_name(),
            n_failed,
            target_step.on_failure,
            target_step.step,
        )
    pipeline.run(
        config,
        RunPlan(
            default=StepMode.CACHE_ONLY,
            overrides={
                step_cfg.step: StepMode.RESUME
                for step_cfg in config.steps
                if step_cfg.step >= target_step.step
            },
        ),
    )


def _rebuild_plan(step_cfg: StepConfig) -> RunPlan:
    """Re-parse ``step_cfg`` from the outputs on disk, submitting nothing anywhere.

    What both rebuild actions mean, held in one place because they differ only in which step
    they aim at. Earlier steps cache-hit to supply the upstream state; the target is
    re-parsed (and, for NMS, re-resolved from the round-2 outputs already under its
    ``attemptK/``); the steps after it are re-reported best-effort — served from their
    caches when the current configuration still matches them, and ending the run quietly at
    the first one it cannot serve (see :attr:`~chemrefine.step.RunPlan.stop_after`), so the
    cumulative report never silently loses rows the tree can still vouch for.
    """
    return RunPlan(
        default=StepMode.CACHE_ONLY,
        overrides={step_cfg.step: StepMode.REBUILD},
        stop_after=step_cfg.step,
    )


def _action_rebuild_cache(config: Config, target: str | int | None) -> None:
    """Rebuild one step's cache from outputs already on disk (no submission).

    The target step (the last, given none) is re-parsed from its existing outputs and its
    ``StepCache`` rewritten. Use after a parser or cache change to avoid re-running finished
    jobs. See :func:`_rebuild_plan` for what that does to the steps around it.
    """
    pipeline.run(config, _rebuild_plan(_resolve_target_or_last(config, target)))


def _nms_target(config: Config, target: str | int | None) -> StepConfig:
    """The NMS step ``rebuild-nms`` acts on: the one named, or the only one there is.

    The single action that resolves a target by what a step *is* rather than where it sits,
    because "the NMS step" is what a user has in mind when reaching for this command — and
    the last step, which every other action defaults to, is rarely it. Two NMS steps make
    the phrase ambiguous, so it asks rather than guessing at one of them.
    """
    if target is not None:
        step_cfg = resolve_target(config, target)
        if not step_cfg.nms:
            raise ChemRefineError(
                f"step {step_cfg.step} ({step_cfg.dir_name()}) is not a normal-mode-sampling "
                f"step, so there is nothing for `rebuild-nms` to re-resolve; "
                f"`chemrefine rebuild-cache {target}` rebuilds it from its outputs"
            )
        return step_cfg
    nms_steps = [s for s in config.steps if s.nms]
    if not nms_steps:
        raise ChemRefineError(
            "no step sets `nms: true`, so there is no NMS step to rebuild; "
            f"available steps: {[s.dir_name() for s in config.steps]}"
        )
    if len(nms_steps) > 1:
        raise ChemRefineError(
            "more than one step sets `nms: true`, so `rebuild-nms` cannot tell which you "
            f"mean; name one: {[s.dir_name() for s in nms_steps]}"
        )
    return nms_steps[0]


def _action_rebuild_nms(config: Config, target: str | int | None) -> None:
    """Re-resolve one NMS step from the outputs already on disk (no submission).

    Round 1 is re-parsed and its displaced children are re-derived and read back from the
    ``attemptK/`` they ran in, so tuning what counts as *resolved* costs a re-read rather
    than a re-run. The frequencies are the expensive part of an NMS step and they are
    already on disk; recomputing them is what ``rerun`` is for. A child the re-read finds at
    the target over a canonical output that is not its own is ledgered here, never
    promoted (:func:`chemrefine.nms.rebuild_nms`): the run that follows displaces that
    structure again and promotes a winner of its own.

    Aimed at the NMS step rather than the last one — see :func:`_nms_target`.
    """
    pipeline.run(config, _rebuild_plan(_nms_target(config, target)))


_HANDLERS: dict[Action, Callable[[Config, str | int | None], None]] = {
    Action.RUN: _action_run,
    Action.RESUME: _action_resume,
    Action.RERUN_ERRORS: _action_rerun_errors,
    Action.REBUILD_CACHE: _action_rebuild_cache,
    Action.RERUN: _action_rerun,
    Action.REBUILD_NMS: _action_rebuild_nms,
}


def execute(
    config: Config,
    action: Action,
    target: str | int | None = None,
) -> int:
    """Dispatch ``action`` for ``config`` and return a process exit code.

    The lock is taken around the whole action, not just the pipeline inside it:
    :func:`_action_run` and :func:`_action_rerun` invalidate caches *before*
    :func:`chemrefine.pipeline.run` starts, and a second driver arriving in that window
    would delete state the first is about to reuse. ``pipeline.run`` acquires the same
    lock reentrantly, so a caller driving it directly is equally guarded.
    """
    handler = _HANDLERS.get(action)
    if handler is None:
        raise ChemRefineError(f"unknown action: {action!r}")
    with pipeline.run_lock(config.output_dir):
        # Before the handler, not inside `pipeline.run`'s own (reentrant) turn, for two
        # reasons. A refusal must land before anything mutates: `run` and `rerun`
        # discard caches and manifests ahead of `pipeline.run`, and a fence that fired
        # only inside it would leave a refused command having destroyed state on the
        # way to being refused — the tree must be exactly as found. And no mutation may
        # happen while a dead driver's jobs still write into the tree, which is what the
        # fence is asking. (The invalidation touches only step.json, arrays.npz and the
        # manifest; the lease ledgers survive it, so the inner fence re-reads the same
        # evidence and finds it already swept.)
        pipeline.require_no_live_jobs(config)
        # Check destructive actions before they discard any cache. Other actions
        # use the pipeline's exact submittable subset, including read-only recovery.
        if action in (Action.RUN, Action.RERUN):
            require_hardware_access(plan_inputs(config).steps)
        handler(config, target)
    return 0
