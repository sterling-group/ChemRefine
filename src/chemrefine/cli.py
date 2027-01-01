"""Typer-based command-line interface for ChemRefine.

This is the **only** module that calls :func:`sys.exit` or reads
``sys.argv``. Subcommands map one-to-one to
:class:`~chemrefine.recovery.Action` values:

* ``chemrefine run CONFIG`` — full pipeline from step 1 (caches invalidated).
* ``chemrefine resume CONFIG`` — honor existing cache and re-attempt the pending
  failed jobs of any ``on_failure: stop`` step, then continue.
* ``chemrefine rerun-errors CONFIG [STEP]`` — re-attempt one step's pending
  failed jobs (latest if no STEP), then continue: earlier steps cache-hit and
  submit nothing, later ones resume.
* ``chemrefine rerun CONFIG [STEP]`` — redo one whole step from scratch; every
  other step resumes, so one whose fingerprint no longer holds runs again.
* ``chemrefine rebuild-cache CONFIG [STEP]`` — rebuild one step's cache from
  outputs already on disk (parse only, no submission); later steps re-report
  from their caches for as long as those still match.
* ``chemrefine rebuild-nms CONFIG [STEP]`` — the same rebuild aimed at the NMS
  step: with no STEP it finds the one setting ``nms: true`` rather than taking
  the last. Round 1 is re-parsed and its displaced children re-read from disk,
  so re-resolving costs a read rather than a re-run of the frequencies.

``chemrefine backends {install,list,path}`` manages the per-backend environments
(backends whose dependency trees conflict live in one managed env each, resolved by name —
see :mod:`chemrefine.engines._provision`).

``chemrefine schema`` / ``chemrefine engines [--json]`` print the machine-readable
config schema document and the engine registry (see :mod:`chemrefine.introspect`) —
what a GUI form or an agent reads instead of the prose docs.

Per-step ``on_failure: stop | skip | best`` (in the YAML) decides in-run
behaviour: ``stop`` (default) halts the run after caching the step's successes,
``skip`` drops the failures and continues, ``best`` keeps all (backfilling the
best geometry). The ``failed_jobs.json`` ledger always records which structures
failed (so they're visible), but only ``stop`` failures are pending for
``resume`` / ``rerun-errors`` to re-attempt.

Legacy v1.3.1 flag-style invocations (``chemrefine CONFIG --rebuild_cache N``,
``--rerun_errors N``, ``--skip``, …) are translated to these subcommands by
:func:`chemrefine.cli_legacy.translate_argv` before Typer parses.

Every run command takes ``--maxcores INT`` / ``--maxgpus INT``, which override
``max_cores`` / ``max_gpus`` in the YAML, and ``--dry-run``, which loads and
validates the config without executing. For actions that may submit jobs,
``--compute NAME`` selects a private target and caps the resulting budgets.
``-v`` is the one global flag and goes
before the subcommand; it turns on debug logging.
"""

from __future__ import annotations

import logging
from importlib import import_module
from pathlib import Path
from pkgutil import iter_modules
from typing import TYPE_CHECKING, Annotated, Any

import typer
from typer.core import TyperGroup
from typer.main import get_group

from chemrefine import __version__, cli_legacy, history_commands
from chemrefine.cloud_commands import app as cloud_app
from chemrefine.cluster_commands import app as cluster_app
from chemrefine.compute_commands import app as compute_app
from chemrefine.compute_commands import workflows_app
from chemrefine.errors import ChemRefineError, refusal_text
from chemrefine.pool_commands import app as pool_app
from chemrefine.remote_commands import app as remote_app
from chemrefine.sharing_commands import app as share_app
from chemrefine.tofu_commands import app as tofu_app
from chemrefine.wsl import wsl

if TYPE_CHECKING:
    from chemrefine.config import Config
    from chemrefine.recovery import Action

logger = logging.getLogger("chemrefine")

app = typer.Typer(
    name="chemrefine",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_show_locals=False,
    help="Automated and interoperable manager for computational chemistry workflows.",
)


# ---------------------------------------------------------------------------
# Shared callback (global flags) + version
# ---------------------------------------------------------------------------


def _version_callback(value: bool) -> None:
    """Eager Typer callback for ``--version`` — print and exit."""
    if value:
        typer.echo(f"ChemRefine {__version__}")
        raise typer.Exit()


@app.callback()
def _main(
    verbose: Annotated[
        bool, typer.Option("-v", "--verbose", help="Enable debug-level logging.")
    ] = False,
    version: Annotated[
        bool | None,
        typer.Option(
            "--version",
            help="Show ChemRefine version and exit.",
            callback=_version_callback,
            is_eager=True,
        ),
    ] = None,
) -> None:
    """Configure logging for the rest of the invocation."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def execute(config: Config, action: Action, target: str | None = None) -> int:
    """Run a recovery action — a thin, patchable indirection to
    :func:`chemrefine.recovery.execute`. The annotations resolve under
    ``TYPE_CHECKING`` only, so the heavy imports stay lazy.

    Kept at module scope (rather than imported inside ``_dispatch``) so the heavy
    ``recovery`` import stays lazy yet ``cli.execute`` remains a stable monkeypatch
    target for tests.
    """
    from chemrefine import recovery

    return recovery.execute(config, action, target=target)


def _load(config_path: Path, *, maxcores: int | None, maxgpus: int | None) -> Config:
    """Load + validate ``config_path`` and apply the ``--maxcores`` / ``--maxgpus`` overrides.

    The return annotation resolves under ``TYPE_CHECKING`` only — the
    pydantic/config import stays lazy (it loads only when a command actually
    runs). Both flags beat the YAML, through :meth:`Config.with_budgets`, so
    each is held to its field's own floor rather than to a copy of it here.
    """
    from chemrefine.config import load_config

    return load_config(config_path).with_budgets(max_cores=maxcores, max_gpus=maxgpus)


def _dispatch(
    action_name: str,
    config_path: Path,
    *,
    maxcores: int | None,
    maxgpus: int | None,
    target: str | None,
    dry_run: bool,
    allow_hardware: str | None = None,
    compute: str | None = None,
) -> int:
    """Load the config, then either describe the would-be execution (``--dry-run``) or run it.

    ``action_name`` is the subcommand string (== the :class:`Action` value); the
    enum is resolved lazily so a plain ``--dry-run`` never imports ``recovery``
    (a ``--dry-run`` *with* a target does, to refuse a target no step matches).
    Loading happens inside the same handler as execution so **every**
    :class:`ChemRefineError` — a malformed config included — exits with its
    documented ``exit_code`` (see :mod:`chemrefine.errors`) instead of escaping
    as a traceback.
    """
    try:
        config = _load(config_path, maxcores=maxcores, maxgpus=maxgpus)
        if compute is not None:
            from chemrefine.compute_run import bind_compute

            config = bind_compute(config, compute)
        if target is not None:
            # Resolved here, once, before the dry-run branch: `--dry-run` promises to
            # validate, and it echoed a target no step matched as though it would run —
            # exit 0 on the one mistake a dry run exists to catch. The real run refused
            # the same target a moment later, with the lock already taken.
            from chemrefine.recovery import resolve_target

            resolve_target(config, target)
        if dry_run:
            from chemrefine.engines.api import preview_work

            notes = preview_work(config)
            typer.echo(f"[dry-run] action={action_name}")
            if compute is not None:
                typer.echo(f"[dry-run] compute={compute} dispatch={config.dispatch}")
            typer.echo(f"[dry-run] output_dir={config.output_dir}")
            typer.echo(f"[dry-run] max_cores={config.max_cores}")
            typer.echo(
                f"[dry-run] max_gpus={config.max_gpus if config.max_gpus is not None else 'auto'}"
            )
            for step_cfg in config.steps:
                typer.echo(
                    f"[dry-run] step {step_cfg.step}: "
                    f"{step_cfg.dir_name()} engine={step_cfg.engine} op={step_cfg.operation}"
                )
                if step_cfg.step in notes:
                    typer.echo(f"[dry-run]   {notes[step_cfg.step]}")
            if target is not None:
                typer.echo(f"[dry-run] target step: {target}")
            return 0
        from chemrefine import execution
        from chemrefine.hardware_access import allow_hardware as hardware_permission
        from chemrefine.recovery import Action

        with execution.selected(compute), hardware_permission(allow_hardware):
            return execute(config, Action(action_name), target=target)
    except ChemRefineError as e:
        logger.error("%s", refusal_text(e))
        raise typer.Exit(code=e.exit_code) from e


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------


ConfigArg = Annotated[Path, typer.Argument(..., exists=True, dir_okay=False, readable=True)]
# No ``min=`` on either budget: the floor is the config model's (``max_cores: ge=1``,
# ``max_gpus: ge=0``) and ``Config.with_budgets`` applies it to an override, so a ``0``
# here is the same exit-2 ``ConfigError`` a ``0`` in the YAML is — one rule, one wording.
MaxCoresOpt = Annotated[
    int | None,
    typer.Option("--maxcores", help="Override max_cores from the YAML."),
]
MaxGpusOpt = Annotated[
    int | None,
    # Beats the YAML, like --maxcores; omit to keep the YAML's value (``None`` ⇒
    # auto-resolve).
    typer.Option("--maxgpus", help="Override max_gpus from the YAML."),
]
ComputeOpt = Annotated[
    str | None,
    typer.Option("--compute", help="Use a named local or Slurm target and its resource limits."),
]
DryRunOpt = Annotated[
    bool,
    typer.Option(
        "--dry-run",
        help="Validate the config and describe actions; do not execute.",
    ),
]
HardwareOpt = Annotated[
    str | None,
    typer.Option(
        "--allow-hardware",
        metavar="BACKEND",
        help="Allow submissions to this exact device for this invocation. May incur charges.",
    ),
]
TargetArg = Annotated[
    str | None,
    typer.Argument(help="Step number or name to target. Defaults to the last step."),
]


@app.command()
def run(
    config_path: ConfigArg,
    maxcores: MaxCoresOpt = None,
    maxgpus: MaxGpusOpt = None,
    dry_run: DryRunOpt = False,
    allow_hardware: HardwareOpt = None,
    compute: ComputeOpt = None,
) -> None:
    """Run the full pipeline from step 1, invalidating any existing cache."""
    raise typer.Exit(
        _dispatch(
            "run",
            config_path,
            maxcores=maxcores,
            maxgpus=maxgpus,
            target=None,
            dry_run=dry_run,
            allow_hardware=allow_hardware,
            compute=compute,
        )
    )


@app.command()
def resume(
    config_path: ConfigArg,
    maxcores: MaxCoresOpt = None,
    maxgpus: MaxGpusOpt = None,
    dry_run: DryRunOpt = False,
    allow_hardware: HardwareOpt = None,
    compute: ComputeOpt = None,
) -> None:
    """Resume the pipeline, hitting the on-disk cache for unchanged steps."""
    raise typer.Exit(
        _dispatch(
            "resume",
            config_path,
            maxcores=maxcores,
            maxgpus=maxgpus,
            target=None,
            dry_run=dry_run,
            allow_hardware=allow_hardware,
            compute=compute,
        )
    )


@app.command("rebuild-cache")
def rebuild_cache(
    config_path: ConfigArg,
    target: TargetArg = None,
    maxcores: MaxCoresOpt = None,
    maxgpus: MaxGpusOpt = None,
    dry_run: DryRunOpt = False,
) -> None:
    """Rebuild one step's cache from existing outputs (default: latest); no submission.

    The steps after it re-report from their caches for as long as those still match the
    configuration; the run stops quietly at the first one that does not.
    """
    raise typer.Exit(
        _dispatch(
            "rebuild-cache",
            config_path,
            maxcores=maxcores,
            maxgpus=maxgpus,
            target=target,
            dry_run=dry_run,
        )
    )


@app.command("rebuild-nms")
def rebuild_nms(
    config_path: ConfigArg,
    target: TargetArg = None,
    maxcores: MaxCoresOpt = None,
    maxgpus: MaxGpusOpt = None,
    dry_run: DryRunOpt = False,
) -> None:
    """Re-resolve the NMS step from outputs already on disk; no submission.

    Defaults to the step setting `nms: true` rather than the last step. Round 1 is re-parsed
    and its displaced children re-read from the `attemptK/` they ran in, so re-resolving
    costs a read, not a re-run of the frequencies. The steps after it re-report from their
    caches, like rebuild-cache.
    """
    raise typer.Exit(
        _dispatch(
            "rebuild-nms",
            config_path,
            maxcores=maxcores,
            maxgpus=maxgpus,
            target=target,
            dry_run=dry_run,
        )
    )


@app.command()
def rerun(
    config_path: ConfigArg,
    target: TargetArg = None,
    maxcores: MaxCoresOpt = None,
    maxgpus: MaxGpusOpt = None,
    dry_run: DryRunOpt = False,
    allow_hardware: HardwareOpt = None,
    compute: ComputeOpt = None,
) -> None:
    """Redo one whole step from scratch (default: latest); the others resume."""
    raise typer.Exit(
        _dispatch(
            "rerun",
            config_path,
            maxcores=maxcores,
            maxgpus=maxgpus,
            target=target,
            dry_run=dry_run,
            allow_hardware=allow_hardware,
            compute=compute,
        )
    )


@app.command("rerun-errors")
def rerun_errors(
    config_path: ConfigArg,
    target: TargetArg = None,
    maxcores: MaxCoresOpt = None,
    maxgpus: MaxGpusOpt = None,
    dry_run: DryRunOpt = False,
    allow_hardware: HardwareOpt = None,
    compute: ComputeOpt = None,
) -> None:
    """Re-attempt one step's pending failed jobs (default: latest), then continue the run."""
    raise typer.Exit(
        _dispatch(
            "rerun-errors",
            config_path,
            maxcores=maxcores,
            maxgpus=maxgpus,
            target=target,
            dry_run=dry_run,
            allow_hardware=allow_hardware,
            compute=compute,
        )
    )


# ---------------------------------------------------------------------------
# Introspection — the machine-readable schema and registry views
# ---------------------------------------------------------------------------


@app.command()
def agent(
    config_path: Annotated[
        Path | None,
        typer.Argument(
            exists=True,
            dir_okay=False,
            readable=True,
            help="Config file this session works on (optional).",
        ),
    ] = None,
    provider: Annotated[
        str,
        typer.Option("--provider", help="Endpoint preset: openai, ollama, vllm, or custom."),
    ] = "custom",
    model: Annotated[
        str | None,
        typer.Option("--model", help="Model name, or a provider:model string."),
    ] = None,
    base_url: Annotated[
        str | None,
        typer.Option("--base-url", help="OpenAI-compatible endpoint URL override."),
    ] = None,
    check_only: Annotated[
        bool,
        typer.Option("--check", help="Verify the configured provider/model and exit."),
    ] = False,
) -> None:
    r"""Chat with an embedded agent that authors and triages workflows (terminal REPL).

    The same tools as the MCP server, no client required: multi-provider via
    OpenAI-compatible endpoints (local Ollama/vLLM included) or PydanticAI's native
    provider strings. Mutating tools always ask for confirmation first. Needs the
    ``chemrefine\[agent]`` extra; configuration also via CHEMREFINE_LLM_MODEL /
    _BASE_URL / _API_KEY. ``--check`` probes the endpoint and names the fix
    (start the daemon, pull the model, set the key) without starting a chat — and
    works before the extra is even installed.
    """
    try:
        if check_only:
            from chemrefine.agent import providers

            report = providers.check(
                providers.ProviderConfig.resolve(provider, model=model, base_url=base_url)
            )
            for finding in report.findings:
                typer.echo(finding)
            raise typer.Exit(code=0 if report.ok else 1)
        try:
            from chemrefine.agent import chat
        except ImportError as e:
            logger.error(
                "the embedded agent needs PydanticAI: pip install 'chemrefine[agent]' (%s)", e
            )
            raise typer.Exit(code=1) from e
        chat.main(
            provider=provider,
            model=model,
            base_url=base_url,
            config_path=str(config_path.absolute()) if config_path is not None else None,
        )
    except ChemRefineError as e:
        logger.error("%s", refusal_text(e))
        raise typer.Exit(code=e.exit_code) from e


@app.command()
def gui(
    config_path: Annotated[
        Path | None,
        typer.Argument(
            exists=True,
            dir_okay=False,
            readable=True,
            help="Existing config to load into the builder.",
        ),
    ] = None,
    port: Annotated[
        int | None,
        typer.Option(
            "--port",
            min=0,
            help="Run the loopback workflow builder on this port (0 picks a free port).",
        ),
    ] = None,
    no_browser: Annotated[
        bool, typer.Option("--no-browser", help="Print a private builder URL for SSH access.")
    ] = False,
    browser: Annotated[
        bool, typer.Option("--browser", help="Open the desktop in the local browser.")
    ] = False,
) -> None:
    r"""Open ChemRefine Desktop in its own window and optionally load a workflow.

    Install the ``chemrefine\[gui]`` extra for the desktop. If a native window
    cannot start, ChemRefine tries the default graphical browser. SSH sessions
    and headless hosts retain the private workflow builder for port forwarding.
    """
    try:
        from chemrefine import desktop
        from chemrefine.gui import serve
    except ImportError as e:
        logger.error("the GUI needs flask/waitress: pip install 'chemrefine[gui]' (%s)", e)
        raise typer.Exit(code=1) from e
    path = config_path.absolute() if config_path is not None else None
    local = not serve.is_remote_session() and desktop.has_display()
    if browser and (no_browser or port is not None):
        raise typer.BadParameter("--browser cannot be combined with --no-browser or --port.")
    if browser and not local:
        raise typer.BadParameter("--browser needs a local display. Use --no-browser over SSH.")
    if local and port is None and not no_browser:
        raise typer.Exit(code=desktop.main(config_path=path, browser=browser))
    try:
        # The builder handles display detection and prints its SSH forwarding
        # instructions unless the caller explicitly requested only the URL.
        serve.launch(path, port=port, open_browser=not no_browser)
    except OSError as e:
        # The one OSError a local bind realistically raises: --port names a taken port.
        # (The default path falls back to a kernel-assigned port on its own, so an
        # OSError with no --port is something rarer — surface it without a number.)
        if port is not None:
            logger.error(
                "could not serve on 127.0.0.1:%d (%s) — try --port 0 for a free one", port, e
            )
        else:
            logger.error("could not serve the GUI on 127.0.0.1 (%s)", e)
        raise typer.Exit(code=1) from e


@app.command()
def mcp() -> None:
    r"""Serve ChemRefine's agent tools over the Model Context Protocol (stdio).

    Register it with an MCP client, e.g. ``claude mcp add chemrefine -- chemrefine mcp``
    (or over SSH for a cluster: ``-- ssh login-node chemrefine mcp``). Needs the
    ``chemrefine\[mcp]`` extra; see :mod:`chemrefine.mcp_server`.
    """
    try:
        from chemrefine import mcp_server
    except ImportError as e:
        logger.error(
            "the MCP server needs the Model Context Protocol SDK: "
            "pip install 'chemrefine[mcp]' (%s)",
            e,
        )
        raise typer.Exit(code=1) from e
    mcp_server.main()


@app.command()
def schema() -> None:
    """Print the machine-readable config schema document as JSON.

    The document assembled by :func:`chemrefine.introspect.schema_document`: the config
    schema, the NMS knob schema, and a descriptor per registered engine. Consumers that
    cannot import chemrefine (the GUI's forms, an agent writing a config) read this
    instead of the docs, so it is generated from the validating models and cannot drift.
    """
    import json

    from chemrefine.introspect import schema_document

    typer.echo(json.dumps(schema_document(), indent=2))


@app.command()
def validate(
    config_path: ConfigArg,
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit the structured validation report as JSON.")
    ] = False,
) -> None:
    """Validate a config and report every finding at once; exit 2 if it cannot run.

    The non-raising twin of loading: pydantic errors keep their field locations,
    registry-aware checks (unknown engine, bad option values, missing templates) are
    included, and warnings do not affect the exit code. See :mod:`chemrefine.validate`.
    """
    import json

    from chemrefine.validate import validate_config_file

    report = validate_config_file(config_path)
    if as_json:
        typer.echo(json.dumps(report.to_json(), indent=2))
    else:
        for issue in report.issues:
            where = ".".join(str(part) for part in issue.loc) or "config"
            typer.echo(f"error [{issue.kind}] at {where}: {issue.message}")
        for warning in report.warnings:
            where = ".".join(str(part) for part in warning.loc) or "config"
            typer.echo(f"warning [{warning.kind}] at {where}: {warning.message}")
        if report.ok:
            steps = report.config.steps if report.config is not None else ()
            typer.echo(f"OK: {len(steps)} step(s) validated")
    if not report.ok:
        raise typer.Exit(code=2)


@app.command()
def scaffold(
    config_path: ConfigArg,
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite", help="Rewrite existing template files with starters."),
    ] = False,
) -> None:
    """Write starter templates for every file the config expects but lacks.

    Step templates for each template-driven step and the SLURM header(s) dispatch would
    pick. Existing files are kept unless --overwrite. See :mod:`chemrefine.scaffold`.
    """
    try:
        from chemrefine.config import load_config
        from chemrefine.scaffold import plan_templates, scaffold_templates

        config = load_config(config_path)
        written = set(scaffold_templates(config, overwrite=overwrite))
        for plan in plan_templates(config):
            state = "wrote" if plan.path in written else "kept"
            typer.echo(f"{state} {plan.path}")
    except ChemRefineError as e:
        logger.error("%s", refusal_text(e))
        raise typer.Exit(code=e.exit_code) from e


@app.command()
def engines(
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit the full engine descriptors as JSON.")
    ] = False,
) -> None:
    """List registered engines: template kind, options model, capabilities."""
    import dataclasses
    import json

    from chemrefine.introspect import describe_engines

    descriptors = describe_engines()
    if as_json:
        typer.echo(json.dumps([dataclasses.asdict(d) for d in descriptors], indent=2))
        return
    for d in descriptors:
        template = f"template .{d.template_suffix}" if d.template_driven else "no template"
        options = "options model" if d.options_schema is not None else "template-configured"
        caps = ", ".join(d.capabilities) if d.capabilities else "-"
        typer.echo(f"{d.name:14} {template:14} {options:20} {caps}")


# ---------------------------------------------------------------------------
# backends — manage per-backend environments (provision once, reuse every run)
# ---------------------------------------------------------------------------

backends_app = typer.Typer(
    no_args_is_help=True,
    help="Manage per-backend environments (one managed env per backend extra).",
)
app.add_typer(backends_app, name="backends")
app.add_typer(compute_app, name="compute")
app.add_typer(cloud_app, name="cloud")
app.add_typer(workflows_app, name="workflows")
app.add_typer(pool_app, name="pool")
app.add_typer(remote_app, name="remote")
app.add_typer(cluster_app, name="cluster")
app.add_typer(tofu_app, name="tofu")
app.add_typer(share_app, name="share")


@backends_app.command("install")
def backends_install(
    extras: Annotated[
        list[str],
        typer.Argument(
            help="Backend extra(s) to provision — `chemrefine backends list` names them."
        ),
    ],
    python: Annotated[
        str | None,
        typer.Option(
            "--python",
            help="Build the env(s) with this Python: a version (3.12), a command name, or a "
            "path. Default: the newest one each backend's extra supports.",
        ),
    ] = None,
) -> None:
    """Provision managed env(s) so steps can run these backends side by side.

    Each env is built with the same tool that created the current environment
    (conda / uv / venv) under ``$CHEMREFINE_HOME`` and reused by every later run;
    run this once (on HPC: on a login node with internet) per backend you use.

    The Python each env is built on is the newest one that backend's extra installs on —
    which is this interpreter unless the backend's stack has no wheels for it.
    """
    from chemrefine.engines import (
        backend_env_python,
        build_backend_env,
        known_backend_extras,
        resolve_base_python,
    )

    known = known_backend_extras()
    unknown = [e for e in extras if e not in known]
    if unknown:
        raise typer.BadParameter(f"unknown backend(s) {unknown}; known: {sorted(known)}")
    for extra in extras:
        try:
            # Only a fresh env chooses an interpreter; an existing one is extended on the
            # Python it already has, and asking for a choice there could refuse a build that
            # is going to succeed.
            if backend_env_python(extra).is_file():
                typer.echo(f"provisioning {extra} …")
            else:
                typer.echo(
                    f"provisioning {extra} on Python "
                    f"{resolve_base_python(extra, override=python).version} …"
                )
            built = build_backend_env(extra, python=python)
        except ChemRefineError as e:
            typer.echo(str(e), err=True)
            raise typer.Exit(code=e.exit_code) from e
        typer.echo(f"{extra}: {built}")


@backends_app.command("list")
def backends_list() -> None:
    """List every known backend extra and whether its managed env is provisioned."""
    from chemrefine.engines import backend_env_python, known_backend_extras

    for extra in sorted(known_backend_extras()):
        python = backend_env_python(extra)
        status = str(python) if python.is_file() else "not provisioned"
        typer.echo(f"{extra:16} {status}")


@backends_app.command("path")
def backends_path(
    extra: Annotated[
        str, typer.Argument(help="Backend extra — `chemrefine backends list` names them.")
    ],
) -> None:
    """Print the managed env's python for one backend (exit 1 if not provisioned)."""
    from chemrefine.engines import backend_env_python

    python = backend_env_python(extra)
    typer.echo(str(python))
    if not python.is_file():
        raise typer.Exit(code=1)


# ---------------------------------------------------------------------------
# Legacy (v1.3.1) flag-style CLI → subcommand translation
# ---------------------------------------------------------------------------


class _LazyCommands(TyperGroup):
    """Load optional commands only when their subgroup is selected."""

    def parse_args(self, ctx: Any, args: list[str]) -> list[str]:
        """Import the command definitions without making top-level help load the SDK stack."""
        module = import_module(
            f"chemrefine.{self.name}_commands"
            if self.name in {"catalog", "team", "roles"}
            else f"chemrefine.engines.{self.name}.commands"
        )
        self.commands = get_group(module.app).commands
        return super().parse_args(ctx, args)


def _register_engine_commands() -> None:
    """Discover opt-in command groups alongside the bundled engine packages."""
    root = Path(__file__).parent / "engines"
    for package in iter_modules([str(root)]):
        if (
            package.ispkg
            and not package.name.startswith("_")
            and any(mod.name == "commands" for mod in iter_modules([str(root / package.name)]))
        ):
            app.add_typer(
                typer.Typer(cls=_LazyCommands, no_args_is_help=True),
                name=package.name,
                help=f"Inspect {package.name} devices, workloads and results.",
            )


_register_engine_commands()
app.add_typer(
    typer.Typer(cls=_LazyCommands, no_args_is_help=True),
    name="roles",
    help="Inspect scientific roles, review typed workflows and evaluate local evidence.",
)
app.add_typer(
    typer.Typer(cls=_LazyCommands, no_args_is_help=True),
    name="catalog",
    help="Archive, verify and share completed workflow results.",
)
app.add_typer(
    typer.Typer(cls=_LazyCommands, no_args_is_help=True),
    name="team",
    help="Manage scientific projects, immutable workflows and published datasets.",
)
app.command("wsl", context_settings={"allow_extra_args": True, "allow_interspersed_args": False})(
    wsl
)
app.command("history")(history_commands.history)
app.command("reconcile")(history_commands.reconcile)

SUBCOMMANDS: frozenset[str] = frozenset(get_group(app).commands)
"""Every subcommand and command group, spelled as Typer spells them.

The vocabulary :func:`chemrefine.cli_legacy.translate_argv` passes through untouched:
a first positional outside it is read as a v1.3.1 ``CONFIG`` and rewritten to
``chemrefine run <name>``. Read off the built Click group once every command above is
registered, so a new command joins the translator by existing — a hand-kept copy would
miss the next new command, and ``chemrefine <it>`` would be rewritten to ``run <it>``.
"""


def main() -> None:
    """Entry point: translate any legacy flag-style argv, then run the Typer app."""
    import sys

    sys.argv[1:] = cli_legacy.translate_argv(sys.argv[1:], SUBCOMMANDS)
    app()
