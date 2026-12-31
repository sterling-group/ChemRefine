"""MkDocs hook: the engine, backend and extras tables, generated from the code.

The rosters these tables show already exist in the code — the engines in
:data:`chemrefine.engines.api.ENGINES` with their capabilities detected by ``isinstance``,
the backends in each provisionable engine's ``backend_extras()``, the MLIP task names in
:mod:`chemrefine.engines.mlip.registry`, the pip extras in ``pyproject.toml``. A roster
typed a second time in prose drifts from the registry with the next engine. So the pages
carry a directive and this hook fills it in at build time: a registered engine is
described the moment it registers, and no roster can disagree with the registry because
there is only one.

Facts only. What a knob *means* — that Q-Chem takes its parallelism on the command line
where ORCA takes it in ``%pal`` — is not in the models (they declare no field
descriptions), so the per-engine option tables stay hand-written beside these.

Runs at ``on_page_markdown``, so what it emits is ordinary markdown that ``--strict``
still link-checks. An unknown ``chemrefine:`` directive raises rather than rendering
as an HTML comment nobody would notice.
"""

from __future__ import annotations

import re
import tomllib
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_PYPROJECT = _REPO_ROOT / "pyproject.toml"
#: Where an engine's own page lives, if it has one: ``docs/engines/<name>.md``. The engine
#: table links a row to it the moment the file exists, so a new engine's page is reachable
#: without a hand edit to the index — the roster stays generated, links included.
_ENGINE_PAGES = _REPO_ROOT / "docs" / "engines"

#: ``<!-- chemrefine:name -->`` alone on a line. Anchored so prose *about* a directive
#: (this module's own docs, for one) is never mistaken for a directive.
_DIRECTIVE = re.compile(r"^[ \t]*<!--[ \t]*chemrefine:([a-z][a-z-]*)[ \t]*-->[ \t]*$", re.MULTILINE)

#: A self-referential extra (``chemrefine[server]``) — rendered as the extra it pulls in
#: rather than as a dependency line, so ``[gui] = [server]`` reads as the alias it is.
_SELF_EXTRA = re.compile(r"^chemrefine\[([^\]]+)\]$")


def _cell(text: str) -> str:
    """Escape the one character that would silently split a markdown table row."""
    return text.replace("|", "\\|")


def _code_list(values: Iterable[object], empty: str) -> str:
    """Render an iterable of names as inline code, or ``empty`` when there are none."""
    items = tuple(values)
    return ", ".join(f"`{_cell(str(v))}`" for v in items) if items else empty


def _table(header: tuple[str, ...], rows: list[tuple[str, ...]]) -> str:
    """A GitHub-flavoured markdown table; the header row fixes the column count."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def _engines_table() -> str:
    """Every registered engine: its template, `operation:` vocabulary, NMS, executables,
    backends."""
    from chemrefine.introspect import describe_engines

    rows: list[tuple[str, ...]] = []
    for d in describe_engines():
        template = f"`step{{N}}.{d.template_suffix}` ({d.label})" if d.template_driven else "none"
        if d.operation_profiles:
            required = [op for op, p in d.operation_profiles.items() if p.template_driven]
            if required and len(required) < len(d.operation_profiles):
                template += f" for {_code_list(required, '')} only"
        page = _ENGINE_PAGES / f"{d.name}.md"
        rows.append(
            (
                f"[`{d.name}`]({page.name})" if page.is_file() else f"`{d.name}`",
                template,
                # Empty is not "no operations": OperationsDeclaring is opt-in, and an
                # engine that does not declare one treats `operation:` as a free label.
                _code_list(d.operations, "any — treated as a label"),
                "yes" if "nms" in d.capabilities else "—",
                _code_list(d.executable_keys, "—"),
                _code_list(d.backend_extras, "none needed"),
            )
        )
    return _table(
        ("Engine", "Step template", "`operation:`", "NMS", "`executables:`", "Backend env"), rows
    )


def _qiskit_methods_table() -> str:
    """Read operation and source support from the same profiles as the workflow builder."""
    from chemrefine.introspect import describe_engines

    qiskit = next(d for d in describe_engines() if d.name == "qiskit")
    if not qiskit.operation_profiles:
        raise ValueError("missing Qiskit operation profiles")
    rows = [
        (
            f"`{operation}`",
            _code_list(profile.methods, "—"),
            _code_list(profile.linked_methods, "—"),
        )
        for operation, profile in qiskit.operation_profiles.items()
    ]
    return _table(("Operation", "Available algorithms", "Accepts `source`"), rows)


def _releases(tasks: list[str]) -> str:
    """The ``model_name`` releases a backend's tasks declare, or that it declares none."""
    from chemrefine.engines.mlip.registry import backend_spec

    if not tasks:
        return "—"
    library = backend_spec(tasks[0]).library
    cells = [
        f"`{task}`: " + _code_list(library.releases[task], "none")
        for task in tasks
        if task in library.releases
    ]
    return "; ".join(cells) or "not declared"


def _backends_table() -> str:
    """The names ``chemrefine backends install`` accepts, and what each unlocks."""
    from chemrefine.engines import known_backend_extras
    from chemrefine.engines.mlip.registry import (
        backend_spec,
        registered_backends,
        registered_trainers,
        trainer_for,
    )
    from chemrefine.introspect import describe_engines

    engines = describe_engines()
    trainable = registered_trainers()
    tasks_by_extra: dict[str, list[str]] = {}
    for task in sorted(registered_backends()):
        tasks_by_extra.setdefault(backend_spec(task).library.extra, []).append(task)

    rows: list[tuple[str, ...]] = []
    for extra in sorted(known_backend_extras()):
        tasks = tasks_by_extra.get(extra, [])
        # A training engine needs a backend with a trainer: `trainer_for` raises
        # ConfigError ("can be run but not trained") for any task registered without
        # one, so `mlip-train` is listed only against extras whose tasks train. Every
        # bundled backend currently does; the guard is what keeps this table honest
        # for a future backend that registers a calculator alone. This applies only
        # to the training engine: other artifact engines, such as quantum experiments,
        # need their declared backend but no MLIP trainer.
        users = [
            d.name
            for d in engines
            if extra in d.backend_extras
            and (d.name != "mlip-train" or any(t in trainable for t in tasks))
        ]
        # What an `mlip-train` step with no `model_name` starts from: the trainer's declared
        # release, or from scratch when it declares none.
        starts = sorted({trainer_for(t).default_foundation for t in tasks if t in trainable})
        rows.append(
            (
                f"`{extra}`",
                _code_list(users, "—"),
                _code_list(tasks, "—"),
                _releases(tasks),
                ", ".join(f"`{_cell(s)}`" if s else "scratch" for s in starts) or "—",
                _code_list(_third_party(extra), "—"),
            )
        )
    header = (
        "Backend",
        "Engines",
        "`task_name`(s)",
        "`model_name` releases",
        "Trains from, unset",
        "Installs",
    )
    return _table(header, rows)


def _extras_table() -> str:
    """Every pip extra in ``pyproject.toml``: what each installs and which extras it pulls in."""
    optional = _optional_dependencies()
    rows: list[tuple[str, ...]] = []
    for extra in sorted(optional):
        third_party = _third_party(extra)
        aliased = _aliases(extra)
        rows.append(
            (
                f"`[{extra}]`",
                _code_list(third_party, "—"),
                _code_list((f"[{a}]" for a in aliased), "—"),
            )
        )
    return _table(("Extra", "Installs", "Also pulls"), rows)


def _optional_dependencies() -> dict[str, list[str]]:
    """``[project.optional-dependencies]`` — the source of truth for what is installable."""
    data = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))
    result: dict[str, list[str]] = data["project"]["optional-dependencies"]
    return result


def _third_party(extra: str) -> list[str]:
    """One extra's real dependencies — its ``chemrefine[...]`` self-references removed."""
    return [d for d in _optional_dependencies().get(extra, []) if not _SELF_EXTRA.match(d)]


def _aliases(extra: str) -> list[str]:
    """The other extras this one pulls in, flattened from its ``chemrefine[a,b]`` entries."""
    names: list[str] = []
    for dep in _optional_dependencies().get(extra, []):
        if match := _SELF_EXTRA.match(dep):
            names += [part.strip() for part in match.group(1).split(",")]
    return names


#: Directive name -> the markdown it expands to. Adding a table means adding one entry.
_TABLES: dict[str, Callable[[], str]] = {
    "engines": _engines_table,
    "qiskit-methods": _qiskit_methods_table,
    "backends": _backends_table,
    "extras": _extras_table,
}


def on_page_markdown(markdown: str, **kwargs: Any) -> str:
    """Expand every ``<!-- chemrefine:… -->`` directive on one page.

    Raises
    ------
    ValueError
        If a directive names no known table. A typo would otherwise render as an HTML
        comment — invisible on the built page and invisible in review.
    """

    def expand(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in _TABLES:
            raise ValueError(
                f"unknown directive <!-- chemrefine:{name} -->; known tables: {sorted(_TABLES)}"
            )
        return _TABLES[name]()

    return _DIRECTIVE.sub(expand, markdown)
