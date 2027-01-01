"""Machine-readable descriptions of the config schema and the engine registry.

The one *produced* view of "what can a config say?". The Pydantic models in
:mod:`chemrefine.config` and each engine's declared options model are the source; this
module only assembles them into a JSON-serializable document, so nothing here is
hand-maintained and nothing can drift from what :func:`chemrefine.config.load_config`
actually validates with. Built for consumers that cannot import chemrefine: the
YAML-builder GUI renders its forms from :func:`schema_document`, an agent driving the
MCP server reads the same document before writing a config, and ``chemrefine schema`` /
``chemrefine engines --json`` print it.

Engine facts are read the way the pipeline reads them — capability Protocols detected
via ``isinstance`` (:class:`~chemrefine.engines.api.TemplateDriven`,
:class:`~chemrefine.engines.api.OptionsDeclaring`, …), never a parallel table — so a
drop-in engine package is described the moment it registers. An engine that declares no
options model is reported with ``options_schema: None`` rather than a schema it does not
honour: an engine configured through its template alone gets no invented form, which would
advertise fields the engine never reads.
"""

from __future__ import annotations

import dataclasses
from typing import Any

from chemrefine import __version__
from chemrefine.config import Config
from chemrefine.engines.api import (
    ENGINES,
    ArtifactEngine,
    CalculationEngine,
    ComponentCatalogDeclaring,
    ComponentCategory,
    ExecutablesDeclaring,
    NmsCapableEngine,
    OperationProfile,
    OperationsDeclaring,
    OptionsDeclaring,
    PreflightChecking,
    ProvisionableEngine,
    StepVariants,
    StreamingSubmit,
    TemplateChecking,
    TemplateDriven,
    get_engine,
)
from chemrefine.nms import NmsOptions


@dataclasses.dataclass(frozen=True)
class EngineDescriptor:
    """One registered engine, flattened for a consumer that cannot import it.

    Every field is derived from the engine class itself (ClassVars and capability
    Protocols), so the descriptor is exactly as current as the registry. ``capabilities``
    uses a small stable vocabulary — ``artifact`` / ``nms`` / ``provisionable`` /
    ``streaming`` — naming the Protocols the pipeline itself detects.
    """

    name: str
    """Registry key — the YAML ``engine:`` spelling."""
    template_driven: bool
    """Whether the engine reads a per-step template (``templates/stepN.<suffix>``)."""
    template_suffix: str | None
    """The template's extension without the dot; ``None`` for a template-free engine."""
    label: str | None
    """Human name used in the engine's own error messages; ``None`` when template-free."""
    options_schema: dict[str, Any] | None
    """JSON Schema of the engine's declared ``step.options`` model.

    ``None`` when the engine declares none (see
    :class:`~chemrefine.engines.api.OptionsDeclaring`) — the honest answer for an engine
    configured entirely through its template."""
    capabilities: tuple[str, ...]
    """Detected capability Protocols, sorted, from the stable vocabulary above."""
    backend_extras: tuple[str, ...]
    """Pip extras this engine's backends install from (``chemrefine backends install``)."""
    operations: tuple[str, ...]
    """The ``operation:`` vocabulary this engine interprets — empty for an engine that
    treats the field as a label (see
    :class:`~chemrefine.engines.api.OperationsDeclaring`); the GUI's dropdown offers
    exactly this."""
    preflight_refuses: str | None
    """What the engine refuses before a run starts, in its own words (see
    :class:`~chemrefine.engines.api.PreflightChecking` and
    :class:`~chemrefine.engines.api.TemplateChecking`); ``None`` for an engine with neither
    hook."""
    executable_keys: tuple[str, ...]
    """The ``executables:`` keys this engine reads (see
    :class:`~chemrefine.engines.api.ExecutablesDeclaring`) — empty for an engine that runs no
    external program; the GUI's executables row offers exactly these."""
    frequency_request: str | None
    """How the engine's input asks for the frequencies normal-mode sampling needs, as the
    refusal of an ``nms: true`` step without them quotes it (see
    :class:`~chemrefine.engines.api.NmsCapableEngine`); ``None`` for an engine that cannot
    sample."""

    operation_profiles: dict[str, OperationProfile] | None = None
    """Operation-specific overrides of the default template and option form."""

    component_catalog: dict[str, ComponentCategory] | None = None
    """Registered nested component choices, or ``None`` when the engine declares none."""


def _describe(name: str, engine: CalculationEngine) -> EngineDescriptor:
    """Flatten one engine instance into its descriptor — one ``isinstance`` per capability."""
    template_driven = False
    template_suffix: str | None = None
    label: str | None = None
    if isinstance(engine, TemplateDriven):
        template_driven = True
        template_suffix = engine.template_suffix
        label = engine.label
    capabilities: list[str] = []
    if isinstance(engine, ArtifactEngine):
        capabilities.append("artifact")
    if isinstance(engine, NmsCapableEngine):
        capabilities.append("nms")
    if isinstance(engine, ProvisionableEngine):
        capabilities.append("provisionable")
    if isinstance(engine, StreamingSubmit):
        capabilities.append("streaming")
    return EngineDescriptor(
        name=name,
        template_driven=template_driven,
        template_suffix=template_suffix,
        label=label,
        options_schema=(
            engine.options_cls.model_json_schema() if isinstance(engine, OptionsDeclaring) else None
        ),
        capabilities=tuple(capabilities),
        backend_extras=(
            tuple(sorted(engine.backend_extras()))
            if isinstance(engine, ProvisionableEngine)
            else ()
        ),
        operations=(
            tuple(sorted(engine.operations)) if isinstance(engine, OperationsDeclaring) else ()
        ),
        preflight_refuses=(
            engine.preflight_refuses
            if isinstance(engine, (PreflightChecking, TemplateChecking))
            else None
        ),
        executable_keys=(
            engine.executable_keys if isinstance(engine, ExecutablesDeclaring) else ()
        ),
        frequency_request=(
            engine.frequency_request if isinstance(engine, NmsCapableEngine) else None
        ),
        operation_profiles=engine.operation_profiles()
        if isinstance(engine, StepVariants)
        else None,
        component_catalog=(
            engine.component_catalog() if isinstance(engine, ComponentCatalogDeclaring) else None
        ),
    )


def describe_engines() -> tuple[EngineDescriptor, ...]:
    """A descriptor for every registered engine, sorted by name.

    Fresh instances via :func:`~chemrefine.engines.api.get_engine`, exactly as the
    orchestrator obtains them — so what this reports is what a run would use.
    """
    return tuple(_describe(name, get_engine(name)) for name in sorted(ENGINES))


def schema_document() -> dict[str, Any]:
    """The complete machine-readable schema document, JSON-serializable.

    Six parts: the package version (a consumer caches against it), the config schema
    (:class:`~chemrefine.config.Config` — steps, sampling and top-level keys, with the
    nested models under ``$defs``), the NMS knob schema
    (:class:`~chemrefine.nms.NmsOptions` — read from ``step.options`` by the NMS
    coordinator, not by any engine, so it is schema'd once here rather than merged into
    every engine's model), one :class:`EngineDescriptor` per registered engine, and the
    ``operation:`` vocabulary. That last one is deliberately *not* in the config schema
    — the model keeps the field a free string because engines interpret it themselves
    (an :class:`~chemrefine.engines.api.OperationInferring` one reads it off its input) —
    so the top-level list is the **union of
    every engine's declared vocabulary**, kept for flat-list consumers; the per-engine
    truth is each descriptor's ``operations``, which is what the GUI's dropdown reads. The
    sixth is the recovery-action vocabulary (:func:`chemrefine.recovery.describe_actions`)
    — what the GUI's Run panel renders and confirms from, and what an agent's
    ``start_run`` accepts — served so no page keeps a copy of it.
    """
    from chemrefine.recovery import describe_actions

    descriptors = describe_engines()
    return {
        "chemrefine_version": __version__,
        "config": Config.model_json_schema(),
        "nms": NmsOptions.model_json_schema(),
        "engines": {d.name: dataclasses.asdict(d) for d in descriptors},
        "operations": sorted({op for d in descriptors for op in d.operations}),
        "actions": describe_actions(),
    }
