"""Read-only inspection of completed steps for estimates and reports."""

from __future__ import annotations

from chemrefine import cache, filtering
from chemrefine.config import Config, StepConfig
from chemrefine.engines.api import ArtifactEngine, OutputValidating, get_step_engine
from chemrefine.errors import CacheError
from chemrefine.state import PipelineState, StepContext
from chemrefine.step import build_context, derive_step_key, with_row_inputs


def inspect_step(
    config: Config, step: StepConfig, parents: PipelineState
) -> tuple[StepContext, PipelineState | None]:
    """Read a planned step's current outputs without running, provisioning or writing.

    Pass the config returned by ``plan_inputs``, its step and the filtered parents.
    An unrun step returns no state. A recorded result is usable only with its
    original manifest, current dependency fingerprints and valid native products.
    """
    engine = get_step_engine(step)
    ctx = with_row_inputs(config, build_context(config, step, parents, engine))
    stored = cache.load(ctx.step_dir)
    manifest, provenance = cache.load_manifest_snapshot(ctx.step_dir)
    if stored is None and manifest is None:
        return ctx, None
    key = derive_step_key(ctx, step, engine)
    if (
        stored is None
        or manifest is None
        or not manifest.files
        or stored.step != step.step
        or stored.engine != step.engine
        or stored.operation != key.operation
        or stored.parent_ids != key.parent_ids
        or stored.fingerprint != key.fingerprint
        or provenance.fingerprint != key.fingerprint
        or cache.load_failure_records(ctx.step_dir)
    ):
        raise CacheError(f"step {step.step} has incomplete or stale cached results")
    if not isinstance(engine, ArtifactEngine) and (
        provenance.rows != key.manifest_rows()
        or tuple(sid for _, _, sid in manifest.files) != key.parent_ids
    ):
        raise CacheError(f"step {step.step} manifest does not match its input structures")
    if isinstance(engine, OutputValidating):
        engine.validate_outputs(manifest, ctx)
    return ctx, filtering.apply(stored.results, step.sample)
