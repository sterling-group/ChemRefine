# Engine Contract & Registry

The public face of the engine plugin subsystem: the `CalculationEngine` /
`NmsCapableEngine` / `ProvisionableEngine` Protocols, the `JobExecutable` provision
contract, the DTOs (`ParsedResult`, `NmsInputInfo`, `BackendRequirement`), and the
`ENGINES` registry. This is the only module the flat pipeline imports from `engines/`. The
reusable bases an engine is built from live in [Job & Script Engines](engines_job.md); see
[Adding an Engine](../developer/adding-an-engine.md) for the authoring recipe.

Use `get_engine(name)` for registry discovery. Once a `StepConfig` is available,
use `get_step_engine(step)` for its actual template, options and execution
capabilities. For instance, a [Qiskit step](engines_qiskit.md) can render
a molecular template, generate one standalone report or generate a report
per surviving structure. `plan_inputs(config)` requests the upstream exports
needed by linked steps before the pipeline computes cache identities.

::: chemrefine.engines.api
