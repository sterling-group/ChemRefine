# Extending Qiskit components

Add a method or provider to the existing `qiskit` engine. Start with the
[operation and method reference](../engines/qiskit.md#built-in-components)
and the [Python API](../api/engines_qiskit.md).

## Extending the registries

The assembly layer uses separate molecular registries. Run
`chemrefine schema` to see their option schemas, requirements, provider
profiles and supported research domains.

```python
from chemrefine.engines.qiskit.registry import (
    ALGORITHMS,
    ANSATZE,
    ESTIMATORS,
    INITIAL_POINTS,
    INITIAL_STATES,
    MAPPERS,
    OPTIMIZERS,
    SAMPLERS,
)
```

Each registry entry pairs a strict Pydantic options model with a builder. Ansatz
entries also declare the artifacts they can provide, while algorithm entries
declare the artifacts they require. This is what produces a configuration error
for `adapt_vqe` plus `efficient_su2` before a calculation starts.

| Registry | Builder receives | Builder returns |
| --- | --- | --- |
| `MAPPERS` | `options`, transformed `problem` | Qiskit Nature mapper |
| `INITIAL_STATES` | `options`, `ElectronicStructureContext` | `QuantumCircuit` |
| `ANSATZE` | `options`, context, initial state | `AnsatzArtifacts(circuit=..., operator_pool=...)` |
| `ESTIMATORS` | `options`, top-level `device`, `cores` | `EstimatorResource` containing a V2 estimator |
| `SAMPLERS` | `options`, top-level `device`, `cores` | `SamplerResource` containing a V2 sampler |
| `OPTIMIZERS` | `options`, plus declared circuit/sampler context for QNSPSA | Qiskit Algorithms optimizer |
| `INITIAL_POINTS` | `options`, ansatz artifacts | NumPy parameter vector |
| `ALGORITHMS` | `options`, context, assembled components | `AlgorithmArtifacts(solver=...)` |

For a fixed-circuit ansatz, register the options and a builder in the same module.

```python
from pydantic import BaseModel, ConfigDict, Field

from chemrefine.engines.qiskit.context import (
    AnsatzArtifacts,
    ElectronicStructureContext,
)
from chemrefine.engines.qiskit.registry import ANSATZE


class RealAmplitudesOptions(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    reps: int = Field(2, ge=1)
    entanglement: str = "reverse_linear"


@ANSATZE.register(
    "custom_real_amplitudes",
    RealAmplitudesOptions,
    capabilities=frozenset({"circuit"}),
)
def build_real_amplitudes(
    *,
    options: RealAmplitudesOptions,
    context: ElectronicStructureContext,
    initial_state: object,
) -> AnsatzArtifacts:
    from qiskit.circuit.library import RealAmplitudes

    circuit = RealAmplitudes(
        context.num_qubits,
        reps=options.reps,
        entanglement=options.entanglement,
        initial_state=initial_state,
        flatten=True,
    )
    return AnsatzArtifacts(circuit=circuit)
```

Select it with `ansatz: custom_real_amplitudes` for VQE. The existing
`real_amplitudes` name is already registered. Use a unique extension name.

!!! important "Registration must happen in both processes"

    ChemRefine validates Qiskit component names in the orchestrator and builds
    them in the backend worker. A component module must therefore be imported in
    both processes. Both discover public modules under `chemrefine.engines.qiskit.components`
    and `chemrefine.engines.qiskit.solvers`. Add an in-tree builder to its feature module and install the
    same source in the orchestrator and worker environments. A
    third-party module must arrange equivalent early imports in both processes;
    automatic entry-point discovery is not currently implemented. Importing a
    custom module only from `templates/step1.py` is too late for the
    orchestrator's pre-submission validation.

Estimator extensions should return `EstimatorResource`. Put provider session
cleanup in its `close` callback, and provide a compatible transpiler when the
backend accepts only transpiled/ISA circuits. Keep provider credentials in the
provider's normal authentication or environment mechanism, not in YAML.
When an estimator needs a separately installed provider, declare it on the
registry entry. This excerpt assumes your module defines `ProviderEstimatorOptions`.

```python
from chemrefine.engines.api import BackendRequirement
from chemrefine.engines.qiskit.context import EstimatorResource
from chemrefine.engines.qiskit.registry import ESTIMATORS


@ESTIMATORS.register(
    "provider_estimator",
    ProviderEstimatorOptions,
    backend_requirement=BackendRequirement(
        extra="qiskit-provider",
        import_name="provider_module",
    ),
)
def build_provider_estimator(*, options: ProviderEstimatorOptions) -> EstimatorResource: ...
```

Preflight selection, managed-environment discovery, and the worker interpreter
are derived from that declaration whenever the chosen algorithm consumes an
estimator.

## Add a report method

Place the options model, builder and output validator in a public module
under `chemrefine.engines.qiskit.experiments`. Both the orchestrator and
the worker discover these modules. Select a unique method name across the
molecular and report registries. The decorator declares the operation, output
kind and validation function. For example, a properties report could use
the following declaration with your own options, validator and builder.

```python
from chemrefine.engines.qiskit.experiments import register_experiment


@register_experiment(
    "custom_observable",
    ObservableOptions,
    operation="properties",
    kind="custom_observable",
    validator=validate_observable,
)
def measure_observable(*, options: ObservableOptions, **kwargs): ...
```

Declare each file input on the typed options model so the pipeline can
resolve it relative to the YAML and include its payload in the cache key.
Keep optional SDK imports inside the builder. Return
`ExperimentResult(kind, arrays, metadata)`. See the
[report API](../api/engines_qiskit.md#quantum-experiment-execution).

Existing extensions that use `EXPERIMENTS.register` directly must declare
the same operation and call `register_experiment_output(name, kind, validator)`
from `chemrefine.engines.qiskit.experiment_outputs` separately.
The validator receives a `QuantumBundle` and the
fully defaulted component options, raises `ValueError` on invalid content, and
must remain SDK-free and local. Import both registrations in the orchestrator
and worker. An undeclared output contract fails configuration preflight before
any builder or provider executes, and cannot bypass recovery checks. Contract
names use the same lowercase/hyphen normalization as component names. Compatible
omitted default fields in older lattice metadata are normalized before comparison,
so a valid archived product does not fail merely because the option model grew.

## Test the integration

- Confirm that `chemrefine schema` and `chemrefine validate` work without the
  optional provider installed. Try an incompatible operation and a bad option.
- Compare a small numerical case against an independent reference, with units
  and tolerances. Check which profile the selected components require.
- Verify that the worker writes its complete bundle and that removing a
  required payload prevents reuse. Exercise recovery without calling a provider.
