# Qiskit engine

One registered engine handles [molecular calculations](../engines/qiskit-sp.md)
and [reports](../engines/qiskit-experiment.md). The orchestrator can enumerate
methods and validate configurations without importing optional SDKs.
See the [operation reference](../engines/qiskit.md) for YAML and
[support status](../engines/qiskit-status.md) for numerical limitations.

## Pipeline engine

Use `get_engine("qiskit")` from `chemrefine.engines.api` for discovery and
`get_step_engine(step)` with a `StepConfig` for the selected operation's
execution contract. The pipeline plans linked exports across the complete
configuration. Run it through `chemrefine.pipeline.run` for scheduling,
filtering, cache validation and recovery.

- `sp` renders one Python job per structure.
- Reports generate a worker. Standalone reports run once per step and
  linked reports run once per surviving structure.

::: chemrefine.engines.qiskit.engine.QiskitEngine

## Preparing molecular problems

`ElectronicStructureData` describes caller-supplied molecular-orbital integrals.
`prepare_problem` applies the requested reductions without running a chemistry
driver. `prepare_pyscf_problem` constructs the integrals from a geometry instead.
Mapping is a separate operation, so native fermionic solvers can consume the
prepared problem without constructing a Pauli Hamiltonian.

See [Quantum data handoffs](../engines/qiskit-handoffs.md) for tensor conventions,
orbital ordering, geometry identity, and energy offsets.

::: chemrefine.engines.qiskit.integrals
    options:
      members: [MolecularMetadata, ElectronicStructureData]

::: chemrefine.engines.qiskit.problem
    options:
      members: [PreparedProblem, prepare_problem, prepare_pyscf_problem]

::: chemrefine.engines.qiskit.components.mappers.map_problem

## Solving and results

The public convenience imports live in `chemrefine.engines.qiskit.api`.
`solve_exact`, `run_vqe`, and `run_adapt_vqe` select their named algorithm;
`run_problem` accepts the full registered algorithm graph. `run_job` is the thin
geometry-driven entry point used by molecular templates.

Callback records are evaluation records whose objective excludes nuclear and
inactive-space constants. `QiskitRunResult.energy_hartree` restores the available
offsets. `success` records a finite returned result, while `converged` records the
solver's stopping criterion. Neither is a guarantee of chemical accuracy.

::: chemrefine.engines.qiskit.api
    options:
      members: [solve_exact, run_vqe, run_adapt_vqe]

::: chemrefine.engines.qiskit.workflow
    options:
      members: [validate_options, run_problem, run_job]

::: chemrefine.engines.qiskit.result
    options:
      members: [CircuitMetrics, QiskitRunResult]

## Typed configuration

Component names and their nested options are validated before submission. The
models accept named-component shorthand and keep scientific choices in the
configuration rather than in the Python template. Component-specific schemas
come from the registries; inspect the current catalog with `chemrefine schema`.

::: chemrefine.engines.qiskit.options
    options:
      members: [ComponentSelection, ActiveSpaceOptions, IntegralSourceOptions, CircuitExportOptions, QiskitOptions]

For other operations, `ReportOptions` models the public YAML with
`algorithm` and optional `source`. The local Python worker accepts the
resolved inputs described [below](#quantum-experiment-execution).

::: chemrefine.engines.qiskit.experiment
    options:
      members: [ReportOptions, Source]

## Where to find an implementation

| Change | Source inside `chemrefine.engines.qiskit` |
| --- | --- |
| Run a molecular step or solve a prepared problem | `engine.py` adapts the pipeline step. `workflow.py` prepares and dispatches the calculation. |
| Add a fixed ansatz, mapper, optimizer, estimator, or sampler | `components/` holds the registered builders. A new fixed ansatz can live beside the existing classes in `components/ansatze.py`. |
| Change a molecular method | `solvers/` holds the method implementations. Start in `ground_state.py` for exact, VQE, or standard ADAPT, `sqd.py` for SQD, or `spectra.py` for VQD and qEOM. |
| Add an experiment | `experiments/` holds the named experiments, their options, and their scientific output checks. `experiment.py` schedules the worker. |
| Read a circuit or inspect a saved product | `artifacts/circuit_io.py` reads QPY and bound preparations. `artifacts/bundles.py` handles the shared descriptor and numerical payload. |

The public Python interface is `chemrefine.engines.qiskit.api`. Earlier import paths are registered in `_compat.py`, including paths used by saved Python pickles. Use the locations above for new imports, type checking, and editor navigation. A new feature only needs an entry in `_compat.py` if it takes over a historical import path.

## Component registries and contracts

The eight molecular registries share `ComponentRegistry`. Builders import
optional SDKs lazily; registrations must run in both the orchestrator and worker.
Names, capabilities, transitive resource requirements, provider environments,
execution mode, and research domains are declared together. See
[Extending the registries](../developer/qiskit-components.md#extending-the-registries) for an
extension recipe.

| Registry | Builder product |
| --- | --- |
| `MAPPERS` | Qiskit Nature mapper |
| `INITIAL_STATES` | Reference circuit |
| `ANSATZE` | `AnsatzArtifacts`, containing a fixed circuit and/or adaptive operator pool |
| `ESTIMATORS` | `EstimatorResource`, including provider cleanup and optional compilation |
| `SAMPLERS` | `SamplerResource`, including provider cleanup and optional compilation |
| `OPTIMIZERS` | Classical optimizer |
| `INITIAL_POINTS` | Parameter vector |
| `ALGORITHMS` | `AlgorithmArtifacts` for Nature execution, or `NativeOutcome` for native execution |

`REGISTRIES` maps category names to those objects.
`consumed_component_categories` follows the selected components' transitive
requirements. It determines which execution resources and optional environments
the chosen algorithm actually consumes.

::: chemrefine.engines.qiskit.registry
    options:
      members: [NoComponentOptions, ComponentSpec, ComponentRegistry, consumed_component_categories, validate_component_graph]

::: chemrefine.engines.qiskit.context
    options:
      members: [ElectronicStructureContext, AnsatzArtifacts, SolverComponents, AlgorithmArtifacts, EstimatorResource, SamplerResource, NativeSolveRequest, NativeOutcome]

`BACKEND_PROFILES` declares installable environments and their included provider
extras. It resolves a consumed provider graph to one compatible environment;
it does not merge or install existing environments.

::: chemrefine.engines.qiskit.backend
    options:
      members: [BackendProfile, BackendProfileRegistry]

::: chemrefine.engines.qiskit.context.OperatorPool

## Checkpoints and native bundles

Integral, determinant-state, tensor-factor, and bound-circuit checkpoints have
versioned JSON descriptors and hashed numerical payloads. Keep every descriptor
with the payload it names. Readers validate integrity and allocation limits;
plain result JSON excludes the in-memory states and circuits.

These artifacts preserve scientific inputs and selected outputs. They do not
serialize an optimizer's internal state or automatically resume provider jobs.
See [Reproducible quantum checkpoints](../engines/qiskit-checkpoints.md) for a
complete save, reload, solve, and energy-reconstruction workflow.

::: chemrefine.engines.qiskit.artifacts.bundles
    options:
      members: [ArrayDescription, BundleDescription, QuantumBundle, write_bundle, read_bundle, bundle_dependencies]

::: chemrefine.engines.qiskit.integrals.IntegralDescription

::: chemrefine.engines.qiskit.integrals.save_integrals

::: chemrefine.engines.qiskit.integrals.load_integrals

::: chemrefine.engines.qiskit.artifacts.state_io
    options:
      members: [StateDescription, save_states, load_states]

::: chemrefine.engines.qiskit.artifacts.circuit_io.CircuitDescription

::: chemrefine.engines.qiskit.artifacts.circuit_io
    options:
      members: [BoundCircuit, read_circuit, bound_circuit, save_circuit, load_circuit, validate_circuit_bundle]

## Determinant states and orbital optimization

These interfaces describe number-conserving fermionic states and projected
Hamiltonians, evaluate reduced density matrices, and rotate or optimize orbital
frames. See [Sampled quantum states](../engines/qiskit-states.md) and
[Quantum spectra](../engines/qiskit-spectra.md) for the solver workflows and
their supported domains.

::: chemrefine.engines.qiskit.solvers.determinants
    options:
      members: [FermionTerm, FermionicHamiltonian, ReducedDensityMatrices, DeterminantState, ProjectedEigensystem, projected_operator, projected_eigensystem]

::: chemrefine.engines.qiskit.solvers.orbitals
    options:
      members: [OrbitalOptimizationOptions, OrbitalOptimizationResult, rotate_hamiltonian, optimize_orbitals]

## Sampling, measurement, and providers

Sampling accepts an unmeasured circuit, binds any supplied parameter values, and
requires an explicit positive shot count. Returned physical counts must have the
logical register width and sum to the requested shots. Local statevector, Aer,
and Runtime executors have different precision and noise semantics; the
configured executor determines which are available. Remote Runtime hardware
execution requires external authentication and explicit provider settings; local
Runtime fake backends need no credentials. Its durable journal records submission
identity rather than an optimizer checkpoint.

Use one `SamplingSession` for multiple requests so provider budgets and retrieval
cursors cover the whole experiment. Seed-capable local samplers receive a fresh
child stream on each request; a fixed session seed and request order reproduce
those streams. Repeated calls to `sample_circuit` each open a new session and can
repeat the first stream when the component seed is fixed. Providers without local
seed controls manage their own randomness. The session is synchronous and must
not be shared across concurrent threads.

Real submissions require an explicit backend grant. See
[hardware authorization](../engines/qiskit-hardware.md#authorize-a-specific-qpu),
[IBM Runtime execution](../engines/qiskit-runtime.md) and
[Quantum provider recovery](../engines/qiskit-recovery.md) before submitting or
retrieving a remote job.

::: chemrefine.engines.qiskit.components.sampling
    options:
      members: [SampleBatch, SamplingSession, sample_circuit]

::: chemrefine.engines.qiskit.experiments.measurement
    options:
      members: [MeasurementOptions, measurement_groups, measure_observable]

::: chemrefine.engines.qiskit.components.runtime_options
    options:
      members: [RuntimeEstimatorOptions, RuntimeSamplerOptions]

::: chemrefine.engines.qiskit.components.runtime.build_runtime_resource

::: chemrefine.engines.qiskit.components.journal
    options:
      members: [RequestSummary, JournalRecord, read_journal, RequestJournal]

## Inspecting a workflow

Use `estimate_work` to review planned jobs, circuits and shots. Once the
[H₂ benchmark](../engines/qiskit-hardware.md) has run, `benchmark_report`
reads the saved results. Neither function submits work. For device discovery,
choose a local fake backend or explicitly request an IBM account lookup.

::: chemrefine.engines.qiskit.estimates.estimate_work

::: chemrefine.engines.qiskit.benchmark.benchmark_report

::: chemrefine.engines.qiskit.hardware.list_devices

## Quantum experiment execution

`EXPERIMENTS` is the experiment component registry. `run_experiment` validates
the selected workflow, executes its builder, and publishes an artifact bundle.
An experiment extension also registers an output contract so local parsing and
recovery validate its scientific product without executing SDK code.

The standalone Python API keeps the `experiment` key of
`QiskitExperimentOptions`. The pipeline translates `options.algorithm`
to that key after resolving each linked input. To run a local calculation
without the former `QiskitExperimentEngine` class, supply all inputs directly.

```python
from pathlib import Path

from chemrefine.engines.qiskit.artifacts.bundles import read_bundle
from chemrefine.engines.qiskit.experiment import run_experiment

path = Path("pauli-report.json")
run_experiment(
    {
        "experiment": {
            "name": "pauli_resources",
            "options": {
                "hamiltonian": {"ZI": 0.8, "IZ": -0.4, "XX": 0.2},
                "budget": {"energy_error_hartree": 0.001},
            },
        }
    },
    path,
)
print(read_bundle(path).metadata["normalization_hartree"])  # 1.4
```

See [report inputs and outputs](../engines/qiskit-experiment.md) for
method names, configuration and examples.

::: chemrefine.engines.qiskit.experiment
    options:
      members: [ExperimentResult, QiskitExperimentOptions, validate_experiment, run_experiment]

::: chemrefine.engines.qiskit.experiment_outputs
    options:
      members: [register_experiment, register_experiment_output, require_experiment_output, validate_experiment_output]

### Experiment option models

Each selection validates `experiment.options` (YAML `algorithm.options`) through its registered model.
These adapters declare file inputs and connect the reusable scientific options
below to scheduled experiment execution. Pauli and surface-code resource
experiments use `PauliResourceOptions` and `SurfaceCodeOptions` directly.

::: chemrefine.engines.qiskit.experiment_outputs.PauliCircuitInput

::: chemrefine.engines.qiskit.experiments.measurement.MeasurementExperimentOptions

::: chemrefine.engines.qiskit.experiments.estimation.EstimationExperimentOptions

::: chemrefine.engines.qiskit.experiments.estimation.ZVerification

::: chemrefine.engines.qiskit.experiments.dynamics.VariationalExperimentOptions

::: chemrefine.engines.qiskit.experiments.double_factorized.DoubleFactorizedExperimentOptions

::: chemrefine.engines.qiskit.experiments.shadows.ShadowExperimentOptions

::: chemrefine.engines.qiskit.experiments.rdm_reconstruction.RDMExperimentOptions

::: chemrefine.engines.qiskit.experiments.spacetime.SpacetimeExperimentOptions

::: chemrefine.engines.qiskit.experiments.cutting.CuttingExperimentOptions

::: chemrefine.engines.qiskit.experiments.factorized_resources.FactorizedResourceExperimentOptions

## Dynamics and local encodings

The following research interfaces build and simulate lattice, variational, and
double-factorized evolution, and construct or validate local fermionic encodings.
Their physical domains and allocation limits are described in
[Variational dynamics](../engines/qiskit-dynamics.md),
[Double-factorized evolution](../engines/qiskit-double-factorized.md), and
[Local fermionic encodings](../engines/qiskit-encodings.md). Reference-sector
reduction is documented in [Symmetry tapering](../engines/qiskit-tapering.md).

::: chemrefine.engines.qiskit.experiments.lattice
    options:
      members: [LatticeExperimentOptions, LatticeEdge, FermionicLatticeModel, LatticeIntegratorOptions, LatticeDynamicsOptions, LatticeCircuit, LatticeDynamicsResult, chain_lattice, square_lattice, build_lattice_dynamics, simulate_lattice_dynamics, lattice_encoding_qubits]

::: chemrefine.engines.qiskit.experiments.dynamics
    options:
      members: [VariationalDynamicsOptions, VariationalDynamicsResult, variational_dynamics]

::: chemrefine.engines.qiskit.experiments.double_factorized
    options:
      members: [DoubleFactorizedIntegratorOptions, DoubleFactorizedOptions, DoubleFactorizedEvolution, build_double_factorized_evolution, simulate_double_factorized_evolution]

::: chemrefine.engines.qiskit.components.encodings
    options:
      members: [LocalEncodingOptions, FermionicEncoding, build_local_encoding, validate_encoding]

::: chemrefine.engines.qiskit.experiments.flow
    options:
      members: [partition_flow_edges, vc_flow_diagonalizer, commuting_evolution]

::: chemrefine.engines.qiskit.components.tapering
    options:
      members: [Z2TaperingOptions, TaperingTransform, build_tapering_transform]

## Shadows, RDM reconstruction, and postselection

See [Fermionic shadows](../engines/qiskit-shadows.md),
[RDM reconstruction](../engines/qiskit-rdm-reconstruction.md), and
[Spacetime postselection](../engines/qiskit-spacetime.md) for estimator assumptions,
statistical uncertainty, reconstruction constraints, and acceptance diagnostics.

::: chemrefine.engines.qiskit.experiments.shadows
    options:
      members: [FermionicShadowOptions, ShadowSetting, ShadowResult, random_shadow_settings, shadow_circuit, orbital_shadow_snapshot, majorana_shadow_snapshot, rdm_expectation, estimate_fermionic_shadows, collect_fermionic_shadows]

::: chemrefine.engines.qiskit.experiments.rdm_reconstruction
    options:
      members: [RDMReconstructionOptions, RDMReconstructionResult, dqg_matrices, rdm_constraint_diagnostics, reconstruct_rdms]

::: chemrefine.engines.qiskit.experiments.spacetime
    options:
      members: [SpacetimeOptions, CheckedCircuit, SpacetimeResult, build_spacetime_circuit, collect_spacetime_counts, postselect_spacetime_counts]

## Circuit cutting and resource estimates

Cutting separates planning, sampling, and reconstruction. Resource estimators
produce model-dependent analytical estimates rather than device benchmarks or
hardware execution promises. See [Circuit cutting](../engines/qiskit-cutting.md)
and [Quantum resource estimates](../engines/qiskit-resources.md) for assumptions
and provider support.

::: chemrefine.engines.qiskit.experiments.cutting
    options:
      members: [CuttingOptions, WireCut, CuttingPlan, CuttingResult, plan_cutting, collect_cutting_samples, execute_cutting, reconstruct_cutting_records]

::: chemrefine.engines.qiskit.experiments.resources
    options:
      members: [QPEBudget, WalkOracleCost, PauliResourceOptions, qpe_queries, estimate_pauli_resources, MagicFactory, SurfaceCodeOptions, estimate_surface_code]

::: chemrefine.engines.qiskit.experiments.factorized_resources
    options:
      members: [FactorizedResourceOptions, THCFactors, save_thc_factors, load_thc_factors, estimate_factorized_resources]
