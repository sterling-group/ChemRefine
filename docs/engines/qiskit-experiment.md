# Qiskit reports and linked inputs

Choose `engine: qiskit` and one of `properties`, `dynamics`, `circuit_analysis`
or `resources`. Select a method with `options.algorithm`. Each job writes a
versioned JSON manifest and its numeric payload. Reports preserve incoming
coordinates, structure IDs and molecular energies. Only [single points](qiskit-sp.md)
replace the ranking energy in `steps.csv`.

## Options

See the [report options table](qiskit.md#report-options) for defaults.
Keep `on_failure: stop` and the scheduler header, even for local dispatch.
ChemRefine generates the worker, so omit `template`. Choose the input mode
according to the number of reports you want.

| Inputs | Jobs | Manifest relative to the step directory |
| --- | --- | --- |
| Explicit file, model or workload, with no `source` | One for the entire step | `experiment/artifact.json` |
| A compatible earlier result via `source` | One per surviving structure | `<structure_id>/experiment/artifact.json` |

A standalone calculation may use a circuit that has no relationship to the
pipeline's seed geometry. Even a path into another step's output directory
selects only that file. To use each survivor's own result, set `source`.

## Link a report to a structure

Use `source` at the same level as `algorithm`. The
[three-geometry tutorial](../tutorials/qiskit.md#follow-each-surviving-structure)
runs a solve, a measurement and a resource estimate.

| Selection | Input |
| --- | --- |
| `source: previous` | The immediately preceding step's result for this structure |
| `source: {step: solve}` | The earlier step named `solve`, even across intervening reports |
| `source: {step: 1}` | Step 1 by number |
| `source: {step: solve, root: 1}` | Electronic root 1 from a compatible multiroot solver. Roots start at zero. Omit `root` to use the producer's selected state. |

The link requests the necessary exports before the producer runs. Adding a
link to a completed workflow can change the producer's cache key. Review the
dry run before launching, especially when the provider charges per job.
Budget measurements per worker and multiply by the number of survivors.
In the tutorial, two linked measurements at 1,024 shots each use 2,048 shots.

Each report consumes a successful result for the **same structure ID**.
Filtering can change the order or remove structures. A different geometry,
charge, multiplicity, missing product or unmatched ID cannot supply the link.
A named link can cross other Qiskit reports and their filters. It cannot
cross a new molecular calculation or another engine. `previous` never searches
older steps for a usable file. A second `sample` filter acts on the
incoming molecular energies, even when the report contains other energies.

### What the link supplies

Omit the fields supplied by `source` from `algorithm.options`. Configuring
the same input twice is an error. Other scientific choices remain explicit.

| Consumer | Input supplied by the link | What you still choose |
| --- | --- | --- |
| `pauli_measurement`, `pauli_estimation` | `circuit_path` from the selected bound circuit | A Pauli map or `observable: hamiltonian`. Choose a sampler for measurement or the Runtime estimator for estimation. |
| `circuit_cutting` | `circuit_path` from the selected bound circuit | A compatible observable and cutting settings |
| `fermionic_shadows` | `circuit_path` from an unreduced Jordan–Wigner preparation | The ensemble, acquisition budget and applicable particle count |
| `rdm_reconstruction` | `rdm_bundle_path` from linked shadows with `max_order: 2` | Fitting controls and particle count. Energy regularization also needs matching integrals. |
| `spacetime_postselection` | `preparation_path` from a bound preparation | An explicit width-matched Clifford payload in `circuit_path`, checks and noisy Aer sampler |
| `variational_dynamics` | `circuit_path`, `initial_parameters` and `observable` from a fixed VQE checkpoint | Dynamics controls, estimator and optional additional `observables` |
| `double_factorized_evolution`, `factorized_resources` | `integral_bundle_path` from real shared active-space integrals | Evolution times or resource assumptions. THC requires separate factors. |
| `pauli_resources` | `hamiltonian` from a bound circuit's active Pauli Hamiltonian | Error budget, squared overlap assumption and optional oracle costs |

Bound circuits are available from `vqe`, `adapt_vqe`, `tetris_adapt`,
`ceo_adapt` and `vqd`. A determinant state from a sampled solver cannot fill
a circuit input. [Variational dynamics](qiskit-dynamics.md#evolve-each-vqe-solution)
needs the original parameterized circuit, which only fixed VQE exports.
Integral and RDM inputs do not accept a root override. Double-factorized evolution starts
from orbital occupations. Keep the lattice model for `lattice_dynamics` and
the workload for `surface_code_resources` explicit. These run once.

## Choose an experiment

The following methods produce reports. The default backend can change
when you select a different estimator or sampler.

| Experiment | Product and guide | Managed backend with default components |
| --- | --- | --- |
| `lattice_dynamics` | Ideal lattice states, occupations and energies; [local encodings](qiskit-encodings.md). | `qiskit-fermionic` |
| `pauli_measurement` | Grouped expectations, covariance and physical counts, described below. | `qiskit` |
| `pauli_estimation` | [Term estimates](#estimate-pauli-terms-with-runtime), optional TREX, ZNE and Z verification. | `qiskit-runtime` |
| `fermionic_shadows` | Randomized measurements and complex RDMs; [fermionic shadows](qiskit-shadows.md). | `qiskit-fermionic` |
| `rdm_reconstruction` | Raw and constrained fitted RDMs; [RDM reconstruction](qiskit-rdm-reconstruction.md). | `qiskit-rdm` |
| `spacetime_postselection` | Noisy joint counts and accepted diagonal observables; [Pauli checks](qiskit-spacetime.md). | `qiskit-aer`; explicit noisy sampler required |
| `double_factorized_evolution` | Molecular state trajectories and executable evolution circuits; [double factorization](qiskit-double-factorized.md). | `qiskit-fermionic` |
| `variational_dynamics` | Variational parameters, expectations and metric diagnostics; [variational dynamics](qiskit-dynamics.md). | `qiskit` |
| `circuit_cutting` | Physical subexperiment records and signed reconstruction; [circuit cutting](qiskit-cutting.md). | `qiskit-cutting` |
| `pauli_resources` | Analytical phase-estimation query bounds; [resource estimates](qiskit-resources.md). | `qiskit` |
| `factorized_resources` | DF/THC logical costs and optional Qualtran graph; [resource estimates](qiskit-resources.md). | `qiskit-resources` on Python 3.12 |
| `surface_code_resources` | Physical costs under supplied machine assumptions; [resource estimates](qiskit-resources.md). | `qiskit` |

Lattice, double-factorized evolution, RDM reconstruction, Runtime estimation
and resource reports require `device: cpu`. Sampler measurement, shadows, spacetime, variational dynamics and
cutting support CUDA when their selected sampler or estimator supports it.
Selecting providers from different stacks may require the combined
`qiskit-toolkit` backend; see [installation](installing.md#qiskit-nature).

## Circuit and integral inputs

Circuit-based experiments accept either one circuit in a raw QPY file or a
portable `bound_circuit` JSON descriptor with its referenced NPZ payload. The
latter can be produced by a molecular run with `circuit_export: {}` and consumed
directly through `circuit_path`. Keep its mapper, orbital ordering and selected
root consistent with the supplied observable. A checkpoint's saved Hamiltonian
does not automatically fill the experiment's required `observable` field.

A bound checkpoint is suitable for measurement, shadows and cutting, and can
serve as spacetime preparation. A spacetime payload must additionally satisfy
the Clifford restrictions. Standalone variational dynamics requires a
parameterized QPY circuit or a parameterized checkpoint. A fully bound
preparation has no free parameters.

Relative file paths resolve beside the YAML file. Descriptor and referenced
payload bytes enter cache identity, so copy both files when moving a checkpoint.
Integral-consuming experiments similarly accept the portable
[`electronic_structure` bundle](qiskit-checkpoints.md#save-the-original-integral-input).

## Lattice trajectories

The `lattice_dynamics` component accepts a `model`, `occupied_modes`, `times`, and
`dynamics`. The model and integrator use the same contracts as the
[Python lattice API](qiskit-sp.md#fermionic-lattice-dynamics). Each time evolves the
same reference independently; the result includes time, statevector, occupation
and energy arrays. Energy uses the model's supplied units, and time uses their
inverse with hbar equal to one.

This complete example uses the `qiskit-fermionic` backend.

```yaml
--8<-- "examples/tutorials/qiskit_experiment/input.yaml"
```

## Grouped Pauli measurement

For a linked `pauli_measurement`, set `observable: hamiltonian` under
`algorithm.options` to measure the source circuit's active Hamiltonian.
The report adds the saved energy offsets once to obtain `total_energy_hartree`.
The measurement preserves the incoming ranking energy. The
[H₂ benchmark](qiskit-hardware.md) shows where to read each value and
how to count pilot and production jobs before execution.

`pauli_measurement` accepts a `circuit_path` containing one bound, unmeasured
circuit in QPY or a portable circuit bundle, a real-coefficient `observable`
mapping Pauli labels to weights, and a
`sampler` component. File paths resolve relative to the configuration file; input
bytes participate in cache identity. `max_circuit_bytes` defaults to 33554432.
Declared bundle inputs also include their referenced NPZ payloads in cache identity.
Typed file declarations may occur inside nested models, lists or dictionaries;
format selection follows the selected experiment and selected union branch. A
same-named field in another registered component does not change the input parser.

For `operation: properties`, use this `options` fragment.

```yaml
algorithm:
  name: pauli_measurement
  options:
    circuit_path: bell.qpy
    observable: {XX: 1.0, YY: 1.0, ZZ: 1.0}
    sampler: statevector
    measurement: {grouping: commuting, shots: 4096, pilot_shots: 64, seed: 7}
```

`measurement.grouping` selects `none`, qubit-wise commuting `qwc` (the default),
or general `commuting`. General groups use signed Clifford diagonalization;
the reported rotation cost includes those entangling gates. `shots` defaults to
4096 and includes independent pilot shots (default 64 per group). Pilots estimate
variances for allocation and are excluded from the final mean. Every production
group receives at least two shots. An all-constant pilot across all groups gives
an even split. Otherwise each group's allocation weight is its observed standard
deviation with a floor of `sum(abs(coefficients)) / sqrt(pilot_shots)`. This
protects groups where a short pilot misses a rare outcome. It can also spend
more shots on a genuinely constant group. The floor affects allocation only.
Uncertainty uses the full covariance of terms
measured together, not a sum of independent-term errors. It is an empirical
standard error, not a guaranteed confidence interval.

`seed` defaults to zero and splits local pilot/production random streams.
`max_terms` defaults to 4096; `max_memory_mb` defaults to 512 and guards estimated
count, covariance and supported simulator storage, not an OS reservation. Constants
alone require zero shots. Ideal statevector sampling and noisy Aer sampling retain
their existing sampler meanings. CUDA requires an Aer-capable worker and sampler.

Reports retain physical integer counts in NPZ separately from expectations. Packed
bitstrings use Qiskit display order, big-endian packing and trailing zero padding;
`num_qubits` identifies meaningful bits. Per-group covariance arrays, coefficients,
signed Z images and shot allocations make uncertainty reconstruction reproducible.
Measurement format version 2 also retains each rotation's signed binary Clifford
tableau in NPZ. Its rows are the images of `X0,...,Xn-1,Z0,...,Zn-1` under
`C P C†`; columns hold X bits, Z bits and a negative-sign bit, with qubit zero
first. Local recovery verifies binary entries, symplectic relations and each
configured Pauli's signed Z image. Different valid diagonalizing Cliffords are
accepted. This certificate establishes algebraic consistency, not proof that a
provider physically executed the recorded rotation.

Completion, cache consumption and cache rebuilding independently reconstruct
group means, sample covariance, the identity contribution and total standard
error from production counts. Pilots never enter those statistical denominators.
They also check configured coefficients, grouping, bit order and shot budgets.
Reconstruction uses one outcome vector at a time and respects `max_memory_mb`,
including retained arrays and its covariance workspace. Floating comparisons allow
`1e-10` relative and `1e-12` absolute rounding error. Reports predating version 2
must be regenerated: `CACHE_ONLY` reports an unusable cache, `RESUME` may execute
again, and `rebuild-cache` only validates local outputs without submitting jobs.
The same implementation is available as `measure_observable` in the public Python
API. The complete `measurement.yaml` example includes a small QPY input.

## Estimate Pauli terms with Runtime

`pauli_estimation` evaluates a bound preparation through the IBM Runtime
executor estimator. Use it to compare [noise corrections](qiskit-runtime.md#compare-estimator-corrections)
on a fixed state. For physical shot counts, grouped covariance or adaptive
shot allocation, use [`pauli_measurement`](#grouped-pauli-measurement).

For a standalone calculation, supply `circuit_path` and an explicit
real-coefficient Pauli map with at least one nonzero, nonidentity term.
For example, `examples/tutorials/qiskit_experiment/estimation.yaml` measures
`XX`, `YY` and `ZZ` on the supplied Bell circuit with the local `FakeManilaV2`
simulator. Preview the 3,072 nominal shots from the checkout root.

```bash
chemrefine qiskit estimate examples/tutorials/qiskit_experiment/estimation.yaml
```

For a linked calculation, supply `source`
and either that map or `observable: hamiltonian`. The latter uses the
saved operator and restores its energy offsets. Specify
`estimator.name: ibm_runtime`, `implementation: executor` and an explicit
`default_shots` in the estimator options. The local simulator requires no
account. The following step assumes the two-qubit VQE preparation from
the [H₂ benchmark](qiskit-hardware.md#run-the-mitigated-estimator).

```yaml
step: 4
name: noisy
engine: qiskit
operation: properties
options:
  source: {step: vqe}
  algorithm:
    name: pauli_estimation
    options:
      observable: hamiltonian
      z_verification: {pauli: ZZ, sector: -1}
      estimator:
        name: ibm_runtime
        options:
          implementation: executor
          fake_backend: FakeManilaV2
          initial_layout: [3, 4]
          seed_transpiler: 7
          seed_simulator: 1001
          default_shots: 1152
          resilience_level: 0
          trex: true
          twirling: {enable_gates: false, num_randomizations: 32, shots_per_randomization: 36}
          zne: {enable: true, amplifier: gate_folding, noise_factors: [1, 3, 5], extrapolator: [linear]}
          max_jobs: 1
          max_pubs_per_job: 1
          max_parameter_sets: 1
          max_nominal_shots: 4608
```

### Verify the diagonal terms

Only enable `z_verification` when the ideal state belongs to a known sector
and the observable has a nonconstant diagonal term.
The `pauli` string must consist of `I` and `Z`, contain at least one `Z`,
match the logical register width and commute with every observable term.
The `sector` is +1 or −1. Before acquisition, ChemRefine checks the
specified eigenvalue on an ideal local statevector to an absolute tolerance
of 10⁻⁸. This check supports up to 20 logical qubits. To skip verification,
omit `z_verification` or set it to `null`.

For the benchmark, the mapped ground state has `ZZ = −1`. For a diagonal
term such as `IZ`, ChemRefine uses
`(⟨IZ⟩ − ⟨ZI⟩) / (1 − ⟨ZZ⟩)` because `IZ · ZZ = ZI`. The estimator
requests any missing symmetry and product moments. **Terms containing X
or Y keep their original estimates.** In particular, `XX` is unchanged.
This checks only the diagonal contribution, and errors within the selected
sector can pass undetected.

With TREX or ZNE, the check uses the corrected moments. The resulting
`sector_weight` can exceed one and has no direct interpretation as a
fraction of accepted shots. A small weight amplifies uncertainty.
ChemRefine refuses a weight at or below 10⁻⁸. Compare
`unverified_expectation` and `expectation` to see the change from this
check. A linked Hamiltonian also reports the two total energies in hartree.

## Fermionic shadow datasets

The experimental `fermionic_shadows` component acquires either fixed-N complex
orbital Haar shadows or signed Majorana-Clifford shadows. It retains settings,
physical counts, complex RDMs and uncertainty clustered by randomized setting.
See [fermionic shadows](qiskit-shadows.md) for the distinct channel domains,
controls and runnable examples.

## Double-factorized molecular trajectories

The experimental `double_factorized_evolution` component reads a portable
integral bundle, builds executable ffsim circuits and evolves the declared
occupied orbitals. Its [domain and accuracy controls](qiskit-double-factorized.md)
distinguish integral truncation, product-formula order, Givens synthesis and
constant phases. Complex shared hopping and open-shell references are supported;
released-provider restrictions on two-body integrals are validated explicitly.

## Outputs and recovery

Each job publishes `experiment/artifact.json` and its named NPZ payload.
Linked reports also record the source under `metadata.source`. The manifest
records the schema version, content digest, array shapes and dtypes, units,
model and resolved options. Its NPZ payload name is relative, so a complete
bundle can be relocated. Numeric payloads never require pickle.

Scratch cleanup preserves JSON, NPZ, QPY, checkpoint directories, and provider-job
records. A manifest is published only after its payload has been written.
Missing or corrupt payloads invalidate the output. Completion, cache reuse and
`rebuild-cache` also validate the selected experiment's scientific product: its
kind, required arrays, dimensions, numerical storage types and critical metadata.
An unrelated or empty integrity-valid bundle cannot satisfy a trajectory or
measurement step. Resource reports legitimately have no arrays, but must retain
their typed cost report and assumptions.

`max_output_bytes` is enforced when publishing every bundle. Lattice, shadows,
double-factorized evolution, reconstruction, spacetime and cutting also check a
prospective payload bound before their main numerical solve or acquisition.
Pauli measurement and variational dynamics currently enforce this output limit
after their provider work; use their separate measurement/dynamics workload
limits to bound execution. An output-capacity error can therefore occur after
those two calculations have finished.

These are complete-result artifacts. Recovery reuses a validated finished
product or reruns the experiment; it does not continue a partially collected
dataset or an interrupted integration from an intermediate array. Provider job
retrieval is a separate, explicit [recovery mechanism](qiskit-recovery.md).
Lattice and variational trajectory bundles retain numerical results without
automatically retaining their input/evolution circuits. Preserve the original
QPY inputs, YAML, integral bundles and dependency versions alongside the output
for reproducible replay.

| Experiment | Required product checks |
| --- | --- |
| `lattice_dynamics` | Selected time grid, encoded state dimension, mode occupations, energies, model, integrator and units. |
| `variational_dynamics` | Time and parameter grids, observable columns, parameter ordering and five diagnostic columns per actual Euler/RK4 derivative evaluation. |
| `double_factorized_evolution` | Compatible factors, orbitals, states, occupations and reference populations; retained QPY header and circuit count. |
| `pauli_measurement` | Complete observable groups, covariance dimensions, packed physical counts and pilot/production shot accounting. |
| `pauli_estimation` | Requested Pauli moments and term uncertainties, estimator shot accounting and any diagonal symmetry correction. |
| `fermionic_shadows` | Ensemble-specific setting dimensions, RDM order, setting clusters, uncertainty arrays and physical shot intervals. |
| `rdm_reconstruction` | Matching raw/fitted RDM dimensions, selected constraints and loss, accepted solver verdict and explicit representability limitations. |
| `spacetime_postselection` | Check registers and identities, circuit header, joint/accepted/rejected physical counts and acceptance accounting. |
| `circuit_cutting` | Observable and signed QPD coefficients, circuit count and every referenced physical measurement register. |
| `pauli_resources` | Analytical query-report discriminator, system width, budget, normalization and query counts. |
| `factorized_resources` | Selected factorization method, provider/version, normalization and positive logical/Toffoli costs. |
| `surface_code_resources` | Physical-report discriminator, matching explicit machine assumptions, physical qubits, runtime and failure bound. |

These checks run without quantum SDKs or provider calls and do not reopen mutable
input circuits or integrals. They establish the stored product's structural and
reporting contract; they do not reproduce the calculation or certify scientific
accuracy.
`CACHE_ONLY` reports unusable output without submission; `RESUME` may recompute.
Keep the complete bundle when copying results elsewhere.

Retained QPY uses the same SDK-free structural validator as molecular circuit
exports. It accepts [published QPY format versions](https://quantum.cloud.ibm.com/docs/en/api/qiskit/qpy)
10–17 and checks complete file/type
headers, circuit counts, declared section lengths, register indices and available
circuit dimensions. Formats 16–17 additionally expose a circuit offset table;
every indexed circuit prefix is checked. Earlier multi-circuit formats expose only
the first prefix without decoding variable-length instructions, so later circuits
receive a total-size lower bound. The symbolic-encoding byte is meaningful only
in formats 10–12. These checks reject header-only stubs and unknown versions;
they do not decode instruction parameters or custom operations. Worker-side
QPY decoding remains necessary before executing a circuit.
Double-factorized and spacetime artifacts also require their known quantum widths
and zero classical bits: these saved evolution/check circuits precede measurement
and hardware layout expansion. Cutting subcircuits may have different widths.

For Python callers, `run_experiment(options, output_path)` executes the same
registry builder and `read_bundle(output_path)` returns validated, read-only
arrays. See [the Python API](../api/engines_qiskit.md#quantum-experiment-execution)
for local execution and [component registration](../developer/qiskit-components.md#add-a-report-method)
to extend the available methods.

For a new experiment, put its option model, numerical runner, and output
validator in a public module under `chemrefine.engines.qiskit.experiments`. Both
the controller and worker discover these modules. Decorate the builder with
`@register_experiment(name, Options, kind=..., validator=..., operation=...)` from that package.
It returns `ExperimentResult(kind, arrays, metadata)`. Import optional providers
inside the runner so configuration validation and recovery work on a controller
with the base ChemRefine installation.

The validator receives a `QuantumBundle` and fully defaulted component options.
It checks the saved product locally and raises `ValueError` for malformed content.
`read_bundle` checks generic integrity. Python callers can also invoke
`validate_experiment_output(name, bundle, resolved_component_options)` from
`chemrefine.engines.qiskit.experiment_outputs` for the scientific checks.

Existing extensions can still declare the builder through `EXPERIMENTS.register`
and call `register_experiment_output(name, kind, validator)` separately. Both
registrations must run in the controller and worker. Preflight checks for a
declared output contract before execution. Older lattice products with omitted
default fields continue to use those defaults during recovery.
