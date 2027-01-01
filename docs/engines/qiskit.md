# Qiskit workflows

Use `engine: qiskit` for every quantum calculation. **`operation` chooses the
type of result. `options.algorithm` chooses the method.** Only a single point
updates the energy used to rank structures. A report can follow each surviving
structure or run once on an independent input.

## Choose a workflow

| What do you want to calculate? | Operation | Start here |
| --- | --- | --- |
| A molecular energy at fixed coordinates | `sp` | [Exact, VQE and ADAPT-VQE](qiskit-sp.md), [spectra](qiskit-spectra.md), [sampled states](qiskit-states.md) |
| An observable or reduced density matrix | `properties` | [Sampler counts](qiskit-experiment.md#grouped-pauli-measurement), [Runtime estimates](qiskit-experiment.md#estimate-pauli-terms-with-runtime), [shadows](qiskit-shadows.md), [RDM fitting](qiskit-rdm-reconstruction.md) |
| A state or observable over time | `dynamics` | [Lattice](qiskit-experiment.md#lattice-trajectories), [variational](qiskit-dynamics.md) or [double-factorized](qiskit-double-factorized.md) evolution |
| A reconstructed expectation or postselection statistics | `circuit_analysis` | [Circuit cutting](qiskit-cutting.md) or [spacetime checks](qiskit-spacetime.md) |
| Query, gate or physical resource costs | `resources` | [Estimation methods and assumptions](qiskit-resources.md) |

## Install and run the example

From a source checkout, run a small H₂ calculation locally. The example
uses stored molecular-orbital integrals and exact diagonalization.

```bash
python -m pip install -e '.[qiskit]'
cd examples/tutorials/qiskit_integrals
chemrefine validate input.yaml
chemrefine run input.yaml --dry-run
chemrefine run input.yaml
```

Look for approximately **−1.137306 hartree** in
`outputs_integral_source/steps.csv`. This is the total STO-3G energy of
H₂ at 0.735 Å. The [tutorial](../tutorials/qiskit.md) compares it with VQE,
then measures a Bell circuit and [follows two surviving geometries](../tutorials/qiskit.md#follow-each-surviving-structure).

For an isolated worker, install ChemRefine in the main environment and run
`chemrefine backends install qiskit`. A helper script run with `python`
still uses that shell's interpreter. See [provider installation](installing.md#qiskit-nature)
before choosing Aer, a fermionic method, IBM Runtime or a specialist backend.

To compare exact and sampled energies, follow the
[H₂ benchmark and IBM hardware guide](qiskit-hardware.md). It includes a
local noisy simulator and shows how to estimate jobs and shots before
authorizing an optional QPU measurement. The [local GUI](qiskit-hardware.md#use-the-local-gui)
can also connect a saved IBM account, check resource units, review a hardware
run and display quantum results alongside the structure table.

## Component selection syntax

An `sp` step can omit `operation` for compatibility. It defaults to `exact`
when you omit the algorithm. For every report, specify both fields. Use
`name` at step level for a custom label. An incompatible pair such as
`operation: dynamics` and `algorithm: vqe` fails validation.

Write a component as a short name or as a mapping with its own options.
This single-point step sets the estimator and optimizer alongside the algorithm.

```yaml
step: 1
engine: qiskit
operation: sp
options:
  algorithm: vqe
  estimator: {name: statevector, options: {default_precision: 0.0}}
  optimizer: {name: slsqp, options: {maxiter: 500}}
```

For a report the sampler or estimator belongs inside `algorithm.options`.
This second step measures the alpha-electron parity of each H₂ preparation
with four Jordan–Wigner qubits.

```yaml
step: 2
engine: qiskit
operation: properties
options:
  source: previous
  algorithm:
    name: pauli_measurement
    options:
      observable: {IIZZ: 1.0}
      sampler: {name: statevector, options: {seed: 7}}
```

Use [linked inputs](qiskit-experiment.md#link-a-report-to-a-structure) when
each structure needs its own data. For a single independent measurement,
omit `source` and give `algorithm.options.circuit_path` instead.

Choose `pauli_measurement` when you need shot counts and covariance. For
an IBM Runtime estimator with optional readout and gate-noise corrections,
choose `pauli_estimation`. Both support `observable: hamiltonian` with a
linked molecular circuit. The [mitigated H₂ example](qiskit-hardware.md#run-the-mitigated-estimator)
also shows how to verify a known Z symmetry on the diagonal terms.

## Built-in components

The table comes from the same operation profiles as `chemrefine schema`.
A method accepting `source` can also run with explicit inputs. Check the
[scientific limits](qiskit-status.md) before selecting a method. An
experimental component can complete without reaching chemical accuracy.

<!-- chemrefine:qiskit-methods -->

See the [single-point components](qiskit-sp.md#built-in-components) for
mappers, states, ansatz circuits, optimizers and providers. For the remaining
methods see [report inputs and outputs](qiskit-experiment.md).

## Single-point options

The molecular worker reads a Python template for each input structure.
The typed defaults below use `ComponentSelection(name='exact', options={})`
for the YAML shorthand `algorithm: exact`. Component names are lowercase
and accept hyphens in place of underscores.

| Key | Default | Meaning |
| --- | --- | --- |
| `basis` | `sto-3g` | PySCF orbital basis passed to `PySCFDriver`. |
| `integral_source` | `None` | Optional portable MO bundle with checked molecular identity; bypasses the PySCF geometry driver. |
| `circuit_export` | `None` | Save bound logical circuits. Set `max_bytes` to limit uncompressed QPY, Hamiltonian and parameter arrays per root. Linked consumers request required exports automatically. |
| `checkpoint_export` | `()` | Optional list of additional checkpoints. `integrals` saves real shared active orbitals, occupations and offsets. `parameterized_circuit` requires fixed `vqe` with `circuit_export`. Links request the needed checkpoint automatically. |
| `active_space` | `None` | Optional `{electrons, orbitals, active_orbitals}` reduction applied before mapper construction. `electrons` may be a total integer or `[n_alpha, n_beta]`; optional `active_orbitals` gives explicit zero-based input spatial-orbital indices. |
| `freeze_core` | `False` | Freeze the conventional doubly occupied atomic core before any explicit active-space reduction. Requires molecular element metadata. |
| `mapper` | `ComponentSelection(name='jordan_wigner', options={})` | Fermion-to-qubit mapping component. |
| `algorithm` | `ComponentSelection(name='exact', options={})` | Molecular solver, including ground-state, excited-state and sampled-subspace methods. |
| `ansatz` | `ComponentSelection(name='uccsd', options={})` | Fixed circuit and/or adaptive operator-pool provider. |
| `initial_state` | `ComponentSelection(name='hartree_fock', options={})` | Circuit prepended to a variational ansatz or used as ADAPT's starting state. |
| `estimator` | `ComponentSelection(name='statevector', options={})` | Qiskit V2 estimator implementation. |
| `sampler` | `ComponentSelection(name='statevector', options={})` | V2 sampler for SQD/SqDRIFT and the public circuit-sampling API. |
| `optimizer` | `ComponentSelection(name='slsqp', options={})` | Classical optimizer for VQE's parameters. |
| `initial_point` | `ComponentSelection(name='zeros', options={})` | Fixed-VQE parameter initialization. |
| `cores` | `1` | Requested per-structure CPU allocation, capped by the run's `max_cores`. Aer uses the granted allocation as its maximum parallel-thread count. |
| `device` | `cpu` | Shared engine option. Use `cuda` with a consumed GPU-capable Aer estimator or sampler in a Linux environment containing a compatible CUDA-enabled Aer build; it also makes ChemRefine request GPU resources. See the [verified installation recipe](installing.md#qiskit-nature). |
| `backend_python` | `None` | Explicit backend interpreter override. Normally let ChemRefine select a declared provider profile containing every dependency consumed by the resolved component graph. |

The Qiskit engine translates the older flat pair `active_electrons` /
`active_orbitals` into `active_space` for compatibility, including for direct
`QiskitOptions` and `run_job` callers. New configurations should use the
canonical nested form.

## Report options

All other operations generate the worker and need only the scheduler header.
Use `on_failure: stop`. A standalone job writes one report even for multiple
inputs. A linked job writes one per survivor. Neither changes coordinates or
the canonical molecular energy.

| Key | Default | Meaning |
| --- | --- | --- |
| `algorithm` | — required | A method matching the selected operation. Put method-specific fields in `algorithm.options`. |
| `source` | `None` | Use `previous` or `{step: solve}` for per-structure reports. A numeric step and an explicit zero-based root are also supported. |
| `cores` | `1` | Requested worker threads, capped by `max_cores`. |
| `device` | `cpu` | Choose `cuda` only with a compatible method, sampler or estimator and a GPU-capable worker. |
| `backend_python` | `None` | Explicit worker interpreter. Otherwise the selected components determine the managed backend. |
| `max_output_bytes` | `268435456` | Maximum uncompressed array bytes per output bundle. Separate workload limits apply before some methods start. |

## Migrate a development configuration

Existing single-point configurations keep their settings. For a step from
the earlier `qiskit-experiment` development version, change the engine to
`qiskit`, add the matching operation from the [method table](#built-in-components)
and rename `options.experiment` to `options.algorithm`. Keep the nested
method settings and file paths. Leave `source` unset to retain one report
per step. The old engine name has no alias.

If the old step used its implicit lattice default, write
`operation: dynamics` and `options: {algorithm: lattice_dynamics}`.
Changing the engine name alone can request a molecular calculation.
Move custom operation labels to `name` and check any paths referring
to directories that include the step name.

The engine, operation, exports and scientific options contribute to cache
identity. A migrated report or newly requested circuit can require
recomputation. **Resume may submit paid work.** Preserve earlier bundles
and inspect [provider job IDs](qiskit-recovery.md#local-inspection-and-explicit-retrieval)
before resuming a remote run. Use the [Python API](../api/engines_qiskit.md)
to read existing bundles or run a local calculation.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| A method is unavailable for this operation | Find its group in the table above and verify `algorithm.name` and the selected worker. |
| A linked input is missing | Check the [source step, state and allowed products](qiskit-experiment.md#link-a-report-to-a-structure). Preserve both JSON and NPZ files. |
| A provider rejected a device or a solver stopped early | Check [single-point diagnostics](qiskit-sp.md#troubleshooting) and [known limitations](qiskit-status.md#known-bugs-and-incomplete-behavior). |
| A job was interrupted | Inspect [provider recovery](qiskit-recovery.md) and the [checkpoint guide](qiskit-checkpoints.md) before rerunning. |

For extensions, see [register a component](../developer/qiskit-components.md).
