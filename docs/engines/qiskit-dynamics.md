# Variational quantum dynamics

The experimental `variational_dynamics` component evolves a parameterized circuit
using McLachlan's variational principle. `method: varqite` approximates normalized
imaginary-time evolution; `varqrte` approximates real-time Schrödinger evolution.
The Hamiltonian is a time-independent Hermitian Pauli sum. Complex hopping and
open-shell states are supported when the supplied circuit represents their sector.
A restricted circuit manifold can introduce physical approximation error.

The selected estimator evaluates the Hamiltonian, observables, LCU gradients and
phase-fixed geometric tensor. Derivative ancillas are added before compilation,
and each observable follows its circuit's actual layout. No separate derivative
simulator replaces the selected provider. Local CPU/GPU settings and granted cores
reach the same estimator resource, which closes on success and failure.

The [Qiskit Algorithms variational framework](https://qiskit-community.github.io/qiskit-algorithms/tutorials/11_VarQTE.html)
provides the measurement-based gradients and McLachlan equations. ChemRefine owns
the bounded Euler/RK4 integration and the explicitly regularized metric solve.

## YAML and Python

Use `engine: qiskit`, `operation: dynamics` and
`options.algorithm.name: variational_dynamics`. To evolve a fixed VQE
preparation, set `options.source` to its step. The link provides the
parameterized circuit, optimized parameters and active Pauli Hamiltonian.
Omit `circuit_path`, `initial_parameters` and `observable` in that case.
You can still supply additional `observables` and integration controls.

### Evolve each VQE solution

Keep step 1 of the [three-geometry example](../tutorials/qiskit.md#follow-each-surviving-structure).
Replace the remaining steps with this entry under `steps` and choose a fresh
`output_dir` to keep the runs separate.

```yaml
- step: 2
  engine: qiskit
  operation: dynamics
  options:
    source: previous
    algorithm:
      name: variational_dynamics
      options:
        observables: [{IIZZ: 1.0}]
        dynamics: {method: varqite, time: 0.1, steps: 2, integrator: rk4}
```

Each survivor gets a trajectory with times 0, 0.05 and 0.1 in units of
ħ/hartree. For structure `2`, the first column of `expectations` begins near
−1.857275 hartree. It contains the active Hamiltonian expectation, with nuclear
repulsion recorded separately in the source checkpoint. The second column
tracks the dimensionless `IIZZ` parity, which stays near −1.

### Evolve an independent circuit

For a standalone report, `circuit_path` names a parameterized QPY circuit or
parameterized circuit checkpoint. The path resolves from the configuration
directory and its contents participate in the cache key.
`max_circuit_bytes` bounds loading (default 32 MiB). `observable` is the Hamiltonian
mapping of Pauli labels to real coefficients; the optional `observables` sequence
contains additional operators. Label widths must match the circuit.

The parameterized QPY input must have no classical bits and at least one free
parameter. Portable molecular `bound_circuit` checkpoints contain a fully bound
preparation and therefore cannot seed this variational manifold directly. Keep
the original parameterized circuit and its parameter order for dynamics replay.
The standalone example uses the following `options` fragment.

```yaml
algorithm:
  name: variational_dynamics
  options:
    circuit_path: ry.qpy
    observable: {Z: 1.0}
    observables: [{X: 1.0}]
    initial_parameters: [1.5707963267948966]
    estimator: statevector
    dynamics:
      method: varqite
      time: 0.5
      steps: 8
      integrator: rk4
```

`initial_parameters` follows the QPY circuit's `circuit.parameters` ordering, which
is retained in the result. The public Python API is
`variational_dynamics(circuit, hamiltonian, initial_parameters, options=...,
estimator=..., observables=..., cores=..., device=...)` and returns immutable
NumPy arrays. The runnable example is
`examples/tutorials/qiskit_experiment/variational.yaml`.

## Accuracy and limits

| Dynamics option | Default | Meaning |
| --- | --- | --- |
| `method` | `varqite` | `varqite` or `varqrte` |
| `time`, `steps` | `1.0`, `100` | Positive final time and 1–10000 fixed integration intervals |
| `integrator` | `rk4` | `euler` or fourth-order `rk4`; compare refinements to assess error |
| `metric_cutoff` | `1e-10` | Absolute eigenvalue cutoff for the geometric tensor |
| `regularization` | `0.0` | Nonnegative ridge added only to retained eigenvalues; introduces bias |
| `numerical_tolerance` | `1e-7` | Finite, Hermitian and positive-semidefinite acceptance tolerance |
| `max_velocity` | `1e6` | Maximum parameter-velocity norm before failure |
| `max_parameters`, `max_pauli_terms` | `128`, `4096` | Circuit and observable size limits |
| `max_publications` | `100000` | Bound on broadcast estimator evaluations, including derivatives |
| `max_memory_mb` | `512` | Working-array and known dense-simulator estimate guard |

`max_memory_mb` does not request scheduler memory and is not an exact peak-memory
bound. `max_publications` does not bound provider mitigation/calibration overhead;
finite-shot precision, hardware provider options and their budgets must also be set.
The trajectory includes time zero. The first expectation column is always the
original Hamiltonian, including any supplied identity coefficient exactly once.
Additional observables follow in the supplied order. Energy coefficients determine
time units with hbar set to one; no molecular nuclear energy is inferred or added.

For IBM Runtime, allow room for gradient ancillas when choosing a layout.
An evaluation of the metric tensor or gradient may submit several requests.
For example, a single Euler step of VarQITE on a one-parameter RY circuit
with Hamiltonian Z used five Runtime jobs for six estimator publications,
including the initial and final observations. This count depends on the
ansatz and observables. Test the chosen settings on a fake backend first.
The executor's job-level precision metadata is forwarded to each publication
that lacks it. An explicit shot count can leave the precision field null.
When using the Python API, keep the complete dynamics call inside the
hardware authorization scope. SDK callbacks share the revocable permission
for that calculation, including when the SDK uses a background thread.

The artifact contains `times`, `parameters`, `expectations` and one
`metric_diagnostics` row per ODE evaluation. Diagnostic columns report retained
rank, extreme eigenvalues, solve residual and velocity norm. Truncated directions
can leave a nonzero residual; inspect it and perform convergence checks. Strongly
negative measured metric eigenvalues fail validation rather than silently becoming
a different metric. Shot noise propagates nonlinearly through integration; these
trajectories do not claim confidence intervals. Molecular `energy_hartree` records
are unchanged by this report.

There are `steps + 1` trajectory points and `steps` Euler or `4 * steps` RK4
diagnostic rows. The bundle does not copy the parameterized input QPY or retain
optimizer/provider state for a mid-trajectory restart. Preserve that input,
resolved options and estimator versions with the completed artifact. Cache
recovery reuses a finished trajectory or reruns from its configured initial
parameters.

The engine's `max_output_bytes` is currently checked when the finished bundle
is written, after estimator execution. A limit that is too small can reject
publication after the calculation has consumed its provider budget. Use the
dynamics workload limits above and size the output budget for the complete
trajectory before acquisition.
