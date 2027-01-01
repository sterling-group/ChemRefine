**Qiskit** uses the `qiskit` engine for every operation. Choose `operation` and the matching
`options.algorithm` from the schema's operation profiles. Only `sp` needs a Python
template and sets the per-structure energy in hartree. Choose solver components
from the engine's `component_catalog`. There are no gradients, frequencies or NMS.
`properties`, `dynamics`, `circuit_analysis` and `resources` generate workers and
preserve incoming energies. Keep the scheduler header and `on_failure: stop`.
With explicit inputs a report runs once. For a method supporting links, use
`options.source: previous` or `options.source: {step: solve}` to consume that
step's result for each survivor. Omit the input supplied by the link and keep
other required settings under `options.algorithm.options`. Check planned exports,
job counts and any remote budget before running.

**IBM hardware** is disabled for new submissions by default. Start with
`examples/tutorials/qiskit_hardware/input.yaml` for a local H₂ comparison.
For the local Runtime estimator, use `mitigated.yaml` in the same directory.
The `pauli_estimation` properties method accepts `z_verification` beside
`estimator` and `trex` and `zne` under `estimator.options`. Check nominal
and expanded shot counts separately. Verify the known logical Z symmetry
before borrowing the H₂ example for another molecule.
`chemrefine qiskit report CONFIG` reads benchmark results from disk.
`chemrefine qiskit estimate CONFIG` estimates a fresh pass offline. Repeat
it after the local solve to count linked Hamiltonian measurements.
`chemrefine qiskit devices --fake-backend FakeManilaV2` stays offline.
An explicit `--account-name` on `devices` or `estimate` queries IBM read-only.
Never request tokens in chat or put them in YAML. Review the exact backend,
available resource units and estimated work with the user. The agent cannot
authorize a hardware run. The user can review the saved workflow in the local
GUI for a one-time Open Plan launch or give a separate CLI grant of
`--allow-hardware BACKEND` for that invocation.
Inspect provider journals before any retry.
