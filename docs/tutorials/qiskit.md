# Qiskit energies and measurements

Compare exact and variational energies for H₂, measure an independent Bell
circuit, then reuse a different circuit for each of two surviving geometries.
All examples here run on a local CPU and require no hardware account.

For setup and a known energy to check, start with
[Qiskit in five minutes](../get-started/qiskit.md). For a visual walkthrough
of the measurement results, use [H₂ in the Qiskit GUI](qiskit-gui.md).

To measure the full molecular Hamiltonian and compare ideal sampling with
simulated device noise, try the [offline H₂ benchmark](../engines/qiskit-hardware.md).
It uses the additional `qiskit-runtime` profile. Choose
[`qiskit_hardware/mitigated.yaml`](../engines/qiskit-hardware.md#run-the-mitigated-estimator)
to compare the same simulated measurements before and after Z verification,
with separate controls for readout mitigation (TREX) and zero-noise
extrapolation (ZNE).

## Install the molecular stack

From a source checkout, install the Qiskit extra in your current environment.
Run the remaining commands and Python snippets from `examples/tutorials/`.

```bash
python -m pip install -e '.[qiskit]'
cd examples/tutorials
```

Alternatively, install ChemRefine in your main environment and provision a
managed worker with `chemrefine backends install qiskit`. See
[installation](../engines/installing.md#qiskit-nature) for other provider profiles.
The local dispatcher runs a generated script through Bash and uses the
[cluster header](../running/clusters.md) included in the examples.

## Use the shipped files

Start with an exact reference. This example pairs a stored molecular-orbital
integral bundle with the H₂ geometry, charge and multiplicity it describes.

```bash
chemrefine validate qiskit_integrals/input.yaml
chemrefine run qiskit_integrals/input.yaml --dry-run
chemrefine run qiskit_integrals/input.yaml
```

Look in `qiskit_integrals/outputs_integral_source/steps.csv` for approximately
**−1.137306036 hartree**. This is the ground-state energy for this Hamiltonian,
basis and geometry.

Now use the same bond length of 0.735 Å and the same STO-3G basis. The
following configuration prepares the integrals with PySCF and minimizes
the energy with the variational quantum eigensolver (VQE).

```yaml
--8<-- "examples/tutorials/qiskit_sp/input.yaml"
```

The two-electron, two-orbital active space maps to four Jordan–Wigner qubits.
The `uccsd` circuit starts from Hartree–Fock with zero initial parameters.
SLSQP optimizes the circuit with exact local statevector expectations.
The [single-point worker](../engines/qiskit-sp.md#install-and-run-the-example)
reads these choices from YAML.

## Validate and run

```bash
chemrefine validate qiskit_sp/input.yaml
chemrefine run qiskit_sp/input.yaml --dry-run
chemrefine run qiskit_sp/input.yaml
```

Read the total energy in `qiskit_sp/outputs/steps.csv`. For diagnostics, open
the worker's JSON file. The neighboring `step1_0.result.json` contains the
canonical pipeline record.

```python
import json
from pathlib import Path

path = Path("qiskit_sp/outputs/step1_vqe/0/step1_0.json")
metadata = json.loads(path.read_text())["engine_metadata"]
result = metadata["result"]
print(result["energy_hartree"], result["converged"])
print(result["electronic_energy_hartree"], result["nuclear_repulsion_energy_hartree"])
```

Here the electronic energy near −1.857275030 hartree plus nuclear repulsion
of +0.719968994 hartree gives the total near −1.137306036 hartree. The
optimization callback excludes nuclear and inactive-space constants.
Compare total energies using the same conventions. A `converged` value of
`None` means the upstream result did not provide a convergence verdict.

## Compare exact and adaptive solvers

For a direct comparison, prepare one molecular problem and solve it three
ways in the same worker.

```bash
chemrefine run qiskit_sp/compare.yaml --dry-run
chemrefine run qiskit_sp/compare.yaml
```

Read `engine_metadata.comparison` in
`qiskit_sp/outputs_compare/step1_exact_vqe_adapt_comparison/0/step1_0.json`.
Compare the exact, UCCSD-VQE and ADAPT-VQE total energies. The template
uses the ADAPT result for ranking. Agreement here gives a small-system
check. Larger active spaces also need [sector and convergence checks](../engines/qiskit-status.md).

## Measure a Bell circuit once

This `properties` step supplies its own circuit and observable. It runs one
job regardless of the size of the molecular ensemble.

```yaml
--8<-- "examples/tutorials/qiskit_experiment/measurement.yaml"
```

```bash
chemrefine run qiskit_experiment/measurement.yaml
```

A standalone measurement with an unscored seed has no molecular energy
to summarize. The message about skipping the CSV is expected. Read its
[measurement bundle](../engines/qiskit-experiment.md#grouped-pauli-measurement)
instead.

```python
from pathlib import Path
from chemrefine.engines.qiskit.artifacts.bundles import read_bundle

path = Path("qiskit_experiment/outputs_measurement/step1/experiment/artifact.json")
report = read_bundle(path)
print(report.metadata["expectation"], report.metadata["standard_error"])
for group in report.metadata["groups"]:
    counts = report.arrays[group["counts_array"]]
    print(group["paulis"], int(counts.sum()))
```

In this ideal Bell state, `XX`, `YY` and `ZZ` have expectations +1, −1 and
+1. The sum is **1** with zero observed standard error. The commuting group
contains 4,032 production shots. The other 64 of 4,096 shots estimate
variance for allocation. Zero sample error on this observable provides no
bound on state-preparation error or hardware noise.

## Measure a saved H₂ preparation

```bash
chemrefine run qiskit_handoffs/input.yaml
chemrefine resume qiskit_handoffs/input.yaml
```

The [explicit handoff](../engines/qiskit-handoffs.md#export-and-consume-in-a-pipeline)
first solves H₂, then points `circuit_path` at the saved root-0 circuit for
structure `0`. Expect **−1** for `IIZZ` in
`qiskit_handoffs/outputs/step2/experiment/artifact.json`. In this mapping
the two rightmost qubits encode the alpha modes, which hold one electron.
The resulting odd parity is dimensionless. Both rows in `outputs/steps.csv`
retain the same molecular energy. On an unchanged resume, look for a
`cache hit` for both steps.

## Follow each surviving structure

For an ensemble, link calculations instead of choosing a file for one ID.
This example contains three H₂ frames with bond lengths of 1.200, 0.900
and 0.735 Å. Each geometry needs its own integrals. One fixed integral
bundle cannot describe all three.

```yaml
--8<-- "examples/tutorials/qiskit_linked/input.yaml"
```

```bash
chemrefine validate qiskit_linked/input.yaml
chemrefine run qiskit_linked/input.yaml --dry-run
chemrefine run qiskit_linked/input.yaml
```

| Step | Jobs | Expected result |
| --- | --- | --- |
| 1 · `solve` | 3 | VQE for each geometry. Keep the two lowest energies, IDs `2` and `1` in that order. |
| 2 · `properties` | 2 | `source: previous` selects each survivor's bound circuit. Each measurement should give parity −1. |
| 3 · `resources` | 2 | `source: {step: solve}` selects the matching active Hamiltonian from step 1. The measurement in step 2 is not an input to this estimate. |

The links request circuit export automatically. The reports use the
survivors' IDs, even though filtering changed their order. Inspect the
source and resource assumptions alongside the results.

```python
from pathlib import Path
from chemrefine.engines.qiskit.artifacts.bundles import read_bundle

output = Path("qiskit_linked/outputs")
for sid in ("2", "1"):
    measurement = read_bundle(output / "step2" / sid / "experiment/artifact.json")
    cost = read_bundle(output / "step3" / sid / "experiment/artifact.json")
    print(sid, measurement.metadata["source"])
    print(measurement.metadata["expectation"], cost.metadata["controlled_walk_queries"])
```

The two Hamiltonians have different normalizations, approximately 1.8945
and 1.6805 hartree respectively. They can still yield the same query bound
because the precision register uses an integer number of bits. The bound
assumes the supplied precision and squared overlap. It does not predict
wall time. See [resource estimates](../engines/qiskit-resources.md)
for the assumptions and [linked inputs](../engines/qiskit-experiment.md#link-a-report-to-a-structure)
for the other products you can reuse. To evolve the optimized circuit,
try the [linked dynamics example](../engines/qiskit-dynamics.md#evolve-each-vqe-solution).

## Keep a reproducible checkpoint

Keep the configuration, geometry, package versions, source revision and
complete JSON/NPZ bundles together. A missing payload invalidates the
corresponding result. The [checkpoint guide](../engines/qiskit-checkpoints.md)
shows how to reconstruct the final energy. Before resuming a remote
calculation, inspect the [provider journal](../engines/qiskit-recovery.md)
to avoid repeating a submitted job.
