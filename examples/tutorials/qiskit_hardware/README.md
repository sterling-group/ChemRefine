# Measure the ground-state energy of H₂

`input.yaml` runs entirely on a local CPU. It needs no IBM account. The two
solvers use the same stored STO-3G integrals for neutral singlet H₂ at 0.735 Å.
Parity mapping reduces the four spin orbitals to two qubits. Both samplers
measure the same optimized VQE circuit with the same Hamiltonian.

For the [illustrated GUI walkthrough](../../../docs/tutorials/qiskit-gui.md),
save the local and hardware copies in this directory and use the same fresh
`output_dir` in both. Preserve the simulated step 4 and configure hardware
in step 5 only. You can cancel at review without submitting a job.

Choose the configuration by the output you want. Each hardware extension
shares its first four steps with the corresponding local workflow.

| Local workflow | Optional QPU extension | Step 4 | Output directory |
| --- | --- | --- | --- |
| [input.yaml](input.yaml) | [hardware.yaml](hardware.yaml) | Sampler counts and a sampling standard error | `outputs/` |
| [mitigated.yaml](mitigated.yaml) | [unmitigated_hardware.yaml](unmitigated_hardware.yaml) or [mitigated_hardware.yaml](mitigated_hardware.yaml) | Local estimator with TREX, ZNE and Z verification | `outputs_mitigated/` |

## Run offline

From a source checkout, install the optional Runtime stack and run the example.

```bash
python -m pip install -e '.[qiskit-runtime]'
cd examples/tutorials/qiskit_hardware
chemrefine validate input.yaml
chemrefine run input.yaml --dry-run
chemrefine run input.yaml
chemrefine qiskit report input.yaml
chemrefine qiskit report input.yaml --json
```

The report reads the accepted caches and artifacts. It never launches a worker
or contacts IBM. A local run with Qiskit 2.5.2 gave these results. Numbers from
sampling can change with simulator or compiler versions.

| Step | Total energy (Ha) | Sampling standard error (Ha) |
| --- | ---: | ---: |
| Exact diagonalization | −1.13730604 | — |
| Ideal statevector VQE | −1.13730604 | — |
| Ideal finite shots | −1.13658762 | 0.00424870 |
| Noisy local FakeManilaV2 | −1.08804460 | 0.00503520 |
| Hardware | Missing | — |

Each sampled result uses 8,192 shots. Two groups measure `XX` and
`IZ, ZI, ZZ`, respectively. Each group gets 256 pilot shots. The remaining
7,680 shots determine the means and standard errors. Four Runtime jobs run
on the fake device, one pilot and one production job per group.

The total includes nuclear repulsion once. The signed error is each total
minus the exact total. JSON `relative_error` is the absolute difference
divided by the magnitude of the reference energy. Standard errors describe
sampling variation only. They exclude bias from noise and the chosen ansatz.

Read `outputs/step3_ideal_shots/0/experiment/artifact.json` or
`outputs/step4_noisy/0/experiment/artifact.json` for a measurement.
The energy in `steps.csv` remains the molecular VQE energy. Keep the full
output tree, including the referenced NPZ files, run logs and job journals.

## Run the mitigated estimator from YAML

With the same installation, run these commands from this directory.
`mitigated.yaml` runs entirely on a local CPU. You can start here without
running `input.yaml` first.

```bash
chemrefine validate mitigated.yaml
chemrefine run mitigated.yaml --dry-run
chemrefine run mitigated.yaml
chemrefine qiskit report mitigated.yaml --json
chemrefine qiskit estimate mitigated_hardware.yaml
```

Steps 1–3 repeat the exact solve, ideal VQE optimization and ideal
finite-shot measurement. Step 4 uses `pauli_estimation` on the same VQE
preparation with the local FakeManilaV2 snapshot. It submits one local
estimator request. The optimizer stays on the ideal statevector.

The report includes both `unverified_total_energy_hartree` (after mitigation)
and `total_energy_hartree` (after the optional Z check). Their difference
isolates the effect of verification on the same observations. Look under
`outputs_mitigated/step4_noisy/0/experiment/` for the bundle and journal.
The aggregate standard error is unavailable because the estimator returns
individual term uncertainties without their joint covariance.

The controls are independent. Set `trex: false` or `zne.enable: false`
under `algorithm.options.estimator.options` to switch off that correction.
Remove `algorithm.options.z_verification` or set it to `null` to skip the Z
check. Leave `resilience_level: 0` in place so presets do not re-enable
mitigation. Give each variant a different `output_dir` to retain comparisons.

Here four nonidentity Pauli moments × 1,152 shots give **4,608 nominal
shots**. The two measurement bases at three noise factors plus one TREX
calibration give **8,064 expanded shots**. Each uses 32 randomizations of
36 shots. The original sampler uses 8,192 shots split adaptively, so a
single comparison between the two YAML files cannot isolate mitigation.
The repeated trial study below uses an estimator control.
For a comparison at equal total shots, see the
[YAML settings for each combination](https://sterling-group.github.io/ChemRefine/engines/qiskit-hardware/#count-the-work-behind-one-estimator-job).

## Compare TREX and ZNE offline

After completing `input.yaml`, run the following in this directory with the
`qiskit-runtime` extra installed. The script accepts no account or QPU target.
It reads the existing VQE checkpoint and writes its own `summary.json`,
`trials.csv` and local journals under a new `outputs/mitigation-*/` directory.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  QISKIT_PARALLEL=FALSE RAYON_NUM_THREADS=1 \
  python mitigation.py --trials 64 --workers 4
```

With ChemRefine-managed environments, use the Python interpreter shown by
`chemrefine backends list` for `qiskit-runtime`. The packaged FakeManilaV2
simulator is the only target. The experiment uses the Runtime **estimator**
for every method, including the unmitigated control. The main example uses a
sampler with adaptive shot allocation, so its single noisy value is a separate
reference point.

Each seed uses the same optimized state, layout on qubits 3 and 4, transpiler
seed 7 and mapped observable. The script checks the noiseless compiled energy
against exact diagonalization. It adds the identity coefficient and nuclear
repulsion analytically, once each. This keeps the zero-variance identity term
out of the fit. TREX uses measurement twirling with 32 randomizations and a
readout calibration. ZNE folds two-qubit gates at factors 1, 3 and 5 and uses
linear extrapolation. Gate twirling stays off.

Mean absolute error in millihartree (mHa) over simulator seeds 1001–1064
with Qiskit 2.5.2 and IBM Runtime 0.50.1 is shown below.

| Method | 8,064 shots total | 4,096 shots per basis per noise factor | Total shots in the second comparison |
| --- | ---: | ---: | ---: |
| Unmitigated | 54.44 | 54.16 | 8,192 |
| Measurement twirling alone | 55.57 | 56.00 | 8,192 |
| TREX | 29.16 | 29.46 | 12,288 |
| ZNE | 34.34 | 31.95 | 24,576 |
| TREX + ZNE | 10.50 | 6.80 | 28,672 |

The first comparison divides 8,064 shots evenly across measurement bases,
noise factors and any calibration, allowing complete randomization batches.
The second gives every basis at every noise factor the same sample count.
Both count actual expanded shots in the executor program. Folded circuits
also have more gates, so equal shot counts do not imply equal execution time.

At fixed total shots the combination reduced mean absolute error by 80.7%.
The mean signed error was only +3.41 mHa because 25 of 64 estimates fell
below the exact energy. Extrapolation can overshoot. The summary includes
the across-seed standard deviation and paired bootstrap intervals for the
improvement in mean absolute error. These describe sampling variability
under one simulator snapshot. They exclude hardware drift, and the exact
reference is specific to this basis and geometry.

## Detect symmetry violations on H₂

Run this variation after `input.yaml`. It uses the same local simulator,
seeds and two shot budgets as the mitigation comparison above.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  QISKIT_PARALLEL=FALSE RAYON_NUM_THREADS=1 \
  python mitigation.py --detect --trials 64 --workers 4
```

For this two-qubit H₂ Hamiltonian, every term commutes with `ZZ` and the
ground state has `ZZ = −1`. The script checks the Hamiltonian terms, sector
and ideal compiled energy before sampling. A shot with `ZZ = +1` violates
the symmetry. Errors that leave the state in the odd sector can pass.
This check is specific to the mapped state. It needs no extra qubits.

* **Z only** keeps `01` and `10` in the Z basis. The ordinary X measurement
  gives no information about `ZZ`, so its `XX` estimate stays unchanged.
* **Z + Bell** also checks the X contribution. A CX followed by a Hadamard
  on its control maps `XX` to the control and `ZZ` to the target. Only shots
  with target bit 1 contribute to the conditioned `XX`. This uses one extra
  CX before folding and the same number of shots. **Bell control** uses
  the identical readout without conditioning.

For an observable `A` measured jointly with `ZZ`, the conditional mean is
`(⟨A⟩ − ⟨A·ZZ⟩) / (1 − ⟨ZZ⟩)`. With raw data this exactly reproduces
filtering and renormalizing the counts. For TREX or ZNE the script first
mitigates each joint moment, then applies the formula within each measurement
group. The resulting sector weights can exceed one. The script preserves
them and reports how often that happens. Only raw weights describe actual
shot acceptance.

Each row in `outputs/detection-*/trials.csv` contains the unfiltered and
conditioned energies from the same simulator job. `summary.json` reports
paired gains against standard readout with the same mitigation and budget.
Positive gains mean lower mean absolute error.

### What changed in the simulation

At **8,064 total shots** per estimate, including calibration and folded
circuits, the mean absolute errors in mHa over 64 seeds were as follows.

| Mitigation | Standard | Z only | Bell control | Z + Bell |
| --- | ---: | ---: | ---: | ---: |
| None | 54.44 | 13.75 | 53.41 | 11.66 |
| Measurement twirling alone | 55.57 | 14.91 | 53.98 | 11.52 |
| TREX | 29.16 | 11.30 | 27.59 | 9.51 |
| ZNE | 34.34 | 8.18 | 30.98 | 8.01 |
| TREX + ZNE | 10.50 | 7.74 | 10.52 | 9.17 |

The Z check rejected 5.47% of raw Z measurements on average. Adding this
check to TREX + ZNE reduced mean absolute error by **26.3%**. The paired
gain was 2.76 mHa (95% bootstrap interval 1.30 to 4.26 mHa). The mean
energy of −1.13740068 Ha was close to the exact −1.13730604 Ha, but 33 of
the 64 estimates were below exact. The mean alone hides that spread.
The mitigated Z weight exceeded one in 21 of those 64 runs.

At **28,672 shots** for each TREX + ZNE estimate, the mean absolute errors
were 6.80 mHa for standard readout, 4.69 mHa for Z only and 4.19 mHa for
Z + Bell. The small difference between the two checks is inconclusive at
this sample size. Use Z only as the simpler starting point. These results
describe sampling on one local noise snapshot. Hardware performance remains
untested.

## Optional hardware comparison

### Matched estimator runs on Kingston

For a comparison at increasing shot counts, see the
[Kingston shot sweep](../qiskit_kingston_sweep/README.md).
It pairs Z verification alone with Z verification plus TREX and ZNE
at four matched budgets from 8,064 to 64,512 physical shots.

The two Kingston files use the same exact reference and optimized VQE
preparation from `mitigated.yaml`. Step 4 is the same **local** noisy
simulation in both files. Only step 5 targets `ibm_kingston` through the
saved account alias `chemrefine`. The layout `[68, 67]` maps logical qubit
0 to physical 68 and logical qubit 1 to physical 67.

| Step 5 configuration | Shots per basis per factor | Expanded shots | Output under `outputs_mitigated/` |
| --- | ---: | ---: | --- |
| `unmitigated_hardware.yaml` with all corrections off | 4,032 | 2 × 4,032 = 8,064 | `step5_kingston_unmitigated/` |
| `mitigated_hardware.yaml` with TREX, ZNE and Z verification | 1,152 | (2 × 3 + 1 calibration) × 1,152 = 8,064 | `step5_kingston_mitigated/` |

The following checks read local files only. After completing the four
local steps, the comparison shows the exact total and marks each missing
QPU result as pending.

```bash
chemrefine qiskit estimate unmitigated_hardware.yaml
chemrefine qiskit estimate mitigated_hardware.yaml
python compare_kingston.py
```

The comparison reports the signed and absolute differences from the exact
energy in mHa. The last two rows use the same mitigated job before and after
the Z check. Together the two files plan **two jobs and 16,128 physical
shots**. The shared `steps.csv` retains the incoming VQE energy.

Before any later submission, recheck the calibration for this pair and review the
[hardware authorization guide](https://sterling-group.github.io/ChemRefine/engines/qiskit-hardware/#authorize-a-specific-qpu)
for the separate, explicit grant required for each invocation. Resume the
two workflows one at a time so both reuse the same cached preparation.

### Original sampler workflow

For the original sampler workflow, use `hardware.yaml`.
Its first four steps use the same files and output directory as `input.yaml`.
Leave the placeholders intact for offline inspection.

```bash
chemrefine qiskit estimate hardware.yaml --json
chemrefine qiskit report hardware.yaml
```

An unrun hardware step shows as missing. The report refuses stale or
incomplete results. Each pilot and production request must match a distinct
completed job in the local journal, including its backend and shot count.
Retain archived attempts when using explicit retrieval. Never put credentials
in YAML. Before considering
a real run, check access, device choice, provider limits and costs. The
configured limits are four Runtime jobs and 8,192 nominal shots. The 300-second
execution limit applies to each job. It is not an estimate of billed usage.
