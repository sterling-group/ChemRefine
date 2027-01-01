# H₂ benchmark and IBM hardware

Start with the four-step **offline benchmark**. It prepares one H₂ state
on a local CPU, then measures that same state with an ideal sampler and a
noisy IBM device simulation. The optional fifth step measures the saved
state on a quantum processor (QPU). The optimizer stays local in both cases.

## Run the offline comparison

From a source checkout, install `python -m pip install -e '.[qiskit-runtime]'`.
If you use [managed workers](installing.md#qiskit-nature), install both
profiles with `chemrefine backends install qiskit qiskit-runtime`.
The molecular and ideal steps use `qiskit`. The IBM simulator uses
`qiskit-runtime` with Qiskit IBM Runtime 0.50.x.

The [example directory](https://github.com/sterling-group/ChemRefine/tree/main/examples/tutorials/qiskit_hardware)
contains two local workflows. Start with `input.yaml` for measured
counts or go straight to the [mitigated estimator](#run-the-mitigated-estimator)
to apply noise corrections. The commands below need no IBM account.

| Local benchmark | Optional fifth step | Method in step 4 | Shared output directory |
| --- | --- | --- | --- |
| `input.yaml` | `hardware.yaml` | `pauli_measurement` | `outputs/` |
| `mitigated.yaml` | `unmitigated_hardware.yaml` or `mitigated_hardware.yaml` | `pauli_estimation` | `outputs_mitigated/` |

```bash
cd examples/tutorials/qiskit_hardware
chemrefine qiskit devices --fake-backend FakeManilaV2
chemrefine validate input.yaml
chemrefine qiskit estimate input.yaml
chemrefine run input.yaml
chemrefine qiskit report input.yaml
```

The reference is a neutral singlet at 0.735 Å with stored STO-3G integrals.
Parity mapping with two-qubit reduction leaves **two logical qubits**.
`FakeManilaV2` models a five-qubit device. The example places the two
logical qubits on simulated physical qubits 3 and 4.

## Read the energy comparison

One local run with Qiskit 2.5.2 gave the following results. Expect the
sampled values to vary with software versions and simulator settings.

| Stage | What it measures | Total energy (Ha) | Δ from exact (mHa) | Sampling SE (mHa) | Runtime jobs |
| --- | --- | ---: | ---: | ---: | ---: |
| `exact` | Ground state of this finite Hamiltonian | −1.13730604 | 0 | — | 0 |
| `vqe` | Optimized UCCSD state with ideal expectations | −1.13730604 | ≈0 | — | 0 |
| `ideal_shots` | Finite sampling of the saved VQE state | −1.13658762 | +0.7184 | 4.2487 | 0 |
| `noisy` | The same state with simulated device noise | −1.08804460 | +49.2614 | 5.0352 | 4 local |
| `hardware` | Optional QPU measurement | missing | — | — | — |

The signed difference is the row's energy minus the exact reference.
One millihartree (mHa) is 0.001 hartree (Ha). In this run, the ideal
sampling difference is smaller than one standard error. The noisy result
differs by almost ten standard errors. **SE describes sampling variation**
and excludes systematic errors from the device model, state preparation
and choice of basis. The simulator cannot predict a live QPU's accuracy.

The measurement steps use `source: {step: vqe}` and
`observable: hamiltonian`. ChemRefine measures the saved active Hamiltonian,
including its identity coefficient, then restores nuclear repulsion and any
inactive-space offsets exactly once. The reports preserve the VQE energy in
`outputs/steps.csv`. Use `qiskit report` to see the measured energies.

The report command checks this specific four- or five-step H₂ workflow.
It reads the cache, source references, bundles and Runtime journals locally.
Use `chemrefine qiskit report input.yaml --json` for signed and absolute
errors in hartree, absolute relative errors as fractions, provenance and
job IDs. Review those IDs before sharing a report.
Keep the full `outputs/` tree. For example, the noisy measurement's
`artifact.json`, referenced NPZ file, `experiment.runlog` and
`provider_jobs/` are together under `outputs/step4_noisy/0/experiment/`.

## Run the mitigated estimator

From `examples/tutorials/qiskit_hardware/`, run the local estimator comparison.
The first three steps repeat the reference solve, VQE and ideal sampling.
The fourth step estimates the Hamiltonian of the saved VQE state on the
FakeManilaV2 simulator. All noise corrections apply after optimization.

```bash
chemrefine validate mitigated.yaml
chemrefine run mitigated.yaml
chemrefine qiskit report mitigated.yaml --json
chemrefine qiskit estimate mitigated_hardware.yaml
```

Step 4 uses one Runtime estimator job. Read `unverified_total_energy_hartree`
for the result after TREX and ZNE, then compare `total_energy_hartree` to
see how the [Z check](qiskit-experiment.md#verify-the-diagonal-terms)
changed it. Both values use the same measured moments. The report gives
`standard_error: null` because individual term errors cannot determine
the uncertainty of a correlated sum or a ratio. Inspect `moments` and
`term_stds` in the bundle under
`outputs_mitigated/step4_noisy/0/experiment/`.

For example, on the local snapshot with simulator seed 1001, Qiskit 2.5.2
and IBM Runtime 0.50.1, TREX and ZNE gave −1.13440641 Ha. The Z check
changed this to −1.13199413 Ha, increasing the absolute error from
2.90 to 5.31 mHa on this trial. The estimated sector weight was 1.003235.
It is a ratio derived from mitigated measurements, so it can exceed one.
Compare absolute errors across repeated trials before choosing settings.

To see each term alongside its uncertainty, open the local artifact after
the run. These moments include the selected noise corrections and precede
the Z check.

```python
from pathlib import Path
from chemrefine.engines.qiskit.bundles import read_bundle

path = Path("outputs_mitigated/step4_noisy/0/experiment/artifact.json")
report = read_bundle(path)
for label, moment, error in zip(
    report.metadata["labels"], report.arrays["moments"], report.arrays["term_stds"], strict=True
):
    print(label, moment, error)
print("Estimated sector weight", report.metadata["sector_weight"])
```

### Count the work behind one estimator job

The estimator requests `IZ`, `ZI`, `ZZ` and `XX`. It adds the identity
coefficient and energy offsets analytically. Four requested values at
`default_shots: 1152` use **4,608 nominal shots**, the quantity checked
by `max_nominal_shots`. The executor groups these terms into two
measurement bases. It repeats each basis at every ZNE noise factor and
adds a TREX calibration when enabled. The Z check reuses moments already
present in this H₂ Hamiltonian.

| Correction | Basis executions | Calibration executions | Expanded shots |
| --- | ---: | ---: | ---: |
| Neither | 2 | 0 | 2,304 |
| TREX only | 2 | 1 | 3,456 |
| ZNE only | 6 | 0 | 6,912 |
| TREX and ZNE | 6 | 1 | 8,064 |

These counts hold for this example at 1,152 shots per execution, including
32 randomizations of 36 shots when measurement twirling is enabled.
The combined calculation includes **1,152 calibration shots** in its
8,064 expanded shots. `qiskit report` distinguishes `shots`,
`calibration_shots` and `nominal_shots`. The job count alone cannot
predict device time. Folding increases the number of gates per circuit.

Use the [independent correction settings](qiskit-runtime.md#compare-estimator-corrections)
to change one control at a time. The sampler in `input.yaml` allocates
shots differently, so compare against an unmitigated **estimator** when
testing the effects of mitigation. The
[repeated local study](https://github.com/sterling-group/ChemRefine/tree/main/examples/tutorials/qiskit_hardware#compare-trex-and-zne-offline)
shows how to hold total shots fixed across runs.

To reproduce the **8,064-shot comparison** with YAML, keep the H₂ layout
and preparation fixed. Change these values together in the estimator
options. Each row can be used with or without the Z check. Use separate
output directories for independent runs.

| `trex` | `zne.enable` | `default_shots` | `twirling.shots_per_randomization` with 32 twirls | `max_nominal_shots` |
| --- | --- | ---: | ---: | ---: |
| `false` | `false` | 4,032 | Omit | 16,128 |
| `true` | `false` | 2,688 | 84 | 10,752 |
| `false` | `true` | 1,344 | Omit | 5,376 |
| `true` | `true` | 1,152 | 36 | 4,608 |

Use plain integers without thousands separators in YAML. Leave
`resilience_level: 0` and `twirling.enable_gates: false` in place.
The two uncalibrated rows use no measurement twirling.

## Estimate the optional measurement

### Compare the two Kingston estimates

Both estimator configurations reuse steps 1–4 of `mitigated.yaml`.
Their fifth steps use the same VQE checkpoint, transpiler seed 7 and
`initial_layout: [68, 67]` on `ibm_kingston`. The saved account alias is
`chemrefine`. The control uses 4,032 shots per basis with all corrections
off. The mitigated run uses 1,152 per basis and noise factor plus 1,152
for TREX calibration. Each requests one job with 8,064 expanded shots.

From the example directory, inspect the comparison without contacting IBM.

```bash
chemrefine qiskit estimate unmitigated_hardware.yaml
chemrefine qiskit estimate mitigated_hardware.yaml
python compare_kingston.py
```

The script reads both reports, using separate step 5 result directories
and job journals. It compares the control, TREX + ZNE, and TREX + ZNE
with Z verification against exact diagonalization. The two mitigated
estimates share the same measurements. Missing results stay pending.

### Inspect the sampler plan

`hardware.yaml` uses the same output directory and first four steps.
After completing `input.yaml`, inspect the five-step plan **offline**.
The device and account placeholders can stay in place for this check.

```bash
chemrefine qiskit estimate hardware.yaml
chemrefine qiskit estimate hardware.yaml --json
chemrefine qiskit report hardware.yaml
```

Before the VQE checkpoint exists, the sampler knows the shot budget but
can show `unknown` for circuits and jobs. With `mitigated_hardware.yaml`,
the estimator plans one job per surviving structure. It needs the saved
Hamiltonian to count terms and bases. After the local run the estimate
shows both `nominal_shots` and `expanded_shots` for this job.
Look for verified caches on steps 1–4 and a missing
fifth result. The estimate describes a **fresh pass**. A resume can reuse
matching outputs. If a cache is `unusable`, check for changed settings or
missing files. A dependent step can remain `unresolved` until its input
is available again.

For the fifth step of `hardware.yaml`, one surviving structure produces one worker.
The worker measures two [qubit-wise commuting groups](qiskit-experiment.md#grouped-pauli-measurement),
`XX` and the group containing `IZ`, `ZI` and `ZZ`. Each group needs a pilot
and a production request. That gives **two circuits, four Runtime jobs
and 8,192 nominal shots**. The two 256-shot pilots leave 7,680 production
shots, allocated by observed variance. Pilots do not enter the final mean.
The real-QPU subtotal excludes the four simulated jobs in step 4.
The worker checks its actual grouping against `max_jobs: 4` and
`max_nominal_shots: 8192` before acquiring the first pilot.

For other configurations, worker counts can be upper bounds until filters
run. Optimizer iterations and provider expansion can leave counts unknown.
`max_jobs` and `max_nominal_shots` apply per Runtime adapter, and
`max_execution_time` applies per provider job. Retries and mitigation can
increase total work. These counts cannot establish queue time, resource
unit consumption or monetary cost. For algorithmic gate and physical-qubit models,
use the separate [resource estimation methods](qiskit-resources.md).

## Check devices and allocation

Device discovery uses the managed `qiskit-runtime` environment when present,
otherwise the current interpreter. Choose one of these read-only paths.

| Command | Information returned |
| --- | --- |
| `chemrefine qiskit devices --fake-backend FakeManilaV2` | A local device snapshot. Allocation fields are unknown. |
| `chemrefine qiskit devices --account-name SAVED_ACCOUNT` | An explicit IBM query for accessible operational QPUs, qubit counts, status, pending jobs and instance usage. |
| `chemrefine qiskit estimate CONFIG --account-name SAVED_ACCOUNT` | The local estimate plus a read-only IBM usage lookup. The account in YAML alone never triggers this query. |

Use the same named account and instance as the saved workflow. `estimate`
checks active devices and plan eligibility for new requests. If a provider
step sets an instance, the estimate inherits it and rejects a conflicting
`--instance`. An account with several instances must identify one unambiguously.
Prefer the exact IBM Cloud Resource Name (CRN). A status of `internal`
indicates paused processing. Reported queue depth is a snapshot.

### Connect an account

Use **Compute** or the [Qiskit workspace](../tutorials/qiskit-gui.md) in
ChemRefine Desktop. Alternatively, use a private terminal on the machine
that runs ChemRefine. With the `qiskit-runtime` extra installed and the
operating system keyring unlocked, run these commands separately.

```bash
chemrefine qiskit connect lab
chemrefine qiskit devices --account-name chemrefine:lab
```

The first command prompts privately for an IBM Cloud API key, offers the
instances accessible to that key and verifies the selected instance. It
creates a managed profile in the same store as **Compute**. The key stays
in the OS credential manager. The second command queries devices and usage.
Only use `chemrefine:lab` as the workflow account selector. The key
must never appear in YAML, command arguments or history.

Use `chemrefine qiskit instances` for an explicit discovery prompt without
saving a connection. To forget the managed profile and remove its key
locally, use `chemrefine qiskit disconnect lab`. That affects both workspaces.
Existing named Runtime SDK accounts also work by their saved names and stay
in SDK storage. Reusing a profile name does not overwrite it.

### Read resource units

IBM reports [resource units](https://quantum.cloud.ibm.com/docs/en/guides/migrate-to-resource-units)
(RU). In `devices --json` and an explicit online `estimate --json`, read
`usage.allocation_ru`, `limit_ru`, `consumed_ru` and `remaining_ru`. These
replace the earlier seconds fields. Unknown amounts appear as `null`.
Treat the `plan` and `limit_reached` fields separately. An allocation alone
cannot verify the hard limit. A shared plan can be exhausted even when
an individual balance appears positive. Discovery does not submit a job.

## Authorize a specific QPU

The default `free_only: true` requires a verified Open Plan instance,
an explicit clear usage-limit flag and a verified positive balance.
An unavailable balance, a changed account binding or an inactive device
blocks new work. Refresh older managed Runtime workers that cannot report
the binding or usage in RU.

The GUI supports Open Plan job or batch mode on one named account and
backend, with local dispatch and `refuse_unresolved`. After a live review
the hardware ticket lasts two minutes and can be used only once. A
desktop launch also checks the reviewed workflow and input files.
The worker checks the instance again before execution. After any
uncertain launch, inspect the logs and provider journal before retrying.

!!! warning "Non-Open plans can incur charges"
    The CLI and Python API require an explicit `free_only: false` setting,
    named account, exact instance CRN and hardware permission to use a
    verified non-Open plan. A job time limit does not cap billed RU.

1. Choose the file matching your local benchmark. For the sampler, replace
   the backend and saved account placeholders in step 5 of `hardware.yaml`.
   For the Kingston estimator pair, confirm access, the account alias and
   the current calibration of qubits 68 and 67. Keep the same target and
   layout in both files. Set `instance` if needed. Leave steps 1–4 unchanged
   and keep `device: cpu` for the local worker.
2. Validate the edited file and repeat the estimate. Check the real-QPU
   subtotal and provider limits. The example's 300-second execution limit
   applies separately to each job. The hardware provider must omit
   `fake_backend` and `seed_simulator`.
3. To reuse the local results, choose `resume` with the edited file.
   New submissions require the separate option `--allow-hardware BACKEND`,
   where `BACKEND` matches `backend_name` exactly. The same rule applies
   to `run`, `rerun` and `rerun-errors`. ChemRefine checks steps that
   could submit before it knows which caches will match. A grant lasts
   one invocation and is absent from saved YAML, scripts and caches.
   A scheduler requeue cannot submit new hardware work. Inspect the journal
   and start a separately authorized recovery after checking existing jobs.
4. In Python, scope the intended call with the context manager
   `chemrefine.hardware_access.allow_hardware(backend_name)`. The grant
   ends when the context exits.

After an authorized execution, inspect `chemrefine qiskit report` with that file.
A hardware result requires a matching completed measurement and journal.
If interrupted, [inspect the journal](qiskit-recovery.md) before considering
another submission. Explicit [retrieval by job ID](qiskit-runtime.md#durable-journals-and-explicit-recovery)
contacts IBM and can only fetch matching work. An ordinary resume may
repeat completed requests. The default `refuse_unresolved` policy protects
against matching unresolved requests. Keep that protection enabled.
