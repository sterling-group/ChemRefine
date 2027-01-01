# H₂ shot sweep on IBM Kingston

Compare Z verification alone with Z verification plus TREX and ZNE on
`ibm_kingston`, logical qubit 0 on 68 and logical qubit 1 on 67. Each
file requests one independent hardware job in step 5. Preparation and
inspection are offline. No job is submitted by `sweep.py`.

## Matched shot budgets

Each row gives the **expanded shots per method**, including all bases,
noise factors and TREX calibration. The numbers in the two linked columns
are the YAML `default_shots` values, per measurement basis per noise factor.

| Shots per method | Z only | Z + TREX + ZNE | Shots per twirl |
| ---: | ---: | ---: | ---: |
| 8,064 | [4,032](z_only_8064.yaml) | [1,152](z_trex_zne_8064.yaml) | 36 |
| 16,128 | [8,064](z_only_16128.yaml) | [2,304](z_trex_zne_16128.yaml) | 72 |
| 32,256 | [16,128](z_only_32256.yaml) | [4,608](z_trex_zne_32256.yaml) | 144 |
| 64,512 | [32,256](z_only_64512.yaml) | [9,216](z_trex_zne_64512.yaml) | 288 |

Both arms use the same saved H₂ VQE root and two-qubit Hamiltonian.
They condition the diagonal terms on `ZZ = −1` and leave `XX` unchanged.
The Z-only arm has two measurement bases and no twirling. The combined
arm has two bases at noise factors 1, 3 and 5 and one shared calibration.
It keeps 32 measurement randomizations fixed and increases shots per
randomization. The nominal cap counts four nonidentity Pauli terms before
grouping, so it differs from the expanded shot count.

## Check the plan without submitting

From this directory, with ChemRefine installed, inspect the individual
plans and compare any saved results.

```bash
chemrefine qiskit estimate z_only_16128.yaml
chemrefine qiskit estimate z_trex_zne_16128.yaml
python sweep.py
```

The comparison uses the verified local steps of
[`mitigated.yaml`](../qiskit_hardware/mitigated.yaml) in
`../qiskit_hardware/outputs_mitigated/`. On a fresh checkout, complete
that local workflow first. `python sweep.py --prepare` can regenerate
missing YAML files without replacing edited ones. Each fifth step has a
distinct result directory and job journal. Step 4 is always the original
local simulation. Missing QPU measurements remain blank in the CSV.

After any separately authorized measurements, `python sweep.py` reports
signed and absolute errors against the exact STO-3G energy at 0.735 Å
and flags results within ±1.6 mHa. The previous six pairs already provide
an 8,064-shot baseline by applying the same Z check to both sets of saved
moments. Those historical measurements stay separate from new observations.
One pair per level is a pilot. Repeated pairs are needed to compare the
frequency of chemical accuracy. Alternate method order across pairs to
reduce the effect of changes over time.

## Compare recorded usage and circuit duration

One sweep of all four levels uses 241,920 shots across eight jobs. Reusing
the 8,064-shot baseline leaves 225,792 shots across six jobs.

When the earlier Kingston study is present at
`../qiskit_hardware/outputs_mitigated/kingston-repeat-study/results.json`,
run `python sweep.py --estimate`. The CSV distinguishes observed usage from estimated duration.

- `prior_mean_usage_ru` gives the mean resource units (RUs) charged per
  matching completed baseline job. The `prior_jobs` and `prior_shots_per_job`
  columns identify the sample size and baseline budget. This historical
  observation applies only to the 8,064-shot jobs.
- `estimated_circuit_seconds` scales mean recorded circuit execution time
  linearly with the requested shots. It excludes setup, queue time and
  retries. [IBM may split larger jobs](https://quantum.cloud.ibm.com/docs/en/ibm-quantum-compute/estimate-job-run-time),
  so the duration estimate has limited precision.

[IBM’s resource-unit guidance](https://quantum.cloud.ibm.com/docs/en/guides/migrate-to-resource-units)
rules out a fixed conversion between elapsed time and RUs. Check the actual
RU charge for the first higher-shot pair before committing to a larger study.

Before any execution, recheck the qubit calibration and allocation.
The files refer to the saved account alias `chemrefine` and carry no API keys.
Use [ChemRefine's hardware safeguards](../qiskit_hardware/README.md#matched-estimator-runs-on-kingston)
and resume one file at a time. A repeat needs a distinct result directory.
