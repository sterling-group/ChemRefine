# Quantum validation and reproducibility

Use the [offline GUI checklist](#check-the-local-gui) to verify a local
installation. For a code change, run [combined provider coverage](#combined-provider-coverage)
and the [integration checks](#check-paths-the-default-suite-excludes) for
the affected paths. The [support status](../engines/qiskit-status.md)
explains which scientific and hardware claims the tests support.

## Select the interpreter and checkout

Run the commands from the checkout root with your intended environment
activated. Check that the import path points to this checkout's
`src/chemrefine` for editable installs or to the test environment's
`site-packages` for a wheel.

```bash
python -c 'import sys, chemrefine; print(sys.executable); print(chemrefine.__file__)'
```

## Preview the documentation

From the checkout root, build the pages for the revision you are reviewing.
The [quickstart](../get-started/qiskit.md) includes instructions for obtaining
the example files on the development branch.

```bash
python -m pip install -e '.[docs]'
mkdocs build --strict
mkdocs serve
```

Open the local URL printed by MkDocs. Check **Get started → Qiskit in five
minutes** and **Tutorials → H₂ in the Qiskit GUI**, including the screenshots
and troubleshooting links. Stop the preview with Ctrl+C. The live site
updates separately through the repository's documentation deployment workflow.
After deployment, open the quickstart and tutorial from the published
navigation, follow their links from the README and check that all six
screenshots load. Confirm that the matching source checkout contains the
referenced example directories before announcing the release.

## Check the local GUI

Use a fresh copy of the examples with the [`gui` and `qiskit-runtime`
extras installed](../engines/qiskit-hardware.md#use-the-local-gui).
These workflows run locally without an IBM account or resource units.
Leave the account controls empty.

```bash
chemrefine gui examples/tutorials/qiskit_hardware/input.yaml
```

1. Expand **Qiskit · IBM Quantum** and select **Estimate saved workflow**.
   Confirm that **Real QPU** shows zero jobs. Keep `FakeManilaV2` in step 4.
   Cancel if a hardware authorization dialog appears.
2. Close the estimate, validate the workflow and choose **Run**. Once it
   completes, select steps 1–4 in **results for step**. Expect an exact H₂
   energy near −1.137306 Eh. Steps 3 and 4 should each show 8,192 shots,
   a measured energy and a sampling error above the parent energy table.
3. Use **Open…** to load `examples/tutorials/qiskit_experiment/measurement.yaml`.
   Run it and select step 1. Check for an expectation of 1, standard error
   of 0 and 4,096 total shots even though there is no energy row.

Record the source revision, package version, browser version and outcomes.
For repeatable API and panel checks, use the development environment with
Node available. These tests use simulated account and launch responses.
They also check that a changed IBM instance invalidates approval and that
the GUI reports a failure before the driver takes the run lock.

```bash
CHEMREFINE_REQUIRE_NODE=1 python -m pytest -q tests/test_engines_qiskit_gui_*.py
```

## Combined provider coverage

Use an editable `[dev,qiskit-toolkit]` installation for the primary interpreter.
Set `RESOURCE_PY` to the executable of a separate Python 3.12 environment with
the same checkout installed in editable mode using `[qiskit-resources]`,
`pytest>=8`, `pytest-cov>=7` and `coverage>=7.10`.

```bash
python scripts/quantum_coverage.py --resource-python "$RESOURCE_PY"
scripts/release-check.sh --pr --skip suite
```

The first command runs the default suite and the resource provider tests,
rejects skipped or missing resource tests and requires 100% combined line
and branch coverage. It uses no GPU or IBM jobs. The second command runs the
remaining PR checks. Retain both results because `--skip suite` on its own
omits the coverage gate.

If unrelated local work prevents that gate, validate committed changes in a
clean worktree with environments installed against that worktree. Unset any
global `PYTHONPATH` override so wheel and source distribution checks import
the intended package.

## Check paths the default suite excludes

The default suite deselects `integration` and `perf`. Run the molecular-to-experiment
pipeline and cache scaling tests explicitly when changing those paths.

```bash
python -m pytest -o addopts='' -m 'integration and not gpu' \
  tests/test_engines_qiskit_pipeline_live.py -q
python -m pytest -o addopts='' -m perf tests/test_perf_cache.py -q
```

Use a [CUDA-enabled Aer environment](../engines/installing.md#aer-cuda-working-paths-and-known-failures)
for the GPU tests.

```bash
python -m pytest -o addopts='' -m gpu -q \
  tests/test_engines_qiskit_aer_live.py \
  tests/test_engines_qiskit_pipeline_live.py \
  tests/test_quantum_benchmarks.py
```

Required GPU checks must pass without skips. They cover method execution on
the requested device, single and double precision, pipeline recovery and a
completed primitive workload.

The CI workflow runs on pushes to `main`, PRs targeting `main`, a weekly
schedule, explicit dispatch and calls from other workflows. It adds the
Python 3.11–3.14 matrix, dependency floors and provider jobs. Check the
aggregate `coverage` and `required-checks-pass` jobs before merging.
The optional CUDA workflow requires manual dispatch on reviewed `main`
and a dedicated runner.

## Preserve validation evidence

`scripts/quantum_validation.py` runs a supplied argument vector without a shell and
preserves the command's exit status, full output and environment snapshot. Use the
same interpreter for the wrapper and its tested command.

```bash
python scripts/quantum_validation.py \
  --output /tmp/chemrefine-quantum-evidence --label pipeline -- \
  python -m pytest -o addopts='' -m 'integration and not gpu' \
  tests/test_engines_qiskit_pipeline_live.py -q \
  --junitxml=/tmp/chemrefine-quantum-evidence/pipeline.xml
```

The wrapper writes `pipeline.json` and `pipeline.txt`. Pytest writes the JUnit report.
The snapshot includes the source revision and dirty-tree summary, executing package
location and source hashes, installed versions, CPU/GPU information and numerical
thread settings. Conda environments also retain native package build metadata.
Use the JUnit report and return code to confirm the test outcomes.
`tests/provider_reports.py` additionally rejects missing, failed or skipped required
provider tests in CI.

For dependency and import review, compare with the target branch or a known
commit. The example assumes `origin/main` exists locally. With a single-branch
clone, supply an available baseline commit instead.

```bash
python scripts/quantum_audit.py --output /tmp/chemrefine-quantum-audit \
  --baseline origin/main
```

The audit exports dependency changes and quantum import paths. Add
`--graph-grid` to check compatibility across registered component names.
The grid checks configuration only. Numerical behavior needs separate tests.

## Bounded quantum benchmarks

On a POSIX system, `scripts/quantum_benchmarks.py` runs isolated workers
with a per-case timeout and separate warmup, setup, cold-process and operation
timings. Choose `primitives`, `molecular`, `tutorials`, `regressions`, `runtime`
or `all`. Use `--match` and `--limit` to narrow the cases. Each run needs
a new output directory. This example runs one CPU case and exports the tables.

```bash
campaigns=$(mktemp -d)
python scripts/quantum_benchmarks.py --suite primitives --device cpu \
  --output "$campaigns/cpu" --limit 1 \
  --warmups 1 --repeats 3 --timeout 120 --qiskit-processes 1
python scripts/quantum_analysis.py "$campaigns" --tables-only
echo "$campaigns/analysis"
```

Retain `manifest.json`, `samples.jsonl`, `summary.csv`, logs and provider journals.
Failed, unsupported and timed-out cases remain explicit and never become successful
timings. `--qiskit-processes` bounds transpiler workers independently of Aer's thread
budget. The Runtime suite uses local fake backends and submits no remote quantum
jobs. Real hardware configuration is covered separately in the
[Runtime guide](../engines/qiskit-runtime.md).

The driver imports worker implementations from `scripts/quantum_workloads.py`.
The declared grid samples a finite range of circuits, molecule sizes and options.

`quantum_analysis.py` looks for run directories directly under the supplied
parent directory. To compare CPU and GPU timings, replace `--tables-only`
with `--cpu NAME --gpu NAME` using matching run directories. Add `--plots`
for scaling figures. The comparison checks source and environment identity,
execution options, completed repetitions and numerical results. Keep the inputs
with the tables. Operation time includes compilation and synchronous execution.

## Preserve the scientific inputs too

Environment evidence complements [integral and preparation checkpoints](../engines/qiskit-checkpoints.md).
Keep geometry, charge/multiplicity, basis, active orbitals, tensor conventions, scalar
energy offsets, random seeds, selected components and provider settings. Save complete
bundles rather than just descriptor JSON. Final preparations and trajectories do not
serialize optimizer state or provide partial solver restart.
