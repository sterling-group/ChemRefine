# Portable execution from Python

Run a single, self-contained workflow on your own machine, an existing SSH
worker or a remote Slurm cluster. Each plan names one destination. For
independent batches, use [Pools](../running/pools.md).

## Review a local calculation

Install the current checkout in a virtual environment with
`python -m pip install -e ".[pyscf]"`. Use that interpreter for the notebook
and worker. The detached worker runs isolated Python and cannot rely on
`PYTHONPATH`.

```python
import chemrefine as cr

source = cr.water_reference()
plan = cr.plan(source, on="here", min_cpus=4)
plan.show()
```

This creates a private copy of the bundled PySCF water example and checks
the normalized inputs against the reference. Review the target, files, CPU
layout and any changes to dispatch or scratch paths. Local and SSH plans
check inputs offline. A plan does not reserve anything.

`min_cpus` applies to the planned layout for **each job in each step**.
A 32-core machine can still plan four threads for this calculation.
A request for eight would fail. This checks the job description. Actual
thread usage depends on the worker and numerical libraries.

## Submit once and reconnect

Only call `submit` after reviewing the plan. It expires after 15 minutes.
A new plan can start a different calculation. Keep the original ID.

```python
print(plan.id)
run = plan.submit()
print(run.status())
result = run.result(timeout=900)
print(result.energy_hartree, result.converged, result.agrees)
print(result.folder)
```

The controller records an intent before dispatch. The calculation runs
in its own working directory. Leave source files alone during submission.
After a restart, use the same user, controller and state directory.

```python
import chemrefine as cr

for run in cr.jobs():
    print(run.id, run.profile, run.status()["state"])

# Use the ID you printed before submission.
run = cr.job(saved_id)
print(run.recover())
```

- `status()` reads local records. `recover()` checks the original worker and
  collects finished results. Neither starts a replacement.
- `result()` polls and checks the result checksum, success marker and energy
  table. A timeout stops waiting. An individual network call may take longer
  than the polling deadline. The calculation continues independently.
- If the outcome is unknown or retrieval fails, check the same ID. A missing
  native receipt requires inspecting the original worker or scheduler before
  deciding whether a new submission is safe.
- A single energy row gives a scalar in hartree. Multiple rows give
  `energy_hartree=None`. Read the full table at `result.folder / "outputs/steps.csv"`.
  The sealed water reference also checks geometry, electronic energy and
  the **0.000001 hartree** tolerance. `converged` is true only with a matching
  explicit PySCF verdict. Missing evidence yields `None`. A contradictory
  verdict raises an error.

## Change the destination

Save a [compute profile](../running/compute.md) on the submitting host.
SSH requires a trusted alias and a compatible ChemRefine worker with the
engine installed. Planning a transfer does not establish that the worker
is online. For an existing SSH target named `lab`, use
`cr.plan(source, on="lab", min_cpus=4)`.

For a remote Slurm water run, supply the saved **cluster profile name** and
partition. Standalone Python also requires the SHA-256 of the trusted
ChemRefine wheel installed on the worker. Obtain it from your deployment
record independently of the current connection. The packaged desktop uses
its own manifest and rejects overrides.

```python
import os

plan = cr.plan(
    source,
    on="Ganymede2",
    partition="cpu-preempt",
    min_cpus=4,
    worker_sha256=os.environ["CHEMREFINE_WORKER_SHA256"],
)
plan.show()
```

This [live review](../running/remote.md#run-the-water-reference) checks the
worker, pinned dependencies, partition, scratch space and prior submissions.
The water allocation uses one node, four CPUs, no GPU, 8 GB and 15 minutes.
Review any previous match. A distinct repeat requires
`plan.submit(acknowledge_previous=True)`. Active or unresolved matches block
submission. The 20-character portable ID and the Slurm job number are
different. The latter appears in `run.status()["job_id"]`.

## Use your own study

Pass the path to a clean `input.yaml` with its seed and templates.
The [portable input requirements](../running/cloud.md#prepare-and-review)
also apply locally. The review makes a normalized working copy. For custom
remote Slurm runs supply an explicit allocation and use a site with a
private scratch workspace.

```python
from chemrefine.cluster import Allocation

resources = Allocation(
    name="Ganymede2",
    partition="cpu-preempt",
    cpus=4,
    gpus=0,
    memory_gb=8,
    minutes=15,
)
plan = cr.plan("study/input.yaml", on=resources.name, allocation=resources)
plan.show()
```

The portable interface excludes temporary cloud provisioning, direct
submission from a Slurm login node and new QPU submissions. Use the
corresponding dedicated execution paths for those operations.

## Python reference

::: chemrefine.portable.plan

::: chemrefine.portable.Plan

::: chemrefine.portable.Job

::: chemrefine.portable.job

::: chemrefine.portable.jobs

::: chemrefine.portable.water_reference
