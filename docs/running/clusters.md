# Local & cluster (SLURM)

The same config runs both ways. `dispatch: auto` — the default — submits through `sbatch`
when it is on `PATH` and runs the generated scripts locally with `bash` otherwise, so
moving a workflow from a laptop to a cluster changes nothing in the YAML.

Set `dispatch: local` to force the local runner even where an `sbatch` binary exists (a
workstation with SLURM client tools but no reachable cluster), or `dispatch: slurm` to
fail fast when `sbatch` is missing rather than quietly running everything locally.

## The core budget is not a job count

`max_cores` is a **total CPU budget** the throttler enforces across concurrent jobs, not
a limit on how many run at once. Each job is charged what its step declares — ORCA's
`%pal` from the template, Q-Chem's `cores` from the YAML — and the scheduler starts as
many as fit. A step with four 8-core jobs and `max_cores: 16` runs two at a time.
`max_gpus` works the same way for `device: cuda` steps; left unset it auto-resolves to
unlimited under SLURM (the scheduler places GPUs via `--gres`) and to the detected device
count locally.

## Your login shell never matters

ChemRefine does not run anything through it:

- **Locally**, every job script is launched as `bash <script>` — an explicit interpreter,
  not `$SHELL`.
- **On SLURM**, the submitted script's first line is `#!/bin/bash`, written by ChemRefine
  — `sbatch` honours the shebang regardless of the shell your account uses.

A cluster whose users live in `zsh`, `fish`, or anything else is fine. The one
requirement: **`bash` must exist on the compute nodes** (universal on Linux clusters).
Your SLURM header files (`*.slurm.header`) contribute `#SBATCH` directives and
environment lines; they do not need their own shebang. A batch reads its header once,
when it starts: every job script of the batch carries that reading, and an edit reaches
the step's next batch or the next run.

## Provision on a login node, run anywhere

A managed backend environment is a plain directory of files, so offline compute nodes just
execute its `python` — but building one needs the internet, which compute nodes usually
lack. Do it once on a login node.

Environments live under `$CHEMREFINE_HOME` (default: alongside the install when writable,
else `~/.chemrefine/<interpreter tag>` — tagged because `$HOME` is routinely shared
across clusters, and two machines on different Pythons must not resolve each other's
envs). Point it at a project or shared filesystem to share provisioned
backends across machines:

```bash
export CHEMREFINE_HOME=/projects/mygroup/chemrefine   # optional; put it on shared storage
chemrefine backends install mlip-mace mlip-fairchem   # once, on the login node
```

The [workflow builder](../workflow/builder.md#from-a-cluster) belongs on the login node
too: `chemrefine gui` there prints the SSH forwarding recipe that puts it in the browser
on your own machine.

## How a job's cores are spelled

ChemRefine writes the `--ntasks` / `--cpus-per-task` pair itself, from what the program
does with its cores. An MPI program (ORCA) gets *N* tasks of one CPU. A threaded program
— the `pyscf` and `mlip` scripts, an `mlip-train` job, Q-Chem's `-nt` — gets **one task
with *N* CPUs**, a shape SLURM cannot split across nodes; the thread exports
(`OMP_NUM_THREADS` and friends) say the same number. An ExtOpt step is both at once —
ORCA still runs its `%pal` MPI processes while the gradient server threads the same count
in one process — so its script also carries `#SBATCH --nodes=1`. In every case a header
needs no `--nodes` line of its own to keep a job on one machine, and a `--ntasks`,
`--cpus-per-task` or (for an ExtOpt step) `--nodes` it does carry is replaced rather than
honoured.

## How a job's memory is requested

An input that declares its memory shapes the request: ORCA's `%maxcore` asks for
`ceil(maxcore × pal ÷ 0.75)` MB, Q-Chem's `mem_total` for its declared peak. A header
whose own `--mem` or `--mem-per-cpu` already covers that stands untouched; a short or
absent one is replaced by the `--mem-per-cpu` that covers it, and the log names both
numbers. An input that declares nothing keeps the header's memory as written.

A header that grants its memory per GPU (`--mem-per-gpu`) stands as written too, whatever
the input declares: `sbatch` accepts one of `--mem`, `--mem-per-cpu` and `--mem-per-gpu`
and refuses a script that carries two. What such a grant comes to depends on the GPU
count, so the declared requirement is not held against it, and a warning in the log says
so with both values — size `--mem-per-gpu` for the job yourself.

## Where a job's output goes

Every job leaves two files beside its input: `<name>.runlog`, the job's own account of
how it ran, and `<name>.err`. A step reads the runlog to learn how its job ended, so the
file has to be where the step looks for it. ChemRefine therefore decides both itself: on
the `sbatch` command line, which `sbatch` reads ahead of its environment, and for the
tasks of a [job array](#job-arrays) inside the script, where each task redirects its own
output. An exported `SBATCH_OUTPUT` moves no runlog and an exported `SBATCH_ERROR` no
`.err`; the job's name is on the command line too, so `SBATCH_JOB_NAME` does not rename
it.

What the command line does not name is read as `sbatch` documents it, the environment
ahead of the header: an exported `SBATCH_PARTITION` or `SBATCH_ACCOUNT` replaces the
header's. Memory follows the same order, kind by kind: `SBATCH_MEM_PER_CPU` replaces a
script's `--mem-per-cpu`, the one ChemRefine derived included, and `SBATCH_MEM_PER_NODE`
a header's `--mem`.

## Job arrays

`slurm_array: true` submits each step as SLURM job array(s) instead of one job per
structure — one queue entry for a step with 200 conformers rather than 200. It is ignored
when running locally. The throttle, the cache and the failure ledger behave identically
either way.

## Qiskit workers

Molecular jobs and report workers for `qiskit` use
the same local/SLURM dispatch and total CPU/GPU budgets. `options.cores` requests
threaded CPUs; the worker receives the scheduler's granted budget, which can be less
than requested when `max_cores` is smaller.

Provision the [selected provider profile](../engines/installing.md#qiskit-nature) on
the login node, with its environment visible to compute nodes. `backend_python` can
instead name a compatible custom worker interpreter. Every declared integral, circuit
and payload input must also be visible to the worker; config-relative paths are
resolved before submission, rather than relative to its scratch directory.

`device: cuda` requests a GPU and uses the CUDA header, but the selected estimator or
sampler must actually support CUDA. A compatible Aer build and a header allocating
the requested GPU are required; provider device discovery alone is not an execution
test. See [Aer CUDA support and known failures](../engines/installing.md#aer-cuda-working-paths-and-known-failures).
IBM Runtime is a separate remote execution path, not a CUDA job; provide credentials
through the worker's environment or account store as described in the
[Runtime guide](../engines/qiskit-runtime.md). New hardware submissions require
[`--allow-hardware BACKEND`](../engines/qiskit-hardware.md#authorize-a-specific-qpu)
for the specific device on each invocation.

The [checkpoint guide](../engines/qiskit-checkpoints.md) explains which integrals,
preparations and metadata to archive. Multi-node and distributed multi-GPU quantum
execution remain [unverified](../engines/qiskit-status.md#unverified-and-unsupported-scope).

## Q-Chem on a cluster

A threaded Q-Chem job cannot span nodes, so carry `#SBATCH --nodes=1` in the header your
`qchem` steps use. `QCSCRATCH` needs no line anywhere — ChemRefine points it at the job's
own scratch directory. The MPI install facts (`QCRSH`/`QCMPI` exports, MPI module loads)
belong in the header too, beside the other machine environment.

## If a cluster run misbehaves

| Symptom | Likely cause |
|---------|--------------|
| `sbatch: command not found` | Either SLURM isn't installed locally — run the generated `.slurm` script with `bash` instead — or activate the cluster's SLURM module. |
| `sbatch failed …` on a machine that isn't a cluster | An `sbatch` binary on `PATH` made auto-detection pick SLURM; set `dispatch: local` to force the local runner. |

Everything else is in [When a run fails](when-a-run-fails.md).
