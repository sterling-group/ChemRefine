# Compute pools

Use **Pools** to place independent workflows on a set of approved machines.
For example, a lab can use its workstation first and add temporary workers
when the remaining jobs would miss the deadline. Each workflow stays on one
worker. The pool never splits the steps or structures inside a single YAML.

## Try a local batch

Start with two clean copies of a small [library workflow](../tutorials/library.md).
Planning requires no account. Launching this example requires PySCF on the
launch host.

```bash
mkdir studies
chemrefine workflows copy pyscf-water studies/water-1
chemrefine workflows copy pyscf-water studies/water-2
chemrefine pool add office --member here=5 --max-cpus 2 --deadline-minutes 15
chemrefine pool plan office studies
```

Here, `here=5` means an estimated five minutes per workflow. The two copies
run sequentially on one worker using up to two CPUs. Check the proposed
assignments, folders and input changes. To run, replace `APPROVAL` with
the single-use `approval` from your plan.

```bash
chemrefine pool launch office studies --approve APPROVAL
chemrefine pool status
chemrefine pool status RUN_ID
```

In the [GUI](../workflow/builder.md), go to **Pools → New pool**. Name
the pool, set the limits and timing estimates, then choose **Save pool**.
New desktop pools favor the lowest estimated cost within your limits.
Existing pools keep their saved strategy.

Select the saved pool, enter a folder on the GUI host and choose
**Review pool plan**. Expand **Assigned folders** under each target and
check the input list. Approve the plan and choose **Launch batch**.
Use **Refresh** to check progress and find the returned results.

## Add capacity

Save profiles in [Compute](compute.md) or [Cloud](cloud.md) first. Each
profile in a pool must refer to a distinct resource. Avoid pointing different
aliases at the same hardware.

| Member | How work runs | What to prepare |
| --- | --- | --- |
| Local | One driver at a time on the launch host | Built-in `here` or one saved local profile |
| Slurm | One driver submits individual jobs or [job arrays](clusters.md#job-arrays) within its assigned CPU and GPU limits | Site-approved submission host, `sbatch`, `squeue`, correct account and headers |
| SSH or existing VM | One detached local driver on each [remote machine](remote.md) | SSH aliases, verified keys and matching software. [OpenTofu](opentofu.md) can supply an inventory. |
| On-demand cloud | One or more temporary workers for a saved cloud profile | Explicit cloud permission, regional profile, isolated SkyPilot credentials, limits and any required image |

For each member supply `PROFILE=MINUTES[,STARTUP_MINUTES[,HOURLY_USD]]`.
Estimate the time for one representative workflow and add setup or queue
time once per worker. The last two values default to zero. Existing machines
use the supplied hourly rate. On-demand workers always use the rate saved
in their cloud profile. Only temporary cloud workers require `--allow-cloud`.
An existing VM can still incur charges while idle.

The following example assumes a local profile named `lab`, a trusted SSH
profile named `desktop` and a temporary cloud profile called `burst`.
Each target should be able to run any of the workflows in this folder.

```bash
chemrefine pool add group --member lab=10 --member desktop=10 --member burst=5,5 \
  --max-workers 12 --max-cpus 64 --deadline-minutes 30 \
  --budget-usd 10 --allow-cloud --strategy cost
chemrefine pool plan group studies
```

Add `--max-gpus N` for GPU work. Unknown GPU capacity contributes zero GPU
slots. The pool charges the selected workers' declared CPU and GPU ceilings
against the batch limits even when individual steps use fewer resources.
Use `--workers N` on both plan and launch to lower the worker ceiling for one run.

### Compare strategies in the CLI

The planner counts how many workflows fit on a worker after setup, within
the deadline and any worker runtime limit. It compares different orders of
assignment by cost, throughput and CPU or GPU use. It also tests individual
destinations and shorter deadlines. A plan must cover every workflow while
respecting the worker, CPU, GPU and estimated spending limits. The search is
a heuristic. When no plan is found, check the limits, queue delays and the
requirements shared by all the workflows.

- **Lower cost** (`cost`) prefers a smaller estimated bill, then fewer workers
  and finally an earlier finish.
- **Faster finish** (`time`) prefers the earliest forecast, then a smaller
  estimated bill and fewer workers.
- The `comparison` shows the other strategy. Only the chosen assignments are
  approved. To change the strategy, save another pool and review it.

For example, suppose the two existing machines above cost zero and the
temporary worker rate is $1.50/hour with a 30-minute runtime limit and ten
minutes of idle teardown. For eight similar workflows, a lower-cost schedule
can put two on each existing machine and four on one temporary worker. Its
forecast is 25 minutes and $1.00. With capacity for six temporary workers,
a faster schedule can finish in ten minutes for $6.00.

!!! warning "Keep spending controls at the provider"
    These are estimates from your rates and timings. No live prices or
    queue lengths are fetched. Temporary workers reserve the full runtime
    plus cleanup allowance at the profile rate, rounded up to cents per
    profile. Startup, storage, network transfers and failures can add charges.
    Neither the deadline nor the estimate limits the provider's bill.
    Use [dedicated credentials](cloud.md#cloud-workers) and check teardown.

## Lifecycle and recovery

Use the same [input restrictions as cloud batches](cloud.md#prepare-and-review).
A batch accepts one complete folder or up to 1,000 independent folders, with
at most 256 workers. Use `dispatch: auto` to make local and Slurm placement
possible. The transfer checks skip incompatible profiles and reject files
outside the expected input layout. Review only [trusted workflows](../internals/security.md).

The pool sizes each new batch from its backlog. Launch rechecks the reviewed
profiles, policy and inputs and stages private copies. A detached controller
records assignment IDs before submitting the work. The worker count is fixed
for that approval. New arrivals require another plan. Temporary workers request
teardown individually after verified collection, with the [idle timer and
recovery limits](cloud.md#recover-existing-workers) still in effect. Local,
SSH and OpenTofu-managed machines remain available until their owner releases
them. Always verify the actual cloud resources.

```bash
chemrefine pool stop RUN_ID
chemrefine pool recover RUN_ID
chemrefine pool status RUN_ID
```

- **Stop** prevents new assignments and subsequent direct jobs. Work already
  sent to a scheduler or remote batch can finish and incur charges.
- **Recover** checks existing child IDs and direct execution journals. It
  leaves unsubmitted work cancelled and never launches replacements. If a
  receipt remains uncertain, check the original host or provider before
  approving another run.
- **Status** reads local records. Each group's `sources` lists the original
  folders in order. Direct jobs retain the global zero-based folder numbers.
  SSH and cloud children renumber their subset from zero. See each group's
  `results` directory and any `child_id` for the returned files.

`pool list` shows saved definitions. `pool remove NAME` forgets a definition
and leaves active work alone. Keep original profiles available for recovery.
Private definitions live under `$XDG_CONFIG_HOME/chemrefine/pools/` and run
records under `$XDG_STATE_HOME/chemrefine/pools/`, defaulting to `~/.config`
and `~/.local/state` respectively. Personal limits apply to one batch.
For shared admission across users, see [Sharing a pool](sharing.md).

## Python

```python
from chemrefine import pool

review = pool.preview("office", "studies")
print(review["assignments"], review["comparison"], review["files"])
print(review["approval"])
```

After inspecting the review, enter its code to start this batch.

```python
run = pool.launch("office", "studies", workers=None, approve=input("Approval code: "))
print(pool.status(run["run_id"]))
```
