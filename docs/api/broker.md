# Find a provider for a workflow

Use `cr.resources.find()` to see which compute profiles meet your
requirements. You choose an offer, review the workflow on that destination
and decide whether to submit. Searching leaves the workflow on your computer.

## Search this computer first

```python
import chemrefine as cr

offers = cr.resources.find(engine="pyscf", cpus=4, memory_gb=8)
offers.show()
```

**By default, `find` inspects this computer live.** To inspect remote
machines, pass a saved profile name, an ordered list of names or
`pool="lab"` for a [saved pool](../running/pools.md). Choose either `on`
or `pool`. A pool search inspects its members and enforces its CPU and GPU
ceilings, including when checking the workflow. It skips metered members
and existing cloud VMs as offers. Select those profiles explicitly to
review them. Pool timing estimates and scheduling preferences do not
rank the offers. For a comparison without contacting workers,
[search a saved snapshot](#search-a-saved-snapshot).

An offer means the reported hardware, software and profile limits met
your filters. It gives no reservation, queue guarantee or billing quote.
ChemRefine preserves the selected order without ranking by speed or price.
It never provisions a temporary cloud worker during this search.

The broker requires observations for the requested resources. On Slurm, a
single node must satisfy all hardware filters. For example, two nodes with
four CPUs each cannot fill an eight-CPU request. A busy node can still
match if its partition accepts queued work. Each row in `offers.rejected`
gives the provider's `name` and its `reasons` for exclusion.

## Require evidence from a completed calculation

Suppose you have run the bundled CPU water reference on your Mac and on a
cluster saved as `Ganymede2`. On the controller that submitted both jobs,
find the [portable run IDs](providers.md#check-an-existing-water-result).
Use the 20-character IDs from the collected results. Keep the Slurm job
number for the scheduler.

```python
local_id = input("Local portable run ID: ").strip()
cluster_id = input("Cluster portable run ID: ").strip()

offers = cr.resources.find(
    on=["here", "Ganymede2"],
    runs={"here": local_id, "Ganymede2": cluster_id},
    engine="pyscf",
    cpus=4,
    memory_gb=8,
    qualified=True,
)
offers.show()
if offers:
    first = offers[0]
    print(first.name, first.partitions, first.requirements)
    print(first.provider.qualification)
```

The IDs in `runs` pin the evidence used for each profile. With
`qualified=True`, ChemRefine uses the newest water receipt for each
selected profile without an explicit ID. If that receipt is incomplete
or fails verification, the search excludes that provider. It never falls
back to an older result. You can review the other receipts and pass a
specific ID.

`qualified=True` defaults to `pyscf-water`. Supplying `scope="pyscf-water"`
also requires evidence even when you omit `qualified`. This reference covers
a four-CPU PySCF water single point. It cannot qualify a GPU, another
molecule or a different workflow. The engine version
observed today can postdate the run. If a report is missing, inspect the
existing run before considering a new calculation. For a first run, use
the [portable reference guide](portable.md#review-a-local-calculation).

## Choose an offer and review the plan

After inspecting the list, choose an offer by index. The example uses the
first match. If it is the Ganymede 2 cluster, choose an eligible partition
explicitly when several match. The qualified reference supplies the pinned
worker digest.

```python
if offers:
    selected = offers[0]
    options = {"partition": "cpu-preempt"} if selected.name == "Ganymede2" else {}
    plan = cr.plan(cr.water_reference(), on=selected, **options)
    plan.show()
```

When the first live offer needs no extra settings,
`offers.plan(cr.water_reference())` also prepares a plan for that offer.
Live offers expire after 15 minutes. ChemRefine rechecks the selected
profile, worker, resource limits and any required evidence during review
and again at submission. A failed check stops the operation. ChemRefine
never switches to the next provider automatically.

| Requirement | What to check before submitting |
| --- | --- |
| `engine`, `engine_version` | The installed software must support the actual workflow and method. |
| `cpus`, `memory_gb` | A hardware match describes capacity. The CPU minimum also applies to the planned job layout for each step. |
| `gpus`, `accelerator` | Match GPU counts to the workflow. Model filters are for inventory only. Portable planning rejects a model-specific offer. |
| `partition`, `walltime_minutes` | Slurm only. Check the partition and allocation. The water reference uses four CPUs, 8 GiB, zero GPUs and 15 minutes. |
| `qualified`, `scope` | Inspect the specific workflow and run behind the evidence. Only the CPU water reference is supported. |

Workstation memory is measured in decimal GB. Slurm compares the requested
memory against each node in GiB to match its allocation units. A
`walltime_minutes` request requires a partition that can accommodate it and
an allocation with **exactly** that requested duration. Use 15 minutes for
the water reference. Workstations cannot enforce this limit.

Review the files, destination, resource settings and any charges before
calling `run = plan.submit()`. A previous Slurm match requires explicit
review and `plan.submit(acknowledge_previous=True)` for a distinct repeat.
If you lose a response, [reconnect by ID](portable.md#submit-once-and-reconnect).

## Search a saved snapshot

Read a trusted [provider registry export](providers.md#compare-snapshots-from-different-computers)
or a combined snapshot. This example uses only the JSON file. Results reflect
the evidence recorded at export time. An export from offline discovery
alone contains declared limits. Use a snapshot that already includes
[worker observations](providers.md#inspect-selected-workers) and, for
`qualified=True`, verified water results.

```python
from pathlib import Path

from chemrefine.broker import ResourceBroker, ResourceRequirements
from chemrefine.providers import ProviderRegistry

registry = ProviderRegistry.model_validate_json(Path("providers.json").read_bytes())
request = ResourceRequirements(engine="pyscf", cpus=4, memory_gb=8, qualified=True)
matches = ResourceBroker(registry).find(request)
matches.show()
```

Offline offers are read-only. For execution, return to the original
controller and request a fresh live offer. A combined name such as
`mac:here` describes a row in the report and grants no access to the Mac.

From the repository root, run the same offline comparison with the example
script. Omit `--qualified` to compare hardware and software alone.

```bash
python examples/resource_broker.py providers.json --engine pyscf --cpus 4 --memory-gb 8 --qualified
```

## Python reference

::: chemrefine.resources.find

::: chemrefine.broker.ResourceRequirements

::: chemrefine.broker.ResourceBroker

::: chemrefine.broker.Offers

::: chemrefine.broker.Offer

::: chemrefine.broker.Rejection
