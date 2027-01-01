# Discover and qualify compute providers

Use `cr.resources.discover()` to list this computer and saved compute
profiles. Start offline to see which profiles you can inspect. Discovery
never submits work, provisions cloud workers or chooses a destination.

```python
import chemrefine as cr

registry = cr.resources.discover()
registry.show()
print(registry["here"].resource.cpus)
```

Each entry in `registry.providers` describes one provider. Its `resource`
holds the configured limits. Use [workflow fit](resources.md#inspect-a-saved-workflow)
to compare a specific input with those limits. A configured hourly rate
(`configured_hourly_usd`) is a planning input. A missing rate means the cost
is unknown. Confirm prices, billing and permissions separately.

## Inspect selected workers

Pass `live=True` with an explicit profile name or list. Replace `Ganymede2`
with the name from your [saved compute profiles](../running/compute.md).
Remote checks use those profiles' SSH settings. No workflow inputs are sent.

```python
registry = cr.resources.discover(on=["here", "Ganymede2"], live=True)
for provider in registry.providers:
    print(provider.name, provider.status, provider.issue)
    if provider.observed is not None:
        print(provider.observed.engines)
        print(provider.observed.partitions)
```

| Status | What the registry knows |
| --- | --- |
| `declared` | The profile supplies limits without a live observation. |
| `observed` | The worker returned a snapshot of its environment. |
| `unreachable` | Inspection failed. Read `issue` for a brief diagnostic. |
| `on_demand` | The profile describes a temporary cloud worker. Discovery leaves it unprovisioned. |

For a workstation, `observed` can include CPU, memory and GPU details.
For Slurm, inspect the partition rows. Several rows can describe overlapping
nodes. ChemRefine omits the login host's capacity. Finding an engine package
or executable alone cannot establish that a calculation will succeed.
A snapshot gives no guarantee of free capacity, queue time or license access.

## Check an existing water result

On the computer that submitted the calculation, find a completed portable
run for the intended profile. This step reads only local receipts.

```python
for job in cr.jobs():
    if job.water:
        print(job.profile, job.id, job.status()["state"])
```

Use the 20-character portable ID from a run whose results have already been
collected. Keep the Slurm job number for scheduler inquiries. The following
call inspects the named worker and verifies the local evidence in place.
It raises `ConfigError` if qualification fails.

```python
run_id = input("Portable water run ID for here: ").strip()
check = cr.resources.qualify(run_id, on="here")
print(check.scope, check.energy_hartree, check.engine_version, check.environment_at_run)
```

To check several profiles in one inspection, supply one ID per profile in
`runs` with `live=True`. Both receipts must be on this controller.

```python
cluster_id = input("Portable water run ID for Ganymede2: ").strip()
registry = cr.resources.discover(
    on=["here", "Ganymede2"],
    live=True,
    runs={"here": run_id, "Ganymede2": cluster_id},
)
for provider in registry.qualified_for("pyscf-water"):
    check = provider.qualification
    if check is not None:
        print(provider.name, check.run_id, check.energy_hartree)
```

`qualified_for("pyscf-water")` returns providers with passing evidence for
the bundled **CPU water single point**. ChemRefine checks the run identity,
input and output evidence, four-core run log, explicit SCF convergence and
agreement with the PBE/def2-SVP reference within 0.000001 hartree. Slurm
also requires the pinned worker and locally saved final accounting.
An energy match alone is insufficient. If the Slurm calculation has finished
and its results are collected but accounting is missing, use the original
controller to read the final accounting record. This may contact Slurm
and cache a matching completed record locally.

```python
from chemrefine import slurm_results

report, _ = slurm_results.report(cluster_id)
print(report["allocation_accounting"])
```

An empty response means that final accounting is still unconfirmed.
The qualification call itself never contacts Slurm for accounting.

When one provider fails a check, the registry keeps the other rows.
Inspect `issue` for `probe_failed` (worker inspection failed),
`engine_not_observed` (no current PySCF version) or `evidence_rejected`
(the run could not be verified for this profile).

The engine version comes from the current inspection and can postdate the
run. A value of `worker_wheel` in `environment_at_run` identifies a recorded
ChemRefine worker build. With `unrecorded`, that evidence is absent.
Neither value establishes that all dependencies are unchanged. Qualification
covers this run only. GPU calculations, other methods and larger systems
need their own validation.

If results are missing, [reconnect to the original run](portable.md#submit-once-and-reconnect).
Discovery and qualification never recover jobs. If no prior run exists,
review the [reference workflow](portable.md#review-a-local-calculation)
with `cr.plan(cr.water_reference(), on="here", min_cpus=4).show()`.
Submission is a separate decision.

## Compare snapshots from different computers

Export each registry with `registry.model_dump_json(indent=2)`. Review
profile names, hardware, rates and run IDs before sharing. Given two trusted
JSON exports, load them into a read-only combined view.

```python
from pathlib import Path
from chemrefine.providers import ProviderRegistry

mac = ProviderRegistry.model_validate_json(Path("mac.json").read_text(encoding="utf-8"))
quac = ProviderRegistry.model_validate_json(Path("quac.json").read_text(encoding="utf-8"))
combined = ProviderRegistry.combine(mac=mac, quac=quac)
print(combined["mac:here"], combined["quac:here"])
```

The prefixes distinguish profiles with the same name. Combining snapshots
does not grant access, recheck receipts or create targets for `cr.plan`.

## Try the example

From the repository root, the first two commands stay offline. The last
command opts in to inspection of this computer only.

```bash
python examples/provider_discovery.py
python examples/provider_discovery.py --json
python examples/provider_discovery.py --live here
```

Add `--run here RUN_ID` to the last command to check a collected result.
For multiple profiles, list each name after `--live` and repeat `--run`
once for each result you want to check.

## Python reference

::: chemrefine.resources.discover

::: chemrefine.resources.qualify

::: chemrefine.providers.ProviderRegistry

::: chemrefine.providers.ProviderCapabilities

::: chemrefine.provider_probe.Observation

::: chemrefine.provider_evidence.Qualification
