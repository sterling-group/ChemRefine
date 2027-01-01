# Compute provider SDK

Use `chemrefine.provider_sdk` to connect a lab service to the
[resource broker](broker.md). The provider implements one synchronous
Python protocol. Researchers use [portable plans and jobs](portable.md)
to review a quote, submit a workflow and retrieve results.

## Try the lab adapters

**Install and load only trusted code.** A provider runs inside your Python
process with your account's access. Review its source, credentials and data
handling before connecting it to a study. From the repository root, use
the Python environment that will run your notebook.

```bash
python -m pip install -e ".[pyscf]" ./examples/lab_provider
python -c 'import chemrefine as cr; print(cr.providers.available())'
```

`cr.providers.available()` reads installed entry point metadata without importing
the adapters. `sdk.plugins.names()` lists registrations in this process.
`cr.providers.load(name)` imports the selected package, calls its zero-argument
factory and registers the returned object.

Both factories require a [completed and collected water reference](providers.md#check-an-existing-water-result)
on this controller. They use the latest matching native receipt, excluding
jobs they created. They support only the sealed CPU PBE/def2-SVP single point.

| Entry point | Factory | Required native evidence |
| --- | --- | --- |
| `demo-local` | `chemrefine_lab:demo_local` | A run on `here` |
| `demo-slurm` | `chemrefine_lab:demo_slurm` | A remote Slurm run with a pinned worker and cached final accounting |

In a notebook, load just the providers you intend to contact. The example
below uses the local one. To search both, also load `demo-slurm` and use
`provider=["demo-local", "demo-slurm"]`. Slurm review contacts the cluster.

```python
import chemrefine as cr
from chemrefine import provider_sdk as sdk

adapter = cr.providers.load("demo-local")
offers = cr.resources.find(
    provider="demo-local", engine="pyscf", cpus=4, memory_gb=8, qualified=True
)
offers.show()
if not offers:
    raise RuntimeError("Inspect offers.rejected before continuing")
plan = cr.plan(cr.water_reference(), on=offers[0])
plan.show()
print(plan.id, plan.destination, plan.provider_review.quote)
```

Keep `provider=` separate from `on=` and `pool=` in a search.
Select the offer explicitly. If several Slurm partitions match, pass one
of `offers[0].partitions` as `partition=` to `cr.plan`. A failed review or a
changed quote stops submission. ChemRefine never switches providers
silently. Review the file names, resource limits, destination, price and
expiry before submitting.

## Bind qualification to a provider

For an external provider that has already completed and returned a sealed
water result, pass its portable ID explicitly. The controller checks the
deployment identity, observed worker fingerprint, input and result manifests,
convergence evidence and reference tolerance from the stored run.

```python
verified = cr.resources.find(
    provider="lab",
    runs={"lab": previous_provider_run_id},
    qualified=True,
    engine="pyscf",
    cpus=4,
)
```

Only use a provider run ID under the same registration. A provider bridging
an existing native profile can instead declare its `profile` and `run_id`
and supply the matching native qualification. ChemRefine verifies that
evidence against the controller's original receipt. Qualification applies
only to the exact reference payload. It cannot establish general accuracy
or certify every program offered by a service.

## Approve one submission

Save `plan.id` before calling `submit`. Each row below describes an
alternative for the same plan. Calling one of these methods can start work.

| Quoted amount | Approval |
| --- | --- |
| Zero | `job = plan.submit()` |
| Positive | `job = plan.submit(max_cost_usd=5.00)` accepts a quote up to USD 5 |
| Unknown (`None`) | `job = plan.submit(accept_unknown_cost=True)` requires separate consent and no USD ceiling |

The examples report unknown cost. Check the account terms independently.
The ceiling gates the quote and cannot limit the provider's final invoice.
If `plan.repeat` is true, inspect the previous match first. Add
`acknowledge_previous=True` only to approve a distinct repeat.

```python
print(job.id, job.status())
result = job.result(timeout=900)
print(result.energy_hartree, result.converged, result.agrees)
```

After a disconnect, use the original portable ID, controller and state
directory. `job.status()` reads local records. After restarting Python,
restore the same registration and deployment identity before contacting
the provider again. If a poll returns `unknown` after a confirmed active state,
recovery reports an error and preserves the last confirmed state. Check the
same run ID again when the provider can report its status. For a scientific
job, the saved provider request must still match its engine and operation.

```python
import chemrefine as cr

job = cr.job(input("Saved portable ID ").strip())
print(job.status())
cr.providers.load("demo-local")  # Load the original trusted adapter.
print(job.recover())
```

The lab adapters return the native portable ID as `provider_job_id`.
If a newer native reference has changed the factory's identity, restore
the original `chemrefine_lab.LabProvider(profile, run_id, identity)` with
`cr.providers.register` under the same alias. Use the original qualification
run ID for this constructor. Recover an uncertain submission by ID.
Creating another plan can duplicate the calculation. A polling timeout leaves the job
alone. For a provider implementing `sdk.Cancellable`, use
`job.cancel(confirm=True)` only to cancel a known active job. Recheck
the receipt until cancellation is confirmed. The lab examples omit this
optional method.

See [scientific operations](calculations.md#extend-the-sdk) for declaring calculation
capabilities, checking numerical results and publishing an approved study.

## Implement an adapter

Set `api_version = sdk.API_VERSION` (`chemrefine.provider/1`) and give
`identity` a stable, public deployment identifier. Keep secrets and local
paths out of identifiers and reports. Use `cr.providers.register("lab", adapter)`
to register a trusted object, or publish a factory in `pyproject.toml`.

```toml
[project.entry-points."chemrefine.providers.v1"]
demo-local = "chemrefine_lab:demo_local"
demo-slurm = "chemrefine_lab:demo_slurm"
```

The implementation in `examples/lab_provider/chemrefine_lab/__init__.py`
illustrates these calls.

| Method | Contract |
| --- | --- |
| `capabilities()` | Return one `sdk.ProviderCapabilities` with a current observation. Live searches require an observation less than 15 minutes old. ChemRefine independently verifies any claimed qualification against local receipts. |
| `quote(request)` | Read a `QuoteRequest` with a 20-hex-character `run_id`, `payload_sha256`, relative `files`, `requirements` and optional `partition`. No file contents are supplied. Return a `Quote` with the same ID and digest, a public `quote_id`, UTC epoch seconds in `expires_at`, `cost_usd`, `currency="USD"` and `repeat`. Keep all terms identical on recheck until expiry. The quote request includes the effective job CPU requirement and any larger known memory demand from the workflow. |
| `submit(submission)` | Check the reviewed request, quote, repeat acknowledgement and payload. Persist an exclusive mapping from run ID to provider job before dispatch. Reject conflicting reuse and never dispatch a second time for the same ID. Return a `Receipt`. |
| `status(run_id)` | Return a `Receipt` with the same run ID, input digest and stable `provider_job_id`. A lost acknowledgement must be recoverable by run ID alone. |
| `results(run_id)` | Return the complete result tree as framed `bytes` using `sdk.pack_results`. |
| `cancel(run_id)` | Optional. Request cancellation of the original attempt and return its observed receipt. |

Receipt states are `queued`, `running`, `complete`, `failed`, `cancelled` and
`unknown`. Only `complete` carries a mandatory `result_sha256`. The controller
checks the transfer before reporting local completion.

Use the SDK helpers to encode the portable file stream. This example
shows the steps inside an adapter across submission and collection.

```python
# At submission, use a fresh destination under private storage.
sdk.unpack_inputs(submission, root)
study = root / "000000"

# After successful execution, keep the original inputs byte for byte.
digest = sdk.result_digest(root)  # Bind this to the complete receipt.
body = sdk.pack_results(root)  # Return these bytes from results(run_id).
```

The tree contains one numbered folder, `000000/`, with `input.yaml` and
all reviewed files. Preserve those files alongside `success`, a `status`
file containing `0` and `outputs/steps.csv`. The stream pairs a JSON
`[relative_path, byte_count]` line with each file's raw bytes and ends
with a `[]` line. Use the manifest digest from `result_digest`. Hashing
the entire byte stream produces a different value.

## Check compatibility

Using the reviewed notebook plan, check one request without invoking
`submit`, `status`, `results` or `cancel`.

```python
report = sdk.check_provider(adapter, plan.provider_review.request)
print(report.model_dump_json(indent=2))
```

This checks the protocol, identity, capabilities, broker match, partition
and one quote. The adapter can contact its service for those reads.
The offline tests use fake providers for lost replies, repeated IDs,
cancellation and corrupted results.

```bash
python -m pytest tests/test_provider_conformance.py tests/test_provider_runs.py
```

Synthetic checks exercise the protocol. To demonstrate live execution, separately approve a
small reference run and verify the collected result and native accounting.

## Python reference

::: chemrefine.provider_plugins.ComputeProvider

::: chemrefine.provider_plugins.ProviderPlugins

::: chemrefine.provider_conformance.check_provider

::: chemrefine.provider_conformance.ConformanceReport
