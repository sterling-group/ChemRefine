# Example lab provider

A small installable package exposes two adapters for the sealed CPU water
reference. Use the same Python environment as the SDK checkout. Install the
checkout first, then run this from the repository root.

```bash
python -m pip install ./examples/lab_provider
```

The factories use a previously completed, collected and qualified native
water run on the current controller. `demo-local` looks for the built-in
`here` target. `demo-slurm` uses the saved cluster profile, verified worker
and allocation history. No credentials are stored in this package.

## Review without submitting

```python
import chemrefine as cr
from chemrefine.provider_sdk import plugins

print(plugins.available())
adapter = plugins.load("demo-local")
offers = cr.resources.find(provider="demo-local", engine="pyscf", cpus=4, qualified=True)
offers.show()
if offers:
    plan = cr.plan(cr.water_reference(), on=offers[0])
    plan.show()
```

Loading executes the selected package. Only load providers you trust.
Capabilities and quote review can make live connections. To review a cluster,
use `demo-slurm` in both calls, and supply a matching CPU partition to
`cr.plan`. The reference requests four CPUs, 8 GiB and 15 minutes on Slurm.

## Approve and recover

The example has no price data. To run after review, call
`plan.submit(accept_unknown_cost=True)`. A distinct Slurm repeat also requires
`acknowledge_previous=True` after checking the prior result. The quote expires
after at most ten minutes. Only the provider's own sealed workflow executes.

Keep `plan.id` before approval. To reconnect, load the same adapter on the
controller and call `cr.job(saved_id).result()`. The provider job ID is the
underlying native ChemRefine run ID. Query its status for the Slurm job number.
A private mapping survives restarts and prevents an uncertain handoff from
causing a second submission. If newer native evidence changed the factory's
identity, explicitly register the original `LabProvider(profile, run_id,
identity)` under the original alias. This example does not support cancellation.
