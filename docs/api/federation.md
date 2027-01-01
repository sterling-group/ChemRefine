# Share a compute service between institutions

A lab can let a collaborator review a **specific published workflow** over
SSH. The operator chooses the study, worker, account, allocation and grants.
The collaborator chooses a service and uses the [provider SDK](provider-sdk.md)
to review it. The examples below stop at review. They do not start a calculation.

The collaborator needs a local copy of the approved inputs. ChemRefine compares
the normalized input checksum with the publication. The federation channel
carries the checksum and request IDs. The lab runs its own copy. No member
workflow files, executable commands, native job IDs or credentials are accepted
in the protocol.

## Operator setup

Use a dedicated service account, trusted execution profiles and a private local
filesystem with reliable SQLite locking. Keep the ledger, inputs, environment,
worker receipts and launcher under operator control. Site templates execute
code. Review every template and all inputs before publication.

The example publishes the [CPU water reference](portable.md). Choose an
existing, completed **native** reference run on the serving account. Its
20-character ID identifies the evidence for this publication. The operator
can use a local machine, an SSH workstation or a remote Slurm cluster. The
cluster requires its verified worker, partition and final accounting.

Run the following setup once from an **operator-only** Python session. Choose
an unused ledger directory. Initialization refuses to replace existing state.

```python
from pathlib import Path
from chemrefine.federation import Institution, Ledger, Limits, Publication

native_id = input("Completed native reference ID ").strip()
water = Publication.water("water", native_id)
ledger = Ledger(Path.home() / "lab-ledger")
ledger.initialize()
site = Institution("chem-lab", ledger, (water,))

shared = Limits(concurrent=2, total_jobs=10, cpu_minutes=600)
member = Limits(concurrent=1, total_jobs=2, cpu_minutes=120)
site.grant(None, "water", shared, hours=24)
site.grant("member-7", "water", member, hours=8)
print(site.usage(None, "water"))
print(site.usage("member-7", "water"))
```

The first grant applies to the entire service. The second applies to the
authenticated member. **Both must be active.** These grants allow review.
The first expiry ends access. The operator can reopen the same
`Ledger` and `Institution` without repeating initialization or reissuing grants.

| Decision | Conditions |
| --- | --- |
| Review | Both grants allow another allocation. A quote reserves no capacity. |
| Submit | The operator explicitly enables execution with `Institution(..., allow_submit=True)`. Both grants set `submit=True`. The member approves a current executable quote. |
| Inspect status | The original owner and both original grant revisions still match. Exhausting a quota does not block status. |
| Release results | Status access is valid and both grants set `results=True`. This is independent of submission permission. |

A water admission charges **60 CPU-minutes** to both quotas, calculated as
4 CPUs × 15 minutes. Each admission takes one concurrent slot in each scope.
These are admission limits. On a workstation, they do not impose a physical
walltime or memory limit. On Slurm, the site also reviews the actual single-node
allocation. Charges remain after failure or cancellation. A shorter run
does not refund unused minutes.

## Bind the authenticated member

The administrator binds each authenticated SSH identity to one fixed command
with a stable member name. The server must enforce this mapping, restrict the
account to that command and disallow other shell access, forwarding and
caller-controlled environment or startup files. Never interpolate a client
command into the server arguments. Do not share one member name across users.

The repository example `examples/federation_site.py` reads the exact
`SSH_ORIGINAL_COMMAND` value `chemrefine-federation-v1` solely to check the
protocol. **The server supplies all arguments**, including `--principal`.
The example has no ledger initialization, grant or revocation commands.
It reserves standard output for the protocol.

Here is an example of the fixed server command. Substitute the operator's
absolute paths and the same native ID used above. The site administrator
configures this command separately. The example makes no SSH configuration
changes.

```text
/srv/lab/venv/bin/python -I -B /srv/lab/examples/federation_site.py --ledger /srv/lab/lab-ledger --institution chem-lab --principal member-7 --service water --reference-run NATIVE_RUN_ID
```

This starts one review-only session per SSH connection. Only an operator
choosing to enable execution would add `--allow-submit` to the fixed command
and issue both submit grants. Keep these settings off for a preview.

## Review from a member notebook

Use a trusted, host-key-verified SSH alias saved as a literal `Host` entry
on the client. Replace `lab-gateway` with that alias. The institution name
must match the operator's public name. Use a local registration name that
is free in your Python process.

```python
import chemrefine as cr
from chemrefine import provider_sdk as sdk
from chemrefine.federation import Partner, SSHConnection

with SSHConnection("lab-gateway") as connection:
    partner = Partner("chem-lab", connection)
    for listing in partner.catalog():
        print(listing.service, listing.allow_submit, listing.allow_results)
    adapter = partner.provider("water")
    sdk.plugins.register("lab-water", adapter)
    try:
        offers = cr.resources.find(provider="lab-water", engine="pyscf", cpus=4, memory_gb=8)
        offers.show()
        if not offers:
            raise RuntimeError("Check the listing, access and available quota")
        plan = cr.plan(cr.water_reference(), on=offers[0])
        plan.show()
        print(plan.id, plan.provider_review.quote.review_only)
    finally:
        sdk.plugins.unregister("lab-water")
```

The client sees one published service slot. The site handles native profile
selection and scheduler settings. Keep the institution, service, registration
name and original run ID. The provider identity binds the publication, private
deployment settings, authenticated member and both grant revisions. A change
to that binding invalidates the old selection.

A quote belongs to its open session and expires after at most ten minutes,
or sooner when a grant expires. Closing this example's connection discards
the review. To submit at an execution-enabled site, review the plan and save
its ID **inside the same session**. Only after approval, use
`plan.submit(accept_unknown_cost=True)`. The service makes no price promise.
If `plan.repeat` is true, inspect the prior match with the operator before
adding `acknowledge_previous=True` for a deliberate repeat. Review-only quotes
cannot be submitted.

## Verify a returned result

A site can use its private qualification evidence to check a publication.
Its listing describes the offer. The member's first search therefore omits
`qualified=True`. An independent client check needs a previously collected
provider result and a matching current deployment. For the water reference,
pass `runs={"lab-water": saved_id}` and `qualified=True` in a later
`cr.resources.find` call within a fresh registration. This checks the retained
result and reference agreement. It does not attest to the site's hardware.

The release contains only normalized inputs the member already knows,
success markers and a single electronic energy in hartree. The water
reference additionally includes a minimal convergence line, checked against
the energy and reference tolerance. The native output tree, raw logs, paths,
scheduler accounting and execution journal stay at the site. The entire
packed release must fit within **1 MiB**. Treat every published input as
visible to authorized result recipients.

## Reconnect without submitting again

After a disconnect, reopen the original controller and state directory.
Use the same authenticated account and listing. The following example checks
the original job and can collect an authorized result. It creates no plan.

```python
import chemrefine as cr
from chemrefine import provider_sdk as sdk
from chemrefine.federation import Partner, SSHConnection

saved_id = input("Original portable run ID ").strip()
job = cr.job(saved_id)
print(job.status())
with SSHConnection("lab-gateway") as connection:
    adapter = Partner("chem-lab", connection).provider("water")
    sdk.plugins.register("lab-water", adapter)
    try:
        if adapter.listing.allow_results:
            print(job.recover())
        else:
            print(adapter.status(saved_id).state)
    finally:
        sdk.plugins.unregister("lab-water")
```

The local status can lag behind the site. If an acknowledgement is lost,
inspect the same ID. A replacement request can duplicate work. Never infer
completion from a closed connection, timeout or empty queue.

## Operator reconciliation and revocation

The site records a durable hold **before** contacting the native executor.
Unknown outcomes retain their slots. The next authorized status check
reconciles the native job. Only confirmed `complete`, `failed` or `cancelled`
outcomes release concurrency. A terminal result may still require separate
scientific verification.

Keep the original service key with private operator records before changing
a publication. In the original operator session, read an admission by owner,
service key and member's portable ID.

```python
import chemrefine as cr

key = site.key("water")
request_id = input("Member's original portable run ID ").strip()
record = ledger.operator_lookup("member-7", key, request_id)
native = cr.job(record.native_id)
print(record.state, native.status())
```

If necessary, the operator can use `native.recover()` on this same attempt.
Check the original identity and authoritative terminal record before calling
`ledger.finish("member-7", key, request_id, confirmed_state)`. Do not release
uncertain holds. Keep these administrative operations out of the SSH handler.

Use `site.grant("member-7", "water", None)` to revoke one member or
`site.grant(None, "water", None)` to revoke the service-wide grant.
Expiration, replacement and revocation invalidate prior access. They do not
cancel running work, release holds or erase usage for the same service key.
Regranting access creates a new revision and does not restore access to old
receipts. The operator can still reconcile them with the original key.

## Publish gradients, optimizations and vibrations

Use [the scientific SDK](calculations.md#extend-the-sdk) to pin a generated study with
`Publication.from_plan`. Each operation has its own publication and grant scope.
A derivative release includes only the checked numerical record and the minimal
energy table alongside the approved inputs and success markers. The 1 MiB
federation limit applies to the entire release.

## Publish a custom CPU single point

Start from a separate, reviewed study in a service-owned directory. Use
one XYZ geometry, exactly one step numbered `1`, explicit `operation: sp`,
`max_cores` equal to the published CPU count and `max_gpus: 0`. Require
one portable job and a single finite electronic energy row. Include the
required templates and header. The 1 MiB release limit includes all the
normalized inputs and the result. Allow 2 KiB of headroom for the result
when preparing the input bundle. This publication has no water qualification.

Prepare a native plan on the intended service profile and review its normalized
files and payload checksum. For remote Slurm, supply a matching
[allocation](portable.md#use-your-own-study). Record the approved checksum
separately. Never recompute the pin automatically whenever the service starts.

```python
from pathlib import Path
from chemrefine.federation import Institution, Publication

source = Path("/srv/lab/studies/approved/input.yaml")
approved = input("Previously reviewed normalized payload SHA-256 ").strip()
study = Publication(
    name="study-v1",
    profile="here",
    source=source,
    payload_sha256=approved,
    engine="pyscf",
    cpus=4,
    memory_gb=8,
    minutes=15,
)
catalog = Institution("chem-lab", ledger, (water, study))
```

The operator must grant the new service separately and serve the updated
catalog through a trusted fixed command. The bundled forced-command example
serves only water. On the member side, use the same approved study in
`cr.plan`. A changed template, seed or normalized configuration changes
the payload and stops review. The custom energy table conveys no independent
SCF convergence or scientific accuracy claim.
