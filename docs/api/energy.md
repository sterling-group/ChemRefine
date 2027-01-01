# Single-point energies

`cr.energy` computes the electronic energy of **one fixed molecular geometry** and
returns it in hartree. It prepares a private workflow, submits it once and waits
for a checked result. Your XYZ file and its directory stay unchanged. Use
`cr.plan_energy` for a preview without a submission.

See [molecular calculations](calculations.md) for gradients, geometry optimization,
harmonic frequencies and reusable scientific requests.

## Run the water example

The example uses a saved pool called `approved-labs`. Substitute `"here"` to run on
this computer with PySCF available. The name of a pool must already exist. The
API never creates one from the machines on your network.

```python
import chemrefine as cr

result = cr.energy(
    molecule="water.xyz",
    engine="pyscf",
    method="PBE",
    basis="def2-SVP",
    charge=0,
    multiplicity=1,
    provider="approved-labs",
)

print(result.energy_hartree)
print(result.provider, result.run_id, result.converged)
```

To reproduce the bundled reference without supplying your own file, replace
`"water.xyz"` with `cr.water_reference().with_name("step1.xyz")`. You can also
copy the following geometry into a new file called `water.xyz`.

```text
3
water
O  0.000000   0.000000   0.117300
H  0.000000   0.757200  -0.469200
H  0.000000  -0.757200  -0.469200
```

The reference energy is **−76.27200096169335 hartree**, with an absolute tolerance
of **0.000001 hartree**. The reference applies only to this ordered geometry,
neutral singlet, method, basis and four-CPU recipe. A new geometry, even one
stored in a file called `water.xyz`, gets its own study. The API never replaces
the geometry based on its filename or molecular formula.

## Specify the science

- Pass a path to a single isolated XYZ frame in angstrom. Compatible Extended XYZ
  metadata is checked against the requested electronic state. Periodic inputs,
  explicit isotope masses and multiple frames are refused.
- Supply integer `charge` and `multiplicity` (2S + 1). The electron count must be
  consistent with them. No geometry optimization or conformer search is performed.
- The initial CPU engine is `pyscf`. Choose `HF`, `PBE`, `PBE0` or `B3LYP`. Common
  named bases include `STO-3G`, `6-31G*`, `def2-SVP`, `def2-TZVP` and `cc-pVDZ`.
  Method and basis names are case-insensitive. The recipe uses no density fitting.
  For core potentials, custom basis files or additional engine options, use a
  [portable workflow](portable.md).
- Set `cpus` to the required thread count. The default is four. For generated
  studies, full-precision coordinates are passed to the engine through structured
  options, independently of the display XYZ written by the job driver.

## Choose the destination

| `provider` | How ChemRefine selects the worker |
| --- | --- |
| Omitted or `"here"` | Run locally. |
| Saved profile | Use that specific local, SSH or remote Slurm target. |
| Saved [pool](../running/pools.md) | Inspect its members and use the first eligible offer in saved order. Metered and cloud members are excluded from this search. |
| [Registered adapter](provider-sdk.md) | Request the named provider's offer, including a published [institutional service](federation.md). |
| [Live offer](broker.md) | Recheck that specific provider, its binding and the reviewed requirements. |

A pool name expresses which destinations you allow. It does not grant access
to a site. Use unique names across pools, profiles and adapters. An unknown
name, conflicting names, a rejected review or changed inputs stop the call.
The API never silently resubmits to another destination. A federated site can
accept only a study matching its approved input checksum.

## Review or reconnect

The following preview makes no submission. It resolves the provider and creates
a [portable plan](portable.md) using the same scientific choices as `cr.energy`.

```python
import chemrefine as cr

plan = cr.plan_energy(
    molecule="water.xyz",
    engine="pyscf",
    method="PBE",
    basis="def2-SVP",
    charge=0,
    multiplicity=1,
    provider="here",
)
plan.show()
print(plan.id, plan.source, plan.payload_sha256)
```

Use `plan.submit()` once after review. Do not also call `cr.energy` for that
request. Use the plan path when a provider needs explicit approval, a repeat
requires acknowledgement, or Slurm needs a `partition`, `worker_sha256` pin or
custom `allocation`. All normal provider and scheduler checks still apply.

`cr.energy(..., timeout=60)` stops waiting after 60 seconds and leaves the job
alone. Keep the run ID from the timeout or use `cr.jobs()` on the original
controller. Restore the original provider session if necessary, then call
`cr.job(run_id).result()` to retrieve the portable result without another submission.

## Interpret the result

`result.energy_hartree` is a single electronic energy. `result.run_id`,
`result.provider`, `result.job.payload_sha256` and `result.folder` link it to the
execution record, reviewed study and local result files. `result.source_sha256`
identifies the original XYZ file, including its comment. The scientific inputs
also include the engine, method, basis, charge and multiplicity.

For the sealed water calculation the API requires SCF convergence and agreement
with the reference. Other native single points must have a matching electronic
energy row and an explicit convergence verdict. An external service may release
only the energy table. In that case `converged` is `None` when independent
convergence evidence is missing. For studies without a reference, `agrees` and
the reference fields are also `None`.
