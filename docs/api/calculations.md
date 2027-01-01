# Molecular calculations in Python

A scientific request describes the molecule and the calculation. The same
request can run on a workstation, go through an approved compute pool or
be reviewed by a registered provider. Change the destination without changing
the molecular input. The initial recipes use CPU PySCF.

## Optimize a molecule and calculate its vibrations

Install the PySCF extra in the worker environment. This example runs **two**
calculations. It uses the bundled water coordinates, so you do not need a
separate input file.

```python
import chemrefine as cr

water = cr.Molecule.from_file(
    cr.water_reference().with_name("step1.xyz"),
    charge=0,
    multiplicity=1,
)
model = dict(engine="pyscf", method="PBE", basis="def2-SVP")
minimum = cr.optimize(water, **model)
modes = cr.frequencies(minimum.molecule, **model)

print(minimum.energy_hartree, minimum.max_gradient_hartree_per_bohr)
print(minimum.molecule.to_xyz())
print(modes.frequencies_cm1)
```

`minimum.request.molecule` holds the initial coordinates. `minimum.molecule`
holds the final geometry with the same atom order, charge and multiplicity.
Passing this value into the next operation preserves the calculated precision.
Calling `cr.frequencies(water, ...)` would analyze the initial geometry.

| Function | What runs | Main outputs |
| --- | --- | --- |
| [`cr.energy`](energy.md) | Single point at fixed geometry | `energy_hartree` |
| `cr.gradient` | Energy and analytic Cartesian derivatives | `gradient_hartree_per_bohr` with one xyz row per atom |
| `cr.optimize` | Cartesian BFGS with analytic gradients | `molecule`, `steps`, energy and final gradient |
| `cr.frequencies` | Analytic Hessian and harmonic analysis | `frequencies_cm1`, `normal_modes`, energy and gradient |

Each call accepts a `Molecule` or an XYZ path. For a path, provide `charge`
and `multiplicity` explicitly. The default is four CPU threads on `"here"`.
Use `provider=` to select a saved profile, a saved pool, an explicitly registered
provider or a live offer. See the [selection rules](energy.md#choose-the-destination).

## Preview, submit and recover

Use a reusable `Calculation` when you want to separate the scientific definition
from execution. This example prepares a plan without starting a calculation.

```python
import chemrefine as cr

request = cr.calculation(
    "gradient",
    molecule="water.xyz",
    engine="pyscf",
    method="PBE",
    basis="def2-SVP",
    charge=0,
    multiplicity=1,
)
print(request.fingerprint)
offers = request.find(cpus=4)
offers.show()
if not offers:
    raise RuntimeError(offers.rejected)
plan = request.plan(provider=offers[0], cpus=4)
plan.show()
print(plan.id)
```

`cr.plan(request, on=offers[0])` also returns a [portable plan](portable.md).
A request can be inspected with `request.study(cpus=4)` to write just the input
files. A plan pins a specific destination, payload and resource layout. For
a remote Slurm study, pass the reviewed `allocation` to `request.plan`.
The sealed water reference has its own [partition and worker checks](portable.md).

After review, save the plan ID and submit once.

```python
job = plan.submit()
print(job.id, job.status())
result = job.result(timeout=300)
print(result.gradient_hartree_per_bohr)
```

For an ordinary local run, `cr.submit(request)` and `request.submit()` are
equivalent shortcuts that return a job. `cr.calculate(request)` and
`request.run()` submit and wait. **Choose one submission path.** A timeout
leaves the original job running. A missing acknowledgement leaves its outcome
uncertain. Never use a new submission to retrieve an existing job.

After restarting Python on the original controller, restore any required
provider session and use the saved ID.

```python
import chemrefine as cr

job = cr.job(input("Saved run ID ").strip())
print(job.status())
result = job.result(timeout=300)
print(result.operation, result.provider, result.energy_hartree)
```

The job intent retains the scientific request before dispatch. Result
collection checks the original normalized inputs, result checksum, atom order,
units, convergence evidence and numerical shapes. A recovered scientific job
returns a `CalculationResult`. Existing workflow jobs keep the portable result
interface. Reopening a checked result does not execute its template.

## Share the science

```python
import json

text = request.model_dump_json()
same = cr.Calculation.model_validate_json(text)
assert same.fingerprint == request.fingerprint
record = json.dumps(result.to_dict(), allow_nan=False)
```

The fingerprint covers the operation, coordinates in angstrom, electronic
state, engine, model and optimization settings. It excludes filenames, source
comments, host choice and CPU count. Coordinates of `-0.0` and `0.0` have the
same scientific fingerprint. The original source digest and staged file
checks still distinguish different bytes. The separate payload digest identifies
the actual staged files, including the worker template. The result digest
identifies the collected output. The JSON record contains molecular data.
Share it only with authorized recipients.

## Interpretation and limits

- `gradient_hartree_per_bohr` is **dE/dR**, with the opposite sign to force.
  Its row order follows `result.molecule.symbols`. Energy is in hartree.
- Optimization uses `max_steps=100` and `gradient_tolerance=0.0003` by
  default. It requires successful BFGS termination and verifies the maximum
  Euclidean norm across the final atomic gradients, in hartree per bohr.
  This is a local stationary-point search. Inspect the final frequencies
  before assigning a minimum.
- Harmonic frequencies are signed wavenumbers in cm⁻¹. Negative values denote
  imaginary modes. The calculation removes rigid translations and rotations,
  leaving 3N − 5 modes for linear molecules and 3N − 6 for nonlinear molecules.
  `normal_modes` contains one mass-normalized N × 3 Cartesian displacement
  array per mode. Examine the gradient at the analyzed geometry. The frequency
  call does not optimize it or apply empirical scaling.
- The initial CPU DFT implementation includes grid response in gradients and
  uses the engine's default analytic Hessian without grid response. Small
  differences from finite differences of gradients can occur. The derivative
  record is bounded to 1 MiB. Normal-mode data grows quadratically with atom count.
- Use the supported [methods, bases and input conventions](energy.md#specify-the-science).
  Optimization and vibrations need at least two atoms. The bundled water
  energy is the only reference with an automated agreement verdict. The API
  preserves missing evidence as unknown.
- Failed convergence, inconsistent geometry and invalid numerical data stop
  the scientific result. Use the existing run ID to inspect failure details.

## Extend the SDK

`cr.calculation_sdk.capabilities()` lists controller recipes. A registered
engine can implement the `ScientificEngine` protocol by declaring
`calculation_operations` and implementing `calculation_recipe`. The latter
validates the model and returns step options and a fixed script template.
The CPU recipe receives the original coordinates in
`options.extra.geometry_angstrom`, with one element label and xyz vector per
atom. Preserve the [script output contract](../developer/adding-an-engine.md)
and the normalized method and basis fields. The engine owns scientific details.
A compute adapter owns deployment, admission and delivery.

For derivative jobs the worker writes `calculation.json` beside its numerical
outputs. Its schema is available as
`chemrefine.calculation_data.CalculationData.model_json_schema()`. Each record
reports operation, ordered elements, positions, energy, gradient, convergence
and engine version. Optimization adds the step count. Vibrations add signed
frequencies and mode displacements. Use `load_study_data(folder, energy_hartree=...)`
from the same module to check the record against a normalized workflow folder.

A [provider SDK](provider-sdk.md) adapter advertises the operations of each
observed engine in `ProviderCapabilities.calculations`.

```python
from chemrefine import provider_sdk as sdk

supported = sdk.CalculationCapability(
    engine="pyscf",
    operations=("energy", "gradient"),
)
# Supply calculations=(supported,) on the provider's observed capabilities.
```

`cr.resources.find(engine="pyscf", operation="gradient", cpus=4)` searches
by capability. Native profiles combine an observed engine with the installed
recipes. A match permits review. It does not establish numerical qualification
for a different molecule or operation. A selected provider is checked again
before submission. The engine, operation, input digest and quote must still
match. No geometry is transferred during discovery.

For a [federated service](federation.md), the site operator reviews the native
study once and publishes its exact manifest. For example, given a reviewed
native gradient plan, use the following in the operator session.

```python
from chemrefine.federation import Publication

service = Publication.from_plan(
    "water-gradient",
    plan,
    memory_gb=8,
    minutes=15,
)
```

This creates a publication definition only. Grant access separately. Keep
the approved input files and the reviewed pin under site control. An
energy-only publication cannot release gradients, optimized geometries or
vibrational modes. A site may release only the canonical data for the
explicitly published operation and its approved inputs. Private checkpoints,
host paths and raw logs remain with the operator.
