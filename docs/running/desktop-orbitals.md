# Frontier orbitals in ChemRefine Desktop

In **Orbitals**, open the nicotinamide example to compare the highest occupied molecular
orbital (HOMO) with the lowest unoccupied molecular orbital (LUMO). The
example includes a geometry, the complete orbital table and two signed
[orbital surfaces](desktop-visuals.md). Opening it works offline without
a calculation engine. You can also [import energies](frontier.md) from
an existing calculation.

The vertical separation is the LUMO energy minus the HOMO energy, taken
from the same calculation and spin channel. Interpret it as a separation
of one-electron levels. An absorption energy, fundamental gap or redox
potential requires a different calculation. The two colors of a surface
indicate opposite signs of the orbital amplitude. Reversing the overall
sign produces an equivalent orbital.

## Calculate a small molecule locally

1. Use the [3D builder](sketch.md) to prepare a geometry with explicit hydrogens. Check
   the atom positions and total formal charge. The calculation uses those
   nuclei at their current positions in vacuum. If you need a relaxed
   geometry, optimize it first.
2. Check the multiplicity. A closed-shell singlet uses restricted orbitals.
   A higher multiplicity uses separate unrestricted alpha and beta
   orbitals. A spin channel needs an occupied level and a vacant level
   for a gap and its pair of surfaces.
3. Select HF or PBE and a basis. STO-3G is a minimal basis for quick
   inspection. Use def2-SVP to reproduce the example. The [local CPU
   backend](../engines/installing.md) is optional. Reviewing the settings
   checks its availability and the basis size without running the
   self-consistent field calculation.
4. Confirm the reviewed calculation within five minutes. The confirmation
   applies once to that geometry, electronic state and method. Changes
   require a new review. The worker returns results only after convergence.
   A timeout or failed convergence requires another manual review.

Each preview runs on this computer in a temporary directory, with a limit
of two CPU threads, 90 seconds and 64 SCF iterations. It uses a 1,024 MB
engine memory target. Actual resident memory can be higher. There is no
cluster submission, automatic installation or remote fallback.

The preview accepts 1–24 atoms from H through Ar, 1–120 electrons, up to
240 basis functions, charge −4 to +4 and multiplicity 1–7. Each interatomic
distance must be 0.30–12 Å. A larger basis may be needed to include an
empty level. Convergence alone does not establish the ground state or the
accuracy of a method. Compare structures using the same method and basis.

## Reproduce the nicotinamide example

Pin up to six spin-specific gaps for comparison during a session. Changing
the structure clears the linked diagram. Pins retain their original labels.
The figure export from an example or local run includes the exact coordinates
in ångströms, solver version, method, basis, charge and multiplicity in
`frontier.json`. The desktop checks the table against its original record
before attaching this information. Imported tables carry their own source
digest and do not inherit the geometry in the builder.

The example is a calculated gas-phase single point on a force-field
geometry. The package contains the exact input coordinates in ångströms,
including hydrogens, in `frontier-example.json.gz`. To inspect those
coordinates and the zero-based orbital table without starting a worker,
run this in the ChemRefine environment.

```python
import gzip
import json
from importlib.resources import files

path = files("chemrefine").joinpath("data/frontier-example.json.gz")
sample = json.loads(gzip.decompress(path.read_bytes()))
graph = sample["graph"]
print(len(graph["symbols"]))
print("nicotinamide charge=0 multiplicity=1 units=angstrom")
for atom, xyz in zip(graph["symbols"], graph["positions"], strict=True):
    print(atom, *xyz)
print(sample["result"]["table"])
```

To reproduce the calculation, use that XYZ geometry with charge 0,
multiplicity 1 and PBE/def2-SVP. The original run used PySCF 2.15.1,
restricted Kohn–Sham orbitals and SCF tolerance `1e-9`. The 15 atoms
contributed 64 electrons and 156 basis functions. The table lists
occupations and energies in Hartree. Multiplying energy differences by
27.211386245988 converts them to eV.

| Quantity | Calculated value |
| --- | ---: |
| Total energy | −416.1941446423 Ha |
| HOMO, index 31 | −0.2057807827 Ha |
| LUMO, index 32 | −0.0836984375 Ha |
| HOMO–LUMO gap | 3.3220298481 eV |

The displayed fields come from the same converged coefficient matrix.
PySCF `cubegen.orbital` sampled each column on a 80 × 80 × 80 grid with a
4 bohr margin on each side. The displayed digits document this calculation.
Small numerical differences across systems, and changes of orbital phase,
are expected.

For the original geometry, RDKit 2026.09.3 parsed `NC(=O)c1cccnc1` and
added explicit hydrogens. ETKDGv3 embedded one conformer with random seed
17 on one thread. MMFF94s converged within a limit of 1,000 iterations.
The coordinates were centered at the unweighted centroid and rotated
onto the right singular vectors of the centered coordinate matrix in
descending order. The amide nitrogen sets the positive signs of X and Y.
The right-handed cross product sets Z. The reference environment used
Python 3.12.3, NumPy 2.5.5 and SciPy 1.18.1.
