# Local electronic structure calculations

Use a reviewed structure from the [3D builder](sketch.md) or
[Catalyst](catalyst.md). Include all hydrogen positions, check the formal
charges and identify the spin states worth testing. The local solver takes
the nuclei in their original order, their Cartesian positions in ångströms
and the total charge. Bond lines, ideal sites and π centroids are editing
aids. They do not add nuclei or impose geometric restraints.

## What to compare

- **Single point** solves the electronic structure at the supplied geometry.
  Compare multiple multiplicities here for a vertical energy difference.
- **Geometry optimization** starts each multiplicity independently from
  the same input. Compare endpoints for an adiabatic electronic energy
  difference between those particular stationary structures. Check for a
  change of bonding, fragment separation or convergence to different
  conformers.
- **Magnetic coupling** uses the same geometry for the aligned reference
  and every broken-symmetry calculation. Relaxing the determinants
  separately would mix structural relaxation into the exchange estimate.

The state search compares the selected multiplicities, with one initial
guess per multiplicity. It can miss other orbital occupations, electronic
solutions of the same spin, competing geometries and lower states outside
the selection. An internally stable determinant can still describe an
excited configuration. Verify close rankings with another method, basis
and starting geometry. Strongly correlated cases can require a
multireference calculation.

## Methods and limits

Review checks that the CPU engine can build the selected atomic basis
before any self-consistent field (SCF) iterations. The calculation uses
the reviewed engine version. It runs in temporary storage on the local
computer with up to two CPU threads and a 30-minute limit for the entire
set. The engine memory target is 2,048 MB. Process memory can exceed
that target. Smaller models and shorter searches are useful for checking
the setup.

| Setting | Treatment |
| --- | --- |
| Electronic method | HF, PBE, PBE0 or B3LYP in PySCF |
| Spin treatment | Restricted for ordinary singlets, unrestricted for other multiplicities and all exchange determinants |
| Basis | STO-3G where supported through Kr, def2-SVP or def2-TZVP |
| Heavy elements | Rb–La and Hf–Rn use matching def2 effective core potentials. Ce–Lu and heavier elements beyond Rn are outside this solver's scope. |
| DFT integration | Grid level 3, including grid response in nuclear gradients |
| SCF | Energy tolerance `1e-9` Hartree, up to 100 iterations per geometry |
| Local size | Up to 120 atoms and 1,200 atomic orbital basis functions |
| State search | Up to eight different multiplicities, each from 1 to 21 |
| Exchange | Two to four selected magnetic centers, up to eight sign patterns |

The review records the number of explicitly treated electrons separately
from the total electron count. For example, the def2-SVP calculation
for a Ru²⁺ ion has 42 electrons in total. Its effective core potential
replaces 28 electrons, leaving 14 explicit electrons. The solver checks
that every required potential was applied.

STO-3G is a minimal basis for initial checks. The calculations here
describe isolated molecules without spin–orbit coupling, empirical
dispersion, solvent, vibrational or thermal corrections. SCF convergence
does not demonstrate the accuracy of a functional or a spin assignment.

## Geometry and convergence

The worker uses analytic nuclear gradients and a Cartesian inverse BFGS
update. Select frozen atoms before reviewing the job. Their coordinates
stay fixed, and the maximum force uses only movable atoms. The optimizer
limits **every trial displacement to 0.20 Å per atom**. It checks the
whole segment for atom pairs approaching closer than 0.30 Å and halves
the step when necessary. Armijo backtracking tests for sufficient energy
decrease, with up to 12 trial lengths per step.

The first calculation uses the engine's default guess. Each geometry
trial projects the density of the last accepted structure onto its own
basis. This can aid continuity but cannot guarantee that the calculation
follows one electronic state. Inspect changes in spin and geometry.

The trajectory contains the initial geometry and accepted steps only.
Live SCF energies can be intermediate values. A failed SCF, a nonfinite
gradient, a failed line search or exhaustion of the step budget above
**0.02 eV/Å** maximum force leaves that state unranked. Partial trajectories
remain available when an individual state fails and the worker completes.
A force threshold alone cannot distinguish a minimum from a saddle point.
Check frequencies separately when that distinction matters.

## Spin diagnostics

An optional internal stability calculation checks the final orbital
solution within its chosen restricted or unrestricted space. An unavailable
check is reported as unknown. A minimal basis with no occupied-to-virtual
rotations can have this outcome. Internal stability does not test all
symmetry-breaking pathways.

At fixed geometry, an internal instability can trigger up to two additional
SCF solves per determinant within the same time budget. Each uses the proposed
orbital rotation and the original occupations. ChemRefine checks the electron
counts for each spin block. It retains a new solution only when the SCF
converges and lowers the total energy by more than the SCF tolerance. It
then repeats the stability check. Diagnostics and orbital tables refer to
the retained determinant. The record includes the initial energy and the
number of attempted restarts. A persistent instability or an unavailable
requested check excludes the row from ranking, even after the energy drops.

The geometry optimizer only diagnoses stability at the endpoint. Changing
orbitals there could invalidate the forces. Repeat the calculation from a
suitable geometry or electronic guess if this check fails. Disabling the
stability check disables all orbital-rotation restarts.

For exchange, select a local spin for each center. The solver stores
these choices as twice-spin integers.
The worker first solves the fully aligned determinant. It separates the
excess occupied alpha space from the paired orbitals by singular value
decomposition of the occupied alpha–beta overlap. Within the excess
space it selects orbitals with high weight on the reversed centers in a
symmetrically orthogonalized atomic basis. Transferring their density from
alpha to beta seeds the target spin projection. All patterns start from
the same aligned reference. A failed reference prevents the dependent
attempts.

The SCF is free to change the initial localization. Inspect the signed
Mulliken spin populations and the expectation of S². Broken-symmetry
determinants can mix total spins. The label derived from the projection
is not a measured multiplicity. A collapsed solution can satisfy the SCF
tolerance while failing the magnetic analysis. The exchange parameters
depend on the local-spin assumptions and the mapping, especially for
delocalized electrons or noninnocent ligands.

## Quick checks

For a small geometry check, use neutral H₂ with centers at (0, 0, 0) and
(2, 0, 0) Å. Select HF/STO-3G, multiplicity 1 and freeze the first atom.
With a budget of 30 steps the second atom should approach approximately
(0.712, 0, 0) Å without passing through the first atom.

For an exchange check, start again at 2 Å and use both hydrogen atoms
with local twice-spin 1. Compare the aligned and opposite signs at the
fixed geometry. In a PySCF 2.15.1 HF/STO-3G check, the signed populations
were approximately (+1, +1) and (+0.980, −0.980). This checks the
initialization and sign convention. It does not establish the accuracy of
an exchange model for a catalyst.
