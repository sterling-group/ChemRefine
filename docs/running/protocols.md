# Quantum chemistry protocols

In the desktop app, open **Quantum chemistry protocols**. Load one isolated
XYZ structure in Å, or copy the current coordinates from Molecules or the 3D
builder. Include all hydrogens and check charge and spin multiplicity. The
water example is an input example. No calculation runs when it opens.

## Prepare and run a workflow

1. Select **ORCA 6.1**. Choose **Optimize → frequencies → single point**,
   PBE for geometry and PBE0 for refinement. Keep both bases on **auto** for
   the neutral water example. Select a destination with no spaces.
2. Choose **Review inputs**. Inspect the orbital basis, ECP and fitting
   assignments, resource estimate and every template. Select a stage to see
   the actual template and an example rendered through the engine writer.
   ChemRefine supplies the job's geometry path at preparation time.
3. Choose **Save reviewed workflow** and confirm. A new private directory
   contains `input.yaml`, `step1.xyz`, `templates/` and `protocol.json`. The
   latter records the reviewed settings and SHA-256 hashes of the generated
   inputs. Saving or opening the files does not launch them. A review is
   valid once for 15 minutes in the current session.
4. **Open in Builder** or **Open visual workflow**. Check the actual executable
   and target before submission. A local program link or executable lookup
   must also find the sibling `orca_2json` before the editor pins a path.
   Without a match the workflow remains portable and uses the executable name
   by default. Set `executables.orca` to the full chemistry executable path in
   Builder before running. Some Linux desktops use `orca` for a screen reader.
   Check installation, version and license separately.
5. Validate and submit through the existing Builder controls. The initial
   dispatch is local. Review CPU/GPU allocation, partition, scratch and wall
   time before using a scheduler. For a command-line check from the new
   directory use `chemrefine validate input.yaml`.

The composite protocol optimizes one geometry, evaluates frequencies there
and computes the final single point with the selected refinement. Each
step keeps one structure and halts on a reported failure. The engine reads
standalone `Freq` with its single-structure `sp` parser. Imaginary modes require
manual inspection and do not prevent the final single point. Review the
vibrational eigenvectors before making a stationary-point assignment. Keep
thermal corrections associated with the geometry, level and temperature
at which they were evaluated. The editor never substitutes the single-point
energy for the frequency job's Gibbs free energy.

## Method choices

The [ORCA functional reference](https://www.faccts.de/docs/orca/6.1/manual/contents/modelchemistries/DensityFunctionalTheory.html)
and [single-point tutorial](https://www.faccts.de/docs/orca/6.1/tutorials/prop/single_point.html)
describe the method families and auxiliary bases. PBE, PBE0 and B3LYP are
available for all stages. RI-B2PLYP and DLPNO-CCSD(T) with TightPNO are
singlet single-point refinements here. They add the corresponding `/C`
basis. Verify the electronic reference, especially for transition metals.

Auto selection starts with def2-SVP for neutral or cationic geometry and
frequencies, def2-TZVP for DFT single points and def2-TZVPP for correlated
refinements. Anionic structures use the diffuse triple-zeta variants.
These are starting choices. Test convergence and inspect diffuse functions
for your system. Global def2 selection loads the matching potential for
Rb–Rn. The review lists replaced electrons per atom from the
[ORCA basis and ECP tables](https://www.faccts.de/docs/orca/6.1/manual/contents/essentialelements/basisset.html).
Ce–Lu lack the requested diffuse correlation auxiliaries and require a
non-diffuse selection. Heavier elements than Rn are outside this editor.

Choose a [C-PCM solvent](https://www.faccts.de/docs/orca/6.1/manual/contents/essentialelements/solvationmodels.html)
for the electronic stages. Adding explicit waters prepends an
[ORCA SOLVATOR](https://www.faccts.de/docs/orca/6.1/manual/contents/structurereactivity/solvator.html)
step using xTB and ALPB water. It requires xTB support. The full cluster
then undergoes optimization, with vacuum or water as the selected continuum.
Inspect coordination, compare several placements, and use consistent
stoichiometries when comparing energies.

**GPU4PySCF** prepares a gas-phase singlet PBE, PBE0 or B3LYP single point
through Kr. Auto selection uses def2-TZVP. The managed GPU backend, compatible
CUDA hardware and one GPU allocation are required. The generated script uses
[density fitting and GPU conversion](https://pyscf.org/user/gpu.html) and
stops on a failed conversion or unconverged SCF. The editor does not certify
the target machine or install dependencies.

## Analyze a returned job

Open **Analyze output** and load one ORCA output up to 24 MiB. Reported
energy and coordinates come from the same evaluation. Missing verdicts
stay unknown. A missing or incomplete [vibrational table](https://www.faccts.de/docs/orca/6.1/manual/contents/structurereactivity/frequencies.html)
does not establish zero imaginary modes. The convergence plot shows up to
200 samples per series, with independent sample indices. A parsed log is
user-supplied evidence and does not populate the execution cache.

For a final failed SCF verdict, **Review SCF recovery in current plan**
proposes [SlowConv and a higher iteration cap](https://www.faccts.de/docs/orca/6.1/manual/contents/essentialelements/scf.html).
Check the molecule, charge, spin, geometry and printed orbital occupations
first. This proposal uses the current plan, including its coordinates.
It adds the failed log digest to the new protocol and reuses no old wave
function. Review, save and submit separately. Check the converged electronic
state because different convergence aids may reach different solutions.

Offline tests exercise the actual input writers, batch checks, a recorded
ORCA frequency calculation, interrupted output and signed review controls.
They do not establish fresh ORCA energies or GPU performance.
