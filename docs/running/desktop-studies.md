# Research studies

Open **Studies** in `chemrefine gui` on a computer with the desktop extras.
The page prepares inputs and reads local [archived results](catalog.md).
It never schedules calculations or contacts a provider.

## Parameter sweep

1. Start with **Load water**, use **From Molecules**, paste XYZ, or choose
   multiple XYZ files with **Import XYZ**. Supply isolated structures in
   ångströms. A file can contain several frames. **From Molecules** copies
   the chosen Cartesian coordinates and elements. Review the atoms, charge
   and electronic state after import.
2. Enter comma-separated choices for each parameter. A first example uses
   `PBE, PBE0` with `def2-SVP, def2-TZVP`, `gas`, charge `0` and
   multiplicity `1`. Water gives four single-point inputs.
3. For a solvent model, enter a label and the static relative permittivity
   at your conditions, for example `gas, trial=20`. The number is illustrative.
   PySCF uses ddCOSMO with that value. The label alone carries no physical
   information. Include a source for solvent settings in your notes.
4. Choose the CPU count per calculation and an existing parent directory.
   **Preview sweep** checks the Cartesian product in memory. Check every
   omission and the required resources. Duplicate input sets are included
   once. Incompatible electron counts, annotated electronic states or
   unsupported mass information can exclude cases.
5. **Create workflows** asks for confirmation and repeats the checks.
   A new private directory contains a `cases.json` manifest and a separate
   `case-0001`, `case-0002`, … folder for each eligible combination.
   Each case includes `input.yaml`, `step1.xyz` and a generated single-point
   template. Only a complete write has a manifest. If interrupted, retain
   any partial files for inspection and prepare a fresh directory.

Open a saved case in **Builder** to review settings, the local execution
target and engine before running. Use [Compute](compute.md) for a different
target. The PySCF environment must be installed separately.
The initial adapter supports CPU HF, PBE, PBE0 and B3LYP with the bundled
basis names accepted by the [energy API](../api/energy.md). XYZ inputs use
the normal workflow's coordinate precision. This input review does not
predict cost or prove convergence, software availability or basis coverage.
The desktop accepts up to 1 MiB of XYZ text, 1,500 atoms per frame, 1,024
combinations and 64 MiB of generated inputs per sweep.

## Benchmark a method

Archive completed runs in **Results** first. Choose an archived run, step
and energy field under **Benchmarks**. A comparison uses two observations
within that step. Set **From**, **To** and the signed reference difference
in kcal/mol. Give a case name, method column and source with conditions.
The calculation uses **To minus From**. A positive error means that the
calculated difference exceeds the supplied reference.

Add a comparison, change the selected run or step, and repeat for another
method. Use one unique column for each method and settings combination.
Each case must have the same reference, citation, elemental and isotope
composition, charge and spin. Check the chemical identities, units,
thermodynamic model, temperature and standard state yourself. This is
particularly important for user-supplied experimental references.

Select **Compare methods** to rebuild the heatmap from the archived
revisions. Select a cell to inspect its evidence. Blank cells have no
data. Each column gives mean absolute error, root mean squared error
and mean signed error over its own available cases. Compare rankings
only on matched sets. Review missing convergence evidence. Failed,
carried or missing values cannot supply a difference. Up to 100 pairs
can be reviewed in one session. The comparison worksheet is temporary.

## Rank conformers

Select a step with observations of the same isolated molecule and check
their atom order before confirming. ChemRefine sorts eligible observations
by increasing energy. Each is rigidly fit to the nearest existing
representative using all atoms, with no reflection, element permutation
or symmetry correction. A structure within the RMSD cutoff joins
that representative's cluster. Otherwise it starts another cluster.
The first member is the lowest-energy representative. This is a
greedy assignment, with archive order breaking equal-energy ties.

Failed evaluations, missing energies and recorded imaginary modes are
omitted. Check any missing convergence or frequency evidence separately.
The table preserves source frame numbers and reports distances in
ångströms. A single Boltzmann weight is assigned per representative
with equal degeneracy. The chosen temperature only controls weighting.
Do not interpret electronic-energy weights as physical populations.
Use compatible Gibbs energies at the appropriate temperature and
conditions for an equilibrium estimate. The calculation accepts up to
128 observations and 25,000 total atoms in one step.

## Notebook and supporting information

Open **Notebook & SI** and select a revision and step. Save findings,
hypotheses, source details and literature citations with **Save entry**.
These timestamped notes stay in the local data directory outside the
immutable archive. They are private to this computer. Save before
switching sources or closing the app. Append corrections as new entries.

**Preview SI** assembles the recorded method fields and saved notes.
After review, **Save SI files** creates a new private folder with:

- `methods.txt` — recorded method details, identifiers, saved notes and
  user-supplied citations. Check any incomplete fields against original
  outputs and verify citations before publication.
- `energies.csv` — frame numbers, status and available energies in
  hartree. Missing or failed values are blank.
- `structures.xyz` — the isolated geometries in archive order, in
  ångströms. Frame numbering starts at one.
- `evidence.json` — full step metadata, source IDs and available atom
  correspondence, with the notebook entries.

The export uses one selected step of up to 2,000 structures and 100,000
atoms. Review the text, coordinates, identifiers and notes before sharing.
No draft becomes a publication automatically.
