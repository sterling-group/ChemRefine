# Prepare a study on the desktop

Start from **Home** in ChemRefine Desktop. You can inspect examples, prepare
structures, map a workflow and read saved results offline. Opening a project or
creating a study does not run a calculation.

## Choose a goal

1. Select a scientific objective. **Home** shows the roles involved and an
   example where one is available. Select a role to see the records it needs,
   its units and its outputs.
2. Choose **Prepare molecule** for a single-point energy, geometry optimization
   or conformer screen. For more specialized tasks, explore a library example
   or the role catalog. A goal can involve software that needs a separate
   installation or license.
3. To inspect an existing study choose **Open workflow…** and open its YAML.
   **Recent jobs** reads this device's saved receipts. Its display can lag a
   scheduler. Use [Jobs](desktop-tools.md) to reconnect to a known run.

## Inspect a molecule

Choose **Molecules → Load water** for a small example. For your own input use
**File**, **SMILES** or **Paste XYZ**. The import accepts UTF-8 XYZ, extended XYZ,
MOL and SDF files up to 4 MiB. The viewer supports isolated molecules with at
most 1,500 atoms per frame, 500 frames and 25,000 atoms in total. Use your
original data in Builder for periodic systems.

- SMILES and two-dimensional MOL or SDF drawings generate a 3D starting
  geometry with explicit hydrogens. Three-dimensional MOL and SDF files
  keep the atoms and coordinates supplied. Check that all required hydrogens
  are present before starting a calculation.
- The viewer draws connections from MOL, SDF or SMILES. XYZ and extended
  XYZ show atoms only. Neither distances nor the visible connections set
  bond orders for a calculation.
- Drag to rotate. Use **Labels**, **+**, **−** and **Fit** to inspect crowded
  regions. Select atoms in sequence in the view or the read-only table to
  measure a distance, angle or signed dihedral. Coordinates and distances
  are in ångströms. Angles are in degrees. To change a structure, import
  another file, paste revised XYZ or enter a new SMILES string.
- Set the total charge and multiplicity. Where absent, the viewer suggests
  the lowest multiplicity consistent with electron parity. Determine the
  physical state independently. Check any new geometry and all frames for
  clashes and the appropriate electronic state.
- **Play frames** steps through the imported coordinates. Select **Use all
  frames** only when every frame has the same atom order, charge and spin.

Choose an existing **Save in** folder or leave it blank for your home folder.
**Export XYZ…** creates a uniquely named file. **Create and open in Builder**
requires a new study folder. Both write plain XYZ with the elements, coordinates,
charge and multiplicity. Preserve the original file for atom identities,
bond orders, masses, isotope labels and other annotations.

## Inspect the workflow map

Find tasks by scientific name, such as **Single-point energy** or
**Localize orbitals and extract integrals**. A workflow can use the same
task more than once. Saved YAML retains the task identifiers for compatibility.

Open **Builder → Workflow map**. Node numbers show workflow order. Arrows
represent actual record links. Separate nodes may have no shared record.
Select a node to inspect inputs, outputs and current status. Drag a source to
a later compatible role or choose **Connect from here**, then the destination.
Choose the record and **Connect record**. **Disconnect** clears dependent
review evidence. **Undo** reverses the latest role edit if the draft still
matches. **Configure** returns to the selected role in Builder.

Choose **Check plan** and resolve any missing inputs. A valid record handoff
does not establish that the software, license or compute is available. Some
roles describe external work or local review. Review **Apply to steps** before
saving. Generated studies start with local CPU dispatch, four cores and no
GPU. Configure software paths and target settings for your own environment.
See the [connection guide](compute.md) for other targets.

## Execute only trusted inputs

The native Builder shows a review before starting a saved workflow. The
review covers the action, selected target, budgets, YAML, seed inputs,
declared option files, templates and scheduler headers. The approval expires
after five minutes and is single use. A change to a reviewed input requires
a fresh review. An embedded credential warning asks you to remove the value
before proceeding.

This check cannot find every secret or validate imported scripts, programs or
dynamically loaded files. Check their provenance before execution. Keep the
study private and stable while the worker runs. For a remote or cloud workflow
use that target's own transfer and cost review. If an acknowledgement is lost,
inspect existing job records before considering any new run.

## Compare results

In **Results**, archive a completed study or select an archived revision.
Select a step and an observation. Use **Pin structure**, then choose another
observation, step or revision. The pin stays in memory for the desktop session.
**Unpin** clears it. Select **Copy to Molecules** to reuse an isolated geometry
without modifying the archived result.

The energy selector switches between electronic energy, Gibbs energy,
enthalpy and energy with zero-point correction when recorded. Absolute
energies use Hartree. Relative energies use kcal/mol or kJ/mol and subtract
the lowest included value in the selected series. The comparison reads
**current minus pinned** in the selected units.

- The curve preserves missing points. Carried values, explicit failures,
  nonconverged rows and incompatible compositions are omitted. Missing
  convergence metadata still requires review.
- The difference requires matching element and isotope counts, cell, periodic
  axes, charge, multiplicity, software, operation, method fields and step
  fingerprint. Check all method and thermodynamic assumptions yourself.
- A path follows its recorded point indices, including repeated indices.
  The other modes use archive or selection order. Playback is a sequence of
  recorded structures, without physical time interpolation.

See [scientific evidence](catalog-capture.md) for provenance limits and
[project versions](team-gui.md) for sharing or restoring a workflow.

## Build a reaction energy diagram

Open `chemrefine gui` on your computer, then choose **Results → Reaction
diagram**. This workspace reads [archived results](catalog.md). It never
submits calculations. If the list is empty, use **Archive a run** first.

1. Choose a run, step and structure. **Add state** adds one archived observation.
   Add the reactant, transition state, intermediates and product in order.
   For a run on another catalog page, use the search and page controls below.
2. Edit the labels and check each role. Drag a state number or use the arrows to
   change its position. Click a level in the diagram to inspect its geometry,
   energy and source. **Replace selected** keeps its label and role.
3. Choose electronic energy, Gibbs energy, enthalpy or energy with zero-point
   correction. Choose kcal/mol, kJ/mol or hartree. All three scales show
   differences. The first state defines zero.
4. **Duplicate** a path to compare alternatives with the same endpoints.
   Select a different archived structure, click the alternative transition
   state and choose **Replace selected**. Each of the three paths holds up
   to twelve states. With separate zeros, each path starts at its own first
   state. Compare changes within each path, especially for different catalysts.

The forward barrier is the selected transition state's energy minus the
immediately preceding reactant or intermediate. The path change is final
product minus initial reactant. A user-assigned role is a hypothesis. Inspect
imaginary modes in [Builder](../workflow/builder.md#the-structure-pane)
and check connectivity, convergence and thermodynamic conditions before
interpreting a barrier. Dashed segments show the chosen order and do not
establish a continuous reaction trajectory.

Each level needs an evaluated energy in the chosen field. Failed or carried
values are excluded. A comparison requires matching element and isotope
counts, cell, periodicity, charge, multiplicity, software and recorded
method fields within a reference group. Different step fingerprints or
operations require explicit review under **Step compatibility**. This
cannot waive those other checks. Represent each state by one complete
observation. The diagram cannot sum separate fragments or apply
concentration, temperature or standard-state corrections for you.

## Overlay structures

From a reaction diagram, select any state after the first and choose
**Overlay with first state**. Alternatively, use **Results → Structure overlay**
and choose **Set reference** and **Set comparison**. You can also use
**Overlay pair** with a pinned and current structure in Archived results.

ChemRefine fits the comparison onto the reference using an unweighted
translation and proper rotation. It never mirrors the molecule. Both
structures must be isolated, with at most 1,500 atoms. Automatic matching
requires corresponding atom IDs from the same verified source frame.
Otherwise check the atom pairs and enter the comparison row numbers in
reference order. For example, `1, 3, 2` pairs the first atom with the first
and swaps the second and third. Confirm the mapping after inspecting the
structures. Equivalent elements alone cannot establish atom identity.

Use **Fit atoms** to focus on a rigid core, and **Measure pair** to follow
a particular distance. Use reference rows starting at 1. The figure shows
the all-atom and fit RMSD, the largest shift and any requested distance
change in ångströms. Measurements use 3D coordinates. Drag to rotate or
use the sliders. Connection lines are distance guides. For readability,
arrows highlight up to 12 visible shifts and labels cover up to 32 atoms.
The CSV records every displacement.

## Save a publication figure

Review the figure and any evidence notes, choose an existing folder and
click **Save figure**. Select editable SVG, vector PDF, 600 dpi PNG or
all three. A new private folder also contains numeric CSV data and a
JSON record with the archive references, settings and measurements.
The CSV observation index starts at zero. Atom numbers start at one.
Check the JSON before sharing it because it includes identifiers and,
for overlays, molecular coordinates. The desktop verifies the selected
records again before saving. Export before closing the session to keep
your work.
