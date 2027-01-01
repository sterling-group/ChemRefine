# Build a transition metal catalyst

Open **Home → Build a catalyst** or select **Catalyst** in the
[3D builder](sketch.md). The editor models one to eight transition metals
with up to eight ligand sites per center and up to 256 physical atoms in
the assembly. Its output is a structural hypothesis for inspection
and further calculation. A good site fit alone cannot establish binding,
stability, mechanism or spin state.

Choose **Electronic structure** on a committed model to [optimize, compare
spin states or estimate magnetic exchange](electronic-workspace.md).
For multiple centers see [multinuclear assemblies](multinuclear.md).
Use **Bridge** for [shared donors and spanning ligands](bridges.md) and
**π Face** for [haptic groups](hapticity.md). The [file exchange guide](coordination-files.md)
explains how to retain these assignments.

## Start with an open site

1. In **Centre**, choose **[Fe(N4Py)]²⁺** from the starter complexes.
   The preview shows an octahedral template with five Fe–N contacts.
2. Choose **Use complex**. The pentadentate N4Py ligand leaves site F
   open opposite the central amine. Use **Shell only** to isolate the
   donor atoms. Toggle **Polyhedron** and **Sites** independently.
3. In **Ligands**, select **Water**, pick F and choose **Preview placement**.
   Check the distance and any warnings. Select **Attach ligand** to accept
   the sixth contact. The net charge should remain +2.
4. In **Inspect**, select the water ligand and choose **Replace**. A
   chloride instead gives a formal charge of +1. Check the preview before
   accepting. **Undo** restores the previous occupancy and geometry.

The iron structures here are generated examples. For a different starting
point choose PdCl₂(dppe), cis-RuCl₂(bpy)₂, [Fe(bpy)₃]²⁺ or [Ni(en)₃]²⁺.
The single metal preview and the examples replace the current structure
only when accepted. Changing tools before acceptance discards that trial.

## Create a coordination sphere

Choose a metal, formal oxidation state and geometry. Select **Use centre**
to begin placing ligands. Letters on the canvas correspond to ideal site
directions. Open circles are vacancies. Filled markers identify assigned
donors. Amber marks selected sites. Dashed teal bonds connect actual donor
positions to the metal. The polyhedron is an overlay and contributes no
atoms, bonds or energy.

| Site count | Templates |
| --- | --- |
| 2 | Linear, bent (120°) |
| 3 | Trigonal planar |
| 4 | Tetrahedral, square planar, piano stool (three legs and one cap) |
| 5 | Trigonal bipyramidal, square pyramidal |
| 6 | Octahedral, trigonal prismatic |
| 7 | Pentagonal bipyramidal |
| 8 | Square antiprismatic |

For an octahedron, A–D run around the equator with E and F axial.
A–C, B–D and E–F are opposite. Choose adjacent sites for a typical small
chelate. To compare positional isomers, place two monodentate ligands at
A and B for cis or A and C for trans. Explicitly choose the donor sequence
for an unsymmetrical chelate. Geometry matching never reflects a ligand.

## Choose the ligand and its binding mode

- **Library** contains [ligands with one to six donors](ligands.md).
  Search by name, formula or abbreviation and filter by denticity.
- **SMILES** accepts one free ligand. Enter `NCCN`, select **Find atoms**
  and pick N1 and N4, in that order, for a bidentate example.
- **Structure** uses the most recent free molecule you brought into Catalyst
  or one MOL/SDF record. The free ligand needs reviewed bonds, explicit
  hydrogens and sensible 3D coordinates. Select **Pick donors in 3D**,
  click atoms in order, then return to the metal. A supplied 3D conformation
  retains its internal distances. Check the generated geometry for a 2D input.

Select open sites in donor order. Leave the sequence blank to rank open
assignments, or select a prefix to anchor the first donors. Enter a common
metal–donor distance or comma-separated distances in ångströms in donor
order. Default targets use sums of covalent radii as initial estimates.
They do not account for oxidation state or spin. Prefer well-supported
distances for the particular complex.

## Interpret a placement

The search screens donor separations against ideal site separations. It fits
up to 96 combinations of conformers and ordered assignments. The candidate
list shows up to six alternatives, prioritizing distinct orders. Symmetry
can give equivalent candidates. This is a bounded search and does not
enumerate all conformers or stereoisomers.

One donor anchors to a site. Two donors keep their chord length while
approaching the requested metal distances. Three or more use a rigid
least-squares fit with a proper rotation. For one or two donors the search
samples rotation at 15° intervals. **Ligand roll** adjusts the selected pose
around the metal–donor axis or donor–donor axis. Existing scaffold coordinates
stay fixed. Attachment never runs a quantum calculation or a cluster job.

Compare the donor RMSD to target sites, measured distances and bite angles.
Screening penalizes geometric mismatch, adverse substituent orientations
and close contacts. The score is geometric and has no energy units. Close
contacts depend on approximate radii. Direction heuristics do not locate
lone pairs. Treat any warning as a reason to try an alternative placement.
Very short overlaps and invalid graphs cannot be accepted.

## Inspect, exchange and export

In **Inspect**, click a group to highlight it. **Remove** frees every site
of that ligand. **Replace** reserves the released sites for a new fit, which
can use a different denticity. Changes take effect together after confirmation.
Pinned measurements on retained atoms follow renumbering. Select a donor or
site pair in the tables to measure it on a committed structure. The angle RMS
is the root-mean-square deviation of all measured donor pair angles from
their assigned ideal angles, in degrees.

**Charge & spin** assigns the metal formal charge and optional multiplicity
(2S + 1). Net charge includes all ligand charges. The displayed d count is
formal group-number bookkeeping where applicable. The parity check only
rules out inconsistent assignments. The builder never infers the ground
state. Declare a multiplicity before **Use in Molecules**, which sends
coordinates, charge and spin for workflow preparation. The quick orbital
solver is limited to H–Ar. Use the appropriate electronic-structure workflow
and [import its orbital energies](frontier.md) when available.

- **Save structure** writes V3000 MOL and SDF with directed donor-to-metal
  bonds, XYZ coordinates and a sketch record. Use SDF for declared
  multiplicity. XYZ alone cannot preserve ligand connectivity or donor identity.
- **Save site report** records measured distances and angles in separate
  CSV files, plus a JSON graph, site vectors, assignments and charge.
  CSV indices start at one. JSON indices start at zero.
- **4K PNG** captures the displayed view. The accompanying graph retains
  the complete structure even in shell-only mode.

Reopen a 3D SDF in the builder. Choose **Catalyst**, select the correct
geometry and use **Match current complex to template**. Inspect the proposed
assignment before accepting it. This aligns ideal directions to supplied
coordinate bonds without moving atoms. Symmetry can change site letters
and the imported components receive generic names.

Keep disconnected counterions separate and assign the total spin explicitly.
For an imported cluster, inspect the suggested templates and change each
one individually under **Metals**. Generic organic
force-field scans and fragment substitutions operate on free ligands.
See the [RDKit dative bond model](https://www.rdkit.org/docs/RDKit_Book.html#dative-bonds)
and the [IUPAC definition of denticity](https://goldbook.iupac.org/terms/view/D01594).
