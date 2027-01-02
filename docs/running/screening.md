# Catalyst lab

**Research → Catalyst lab** compares local starting geometries. Everything here runs inside the
desktop. The lab changes no calculation, project or builder structure until you explicitly
transfer a candidate. No electronic calculations run on this page.

## Try a ligand screen

1. Choose **Pd / Pt / Ni comparison example**. Starting with square-planar PdCl₂(dppe), the
   example combines three metals, two chelates (dppe and dmpe) and two spin multiplicities (1
   and 3). The 12 hypotheses share six sets of coordinates.
2. Select the Pd–dmpe singlet and **Compare with 1**. Drag either structure to rotate both.
   The pictures fit independently. Compare the maps on their common numerical scale, or
   choose **Set reference** to change the reference for the percentage-point differences.
3. Try the **Ru** example. Choose a carbon-bound H by atom number, retain H and add F and
   CF₃, then choose **Generate and measure**. Turn on **Atom numbers** to identify the H
   in the original structure. Substitution follows its C–H direction. The replacement keeps
   the H row as its attachment atom. Added methyl and trifluoromethyl groups have tetrahedral
   starting angles with a sampled azimuth that maximizes clearance.
4. To use your own structure, commit the coordination sphere in the [3D builder](catalyst.md)
   and choose **Use current catalyst**. For a cluster, choose the active metal before
   opening the lab. The snapshot and the editor are independent. Reload the source after
   changing the builder.
5. Review a candidate and its warnings. **Use in 3D builder** checks the structure again,
   then installs the graph, sites, charge assignments and multiplicity in one undoable edit.
   Previous atom annotations are cleared because ligand exchange can renumber atoms.
   Optimize and check the trial states in the [electronic workspace](electronic-workspace.md)
   before interpreting spin or energy.

## What is varied

Up to 12 structures and 48 state rows may be generated per screen. The active metal and
its assigned oxidation state can change at fixed coordinates. Ligand exchange removes one
whole terminal ligand with one or two atom donors and fits a library ligand of equal
denticity on those rays. The fitter tries available conformers and donor orders using
covalent-radius starting distances. It minimizes the number of clashes, then the fit score.
A carbon-bound H on a retained component can be replaced in the same batch. The **Short**
column counts interfragment pairs closer than 0.65 times the sum of the original RDKit
van der Waals radii, excluding bonded or coordinating pairs. This diagnostic cannot rule
out strain or intraligand clashes.

Changing a ligand charge changes total charge at fixed formal oxidation. A blank spin
list inherits the initial multiplicity, which can be unspecified. Rejected combinations
remain visible with their reasons. Electron parity can rule out a multiplicity but cannot
establish a ground state. The screen makes no prediction of yield, activity or stability.

## Steric maps

The [buried-volume principle](https://www.aocdweb.com/OMtools/sambvca2.1/help/help.html)
measures the volume near a metal occupied by ligand atoms. Here the probe is a 3.5 Å sphere
by default. Select all ligand components bound to the active metal or one component by
site. Metals and free molecules are excluded. The default includes explicit H and uses
unscaled RDKit van der Waals radii. These choices differ from protocols that rescale Bondi
radii, drop H or fix every metal–donor distance. Compare only identical protocols.

The local +z direction follows the selected ideal coordination ray. +x is the first
noncollinear projected template ray and +y is z cross x. A linear frame has an arbitrary
lab-dependent azimuth. The observer looks from +z, with +x right and +y up. Rotating the
3D thumbnail leaves this frame fixed.

For each midpoint in the square xy grid, the calculation clips every atomic interval
to the sphere along z and measures the length of their union. The color shows occupied
length divided by chord length. Percent buried volume is 100 times the sum of occupied
lengths divided by the sum of available lengths. Each quadrant has its own denominator.
Overlapping van der Waals spheres contribute once. The reported resolution check compares
the selected grid with half as many samples along each axis. It is a sensitivity check,
not an error bound. Increase the grid to 120 × 120 before comparing small differences.

Bite angles use actual donor–metal–donor directions. The full cone angle uses the metal
as vertex and the terminal metal–donor vector as a fixed axis. For each ligand atom,
add the angular displacement of its center to arcsin(radius/distance). Double the maximum.
The cone is withheld if an envelope touches the vertex or leaves the forward hemisphere.
This differs from both a standardized Tolman angle and a
[minimum enclosing cone](https://doi.org/10.1002/jcc.23217).

## Formal counts and model fields

The [ionic counting convention](https://chem.libretexts.org/Courses/Ursinus_College/CHEM322%3A_Inorganic_Chemistry/10%3A_Organometallic_Chemistry/10.01%3A_Organometallic_Complexes/10.1.04%3A_Electron_Counting_and_the_18_Electron_Rule)
uses the assigned metal oxidation state, group number and closed-shell ligand charges.
The charge ledger is a consistency check on the supplied assignments. Each ordinary
atom donor contributes two electrons. For a single coordinated face, η² neutral contributes
2, η³ anionic and η⁴ neutral contribute 4, and η⁵ anionic and η⁶ neutral contribute 6.
Review these assumptions for unusual hapticities and noninnocent ligands. The lab withholds
totals for unsupported faces, clusters, oxides and invalid d counts.

For one metal with atom donors, the
[angular overlap model](https://doi.org/10.1351/pac197024020361)
adds a normalized σ projector and two perpendicular π projectors per measured donor
direction in a five-dimensional real d basis. Every donor uses the same eσ and eπ/eσ.
The mean energy is subtracted before diagonalization. The diagram lists energies in
units of eσ and averages orbital character within degenerate levels. Empty sites
contribute zero. For an ideal octahedron at eπ = 0 the triplet lies at −1.2 and the
doublet at +1.8. In an ideal tetrahedron the splitting is 4/3 in the same units.
Arrows fill the lowest available orbitals at fixed multiplicity assuming all unpaired
electrons are metal d electrons. The schematic omits distance dependence, pairing
energies and spin–orbit coupling.

## Export

**Add map to report** copies the selected map and settings to Publication.
**Save comparison** creates a fresh private directory under the chosen folder. It
contains candidate rows in CSV, a zero-based JSON record of all graphs, settings,
diagnostics and field levels, and the selected structure as XYZ. A second CSV contains
the local x and y coordinates and occupancy percentages. The map is also exported as
SVG, PDF and 600 dpi PNG. XYZ omits bonding and site identity. Use the JSON for those.
On supported single-metal structures, the additional `screening.field` files plot the five
model orbital ranks on a common, dimensionless eσ axis. The accompanying CSV reports
level degeneracy, summed d-only occupation when defined and mean orbital character fractions.
These are angular overlap model results. No physical gap or ground state follows from them.
Only a current, reviewed batch can be exported.

## Check the resulting geometry

In **Molecules**, **Monitor** or the Results structure comparison, select two, three or four
atoms in order, or enter their one-based row numbers. **Pin measurement** keeps a distance,
angle or signed dihedral on the canvas while you rotate it. Up to eight readouts can be pinned.
**Add to report** captures the current view and numerical values. Pins track row numbers on
successive frames with matching element sequences. Check correspondence before interpreting
a trajectory, especially for identical atoms. Distances are Cartesian with no periodic wrapping.

**Bond guides** estimates contacts for display from 3D distances and covalent radii. It starts
off for imported XYZ coordinates and monitored output. Existing molecular bond lists are
preserved. A guide neither edits the structure nor supplies bond orders to calculations.
