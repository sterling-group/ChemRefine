# Molecular modeling

Open **Modeling** from the desktop or the [3D builder](#working-copy). A model contains up to 256 atoms, including hydrogens and solvent.

## Working copy

The first visit copies the current builder molecule. **Load builder copy** refreshes the draft. **Undo** and **Redo** keep up to 40 editing steps in the current window. Use **Sessions** to retain coordinates, site data, the cell and restraint targets between visits. **Use in 3D builder** replaces the builder graph with a finite molecule and clears its assembly layout. Review coordination, charge, multiplicity and the builder warnings before calculating. The builder has its own undo history.

## Build and relax a molecule

1. Open **Draw** and choose **New drawing**. Click to place carbon, then drag from it into blank space to add a second bonded carbon. Drag between existing atoms to join them. Clicking an atom with the draw tool replaces its element and clears its charge and isotope. Use **select** to inspect without editing.
2. The two canvases share atom numbers, connectivity and coordinates. The flat drawing recomputes its layout as you edit. The 3D view places new atoms provisionally. Graph edits clear restraints, spin and imported atom annotations. When extending a saturated molecule, remove the relevant hydrogens first.
3. Choose **Generate 3D** for one connected, chemically valid molecular graph. This creates a new trial conformer with explicit hydrogens. In **Draw**, inspect wedges and CIP labels. Selecting **R** or **S** at a tetrahedral center or **E** or **Z** at a double bond generates another conformer and checks the requested configuration from 3D. Review other stereocenters after every change. A question mark means the assignment is unresolved.
4. In **Edit**, choose **Move atoms** and drag. Hold **Shift** to move in depth. Drag the background to rotate. With **Relax while dragging**, 12-step previews hold the dragged atom fixed. Releasing it requests up to 400 minimization steps with the same pin. **Relax** runs without a drag pin. To move a site exactly, select it and type its Cartesian coordinates.
5. Click two atoms for distance, three for angle or four for signed dihedral. Use the slider or enter a target and choose **Set target**. Reverse ordering refers to the same target. Set up to 12 targets and choose **Relax**. Check the signed differences between actual and target values, along with the convergence message.

The local minimizer uses MMFF94 when parameterized and UFF as a fallback. Both require explicit hydrogen coordinates, reviewed bonding and nonmetal sites. Restraints use harmonic penalties. They can compete with each other and with the force field. They do not transfer automatically to any later calculation. Treat the resulting structures as starting geometries.

## Check symmetry and contacts

Choose **Symmetry**, set the allowed maximum site mismatch in Å and choose **Find operations**. This tests inversion, reflection and C2 through C6 rotations about the geometric centroid. Candidate directions include principal axes, selected site vectors, bisectors and plane normals. Matching uses distinct nearest neighbors and checks isotopes, formal charges and graph topology. The bounded search can miss operations and does not classify the full point group.

**Enforce** projects coordinates onto one selected symmetry by averaging over its cyclic group. The reported vector is the axis or mirror normal in XYZ order. Check the new distances, chirality and restraint residuals. Run the search again to verify the result. Later edits can break the symmetry.

**Close contacts** lists the 20 most severe conflicts. It uses 70% of summed van der Waals radii for nonbonded pairs, with a fallback of the greater of 1.5 Å or 1.4 times the covalent radius where needed. Bonded and 1–3 neighbors use a 0.32 Å floor. These are screening heuristics. Ionic and coordinated structures require manual review.

## Import a periodic cell

Under **Cell**, choose one to six repeats per lattice direction and load one full-occupancy CIF 1.x data block up to 512 KiB. Resolve disorder and isotope substitutions first. The importer expands listed symmetry operations or uses the tabulated space group, defaulting to P1 when unspecified. Verify the setting and site count. Site charges, source labels and bonds are omitted. The cell vectors are in Å. Red, green and blue edges indicate a, b and c.

Close contacts use the minimum image, including each site's nearest periodic copy. Picked measurements are direct Cartesian distances within the displayed coordinates. Periodic sites can be moved manually and exported as an explicit P1 CIF. Editing sites can break the source symmetry. Periodic force fields and transfer to the isolated-molecule builder are unavailable.

## Place solvent and export

**Solvent** adds rigid water or acetonitrile molecules to a finite structure. Choose a count, placement seed and shell width. The sampler picks a solute atom and adds a random offset beyond the contact cutoff, rejecting intermolecular distances below 80% of the summed van der Waals radii. If placement fails, widen the shell or reduce the count. This yields a reproducible starting cluster. Density, hydrogen bonding and equilibrium sampling require separate validation.

**Export** writes into a new private subfolder of an existing local folder. Each file has a JSON sidecar with the submitted geometry. The CPU renderer traces parallel rays against spheres and finite covalent bond cylinders, fits the full model to the current viewing direction and uses direct lighting on white. The PNG is up to 4096 × 3072 pixels. Aromatic bonds use a single cylinder. Cell outlines, coordination guides and measurement overlays are omitted.

Turntable and torsion GIFs sample 36 rigid poses at 640 × 480 pixels. For a torsion, select four bonded atoms around a non-ring single bond. The fourth atom’s fragment rotates in 10° steps. Check for clashes. These presentations contain no time evolution, energy evaluation or dynamics calculation.
