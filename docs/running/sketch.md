# Build a molecule in 3D

Open **3D builder** in ChemRefine Desktop. Start with a sketch or import a single
molecule. The editor handles up to 256 atoms including visible hydrogens. You
can inspect an unfinished drawing and correct its valence before generating
coordinates. These operations run locally and submit no jobs.

## From a structure to a first geometry

Try the SMILES `NC(=O)c1cccnc1` for nicotinamide. Check that the formula is
C₆H₆N₂O, the formal charge is zero and the ring contains one nitrogen.
Look at the amide carbonyl to confirm which bond is double.

- **SMILES** and two-dimensional **MOL** or **SDF** inputs get an initial 3D
  conformation with explicit hydrogens. Use a single record, with concrete
  elements and ordinary single, double, triple or aromatic bonds.
- A three-dimensional **MOL** or **SDF** record keeps its supplied coordinates.
  Check formal charges and stereo against the original. Keep the source file for
  SDF properties, field annotations and enhanced stereo groups.
- **XYZ** or **extended XYZ** supplies coordinates in ångströms. Use one
  isolated frame without a periodic cell. A net charge in the comment line
  cannot identify the charged atoms. Assign their formal charges explicitly.

XYZ starts without bonds. If you request distance guides, the builder proposes
a single bond for each distance greater than 0.32 Å and less than 1.18 times
the sum of the covalent radii. Nearby atoms can be nonbonded. Check every
connection, bond order and charge before accepting the graph. Pay particular
attention to multiple bonds, ionic contacts and metal centers.

## Choose how to change the geometry

Drag to orbit, scroll to zoom and Alt-drag to pan. **Draw** places the chosen
element on a click. Drag from an atom to form a bond or click an existing
bond to change its order. Use **Move** with Shift to move an atom in depth.
Select a non-ring bond and type a length to translate its second fragment
as a unit, preserving the fragment’s internal geometry. Ring bonds stay
locked against this operation. **Measure** takes two, three or four atoms
in sequence for a distance, angle or dihedral. Undo and redo keep up to
60 edits in this session. Save a structure before closing the window.

- **Generate 3D** rebuilds one connected molecule from its bond graph. RDKit
  adds missing hydrogens and uses ETKDGv3 with seed 42 and up to 12 embedding
  attempts. This replaces the coordinates and keeps the existing atom order.
  The result is a trial conformer. An unspecified stereo center can acquire a
  particular configuration in that trial.
- **Clean** relaxes the current geometry with MMFF94 or, when MMFF94 lacks
  parameters, UFF. Add hydrogens first. Check the reported force field and
  any convergence warning after the 250-iteration limit. A connected molecule
  with at least two atoms is required.
- Adding hydrogens makes implied ones visible. Removing hydrogens keeps
  isotopically distinct, mapped or structurally necessary hydrogens. The
  formula includes implied H even when the view contains fewer atoms.

After dragging atoms, inspect the isomeric SMILES. The builder reads stereo
from the displayed geometry, so moving atoms through a plane can invert a
center. Editing the topology also invalidates imported bracket and atom-map
metadata. Recheck radicals, unusual valences and protonation. Choose the spin
state separately when preparing a calculation. RDKit checks cannot establish
stability or identify a ground state.

## Export a reviewed draft

Review the final graph and choose an existing destination folder. The desktop
checks that the coordinates and topology still match your review. Fix
invalid valence, unconfirmed connectivity or atoms less than 0.32 Å apart
before exporting. Each export creates a new private folder with four files.

| File | Contents |
| --- | --- |
| `molecule.mol` | V3000 structure with atom and bond data |
| `molecule.sdf` | The same structure as one SDF record |
| `molecule.xyz` | Visible atoms only, coordinates in ångströms and a net charge comment |
| `sketch.json` | Reviewed graph, full precision coordinates, atom annotations, formula, SMILES, warnings and RDKit version |

Use MOL or SDF to retain bond orders, formal charges and isotope labels.
Use XYZ only after checking the visible atom count, especially if you removed
hydrogens. Keep your source files for provenance and use
[Geometry](geometry.md) for tracking across multiple frames.
