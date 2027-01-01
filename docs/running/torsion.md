# Explore a torsion in 3D

In the [3D builder](sketch.md), build butane from the SMILES `CCCC`. Choose
the torsion tool and select the middle carbon–carbon bond or pick C1, C2, C3
and C4 in order. The four atoms define two planes. The signed angle runs
from the first plane to the second around the C2 → C3 axis. A measurement
of −60° corresponds to 300° on the scan.

## Inspect an angle

For a quick example, open **Home → Torsion scan → Try butane**.
The tool offers central bonds with neighbors on both ends. To change
the default ordering, use the four atom menus or clear the selection
and click atoms in sequence. Selecting a new quartet starts a new profile.

Move the angle control to rotate the C4 side while keeping the C1 side
fixed. The live preview preserves internal distances on both sides. Its
energy change uses the **original geometry** as the reference. A positive
change means the new pose has a higher force-field energy.

For your own molecules, check these conditions first.

- The input is one connected molecule with reviewed bonds and formal
  charges. Use **Add H** to give every hydrogen coordinates.
- Pick four distinct, consecutively bonded atoms A, B, C, D. Atoms B and C
  must share a single bond outside a ring. This excludes ring opening
  and double-bond rotation. A formally single bond can still have a high
  rotational barrier.
- Neither A–B–C nor B–C–D can be linear. A collinear triple has no
  well-defined plane. Check the geometry if two atoms overlap.
- The preview requires a closed shell and complete force-field parameters.
  It runs locally using MMFF94 when available, otherwise UFF for the
  entire profile.

## Compare sampled conformations

Choose a step of 5°, 10°, 15°, 30°, 45° or 60°. Each run starts at 0°
and omits the duplicate endpoint at 360°. A 15° scan produces 24 independent
geometries. Each starts from the original conformer. Select a point on the
curve to inspect that geometry before applying any changes to the builder.

| Mode | Geometry | Energy |
| --- | --- | --- |
| Rigid | Rotate one fragment and preserve the other coordinates | Force field at that geometry |
| Relaxed | Rotate, then minimize with a torsional restraint | Same force field with the restraint energy removed |
| [Quantum](scan-quantum.md) | Reuse the reviewed rigid or relaxed frames | Single-point electronic energies |

The **profile** sets its lowest sampled energy to zero in kcal/mol. This
differs from the live preview's input reference. In relaxed butane, compare
the anti geometry around 180° with the gauche geometries around 60° and
300°, then inspect the eclipsed arrangement near 0°. A flexible molecule
can reach different local minima at neighboring angles. Repeat from other
starting conformers and decrease the step near a feature of interest.

The relaxed calculation restrains only the selected dihedral. Every frame
must converge in at most 750 minimization iterations and match the target
within 0.1°. Rigid frames must agree within 0.00001°. A failed check stops
the scan. The profile reports a sampled potential energy difference. It
cannot establish a free energy barrier or a transition state.

## Save a profile

Click or drag across the curve to preview samples, use the arrow buttons to
step through them, or choose **Play**. Use **Original** to return to the
starting geometry. Export before choosing **Use conformer**, which replaces
the editable geometry with the selected frame and closes that scan.

Choose an existing destination folder and confirm the export. The desktop
checks the scan against its source structure and creates a private folder
with six files.

- `torsion.pdf`, `torsion.svg` and `torsion.png` show the same plot. The
  PNG is 4320 × 2640 pixels at 600 dpi. The open point at 360° repeats
  the first sample for visual continuity.
- `torsion.csv` contains target and measured angles, total and relative
  energies in kcal/mol, and the Hartree energies for quantum profiles.
- `torsion.xyz` contains one structure per sampled angle in the original atom
  order, with coordinates in ångströms.
- `torsion.json` preserves the starting graph, method, settings, warnings,
  full-precision energies and coordinates. Its atom indices start at zero.
  The builder's atom labels and the plot use one-based numbering.
