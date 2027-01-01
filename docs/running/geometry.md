# Geometry, atom tracking and constraints

## Open a snapshot

- **Molecules → Track & constrain** copies the loaded frames and current
  selection. You can use **Load water** for a first example.
- **Monitor → Track frames** takes a snapshot of the currently visible output.
- **Results → Archived results → Track atoms** follows the selected
  structure through the immutable archive. The tracking view starts on the
  selected observation.

Choose **Geometry** to return to this draft. Your source files and the
Molecules editor are independent. No calculation runs while you edit.

## Review atom identity

A scientific archive uses persistent IDs and source rows within the same
original structure. Equivalent rows are reordered into the selected frame's
order for display. A frame with a different atom inventory, isotope
assignment, source correspondence or periodic cell cannot be compared
automatically. Check any omissions before interpreting a change.

For cache records and imported paths, confirm the order only if you have
verified it yourself, including repeated elements. The app never assigns
identities by proximity. Only isolated molecules are supported. A snapshot
can have up to 500 frames with 1,500 atoms per frame and 25,000 atoms in total.

**Play** shows recorded observations in order. These need not be consecutive
time steps or connected points on a reaction path. Select two atoms to see
the distance through the sequence, three for an angle or four for a signed
torsion. The green and orange lines mark gains and losses of short contacts
between displayed frames. A contact here has a length above 0.32 Å and below
1.18 times the sum of the covalent radii. These are visual cues only.
Check the electronic structure before interpreting chemical bond changes.

## Prepare a constrained geometry

1. Choose an atom, a pair, an ordered angle or an ordered torsion. Use the
   row selector for crowded structures. Rows start at one.
2. **Freeze selected** holds the current position or internal coordinate.
   **Set target** proposes a distance in ångströms or an angle in degrees.
   The preview moves the last selected atom only. It does not relax other
   atoms, enforce stereochemistry or check chemical plausibility.
3. Keep the original view on the left for comparison. Check the draft
   on the right for clashes. Remove conflicting rules before proceeding.
   A change of frame requires clearing any constraints.
4. Adjust the print view using yaw, pitch and atom labels. Choose
   **Preview geometry** and confirm **Save geometry and figures**.
   Each export creates a separate private folder. It contains a draft XYZ,
   editable SVG, vector PDF, 600 dpi PNG, a contact change CSV and a JSON
   record of the source trajectory, reference row mappings and draft.
   Review coordinates and identifiers before sharing.

If you defined constraints, the folder also contains `constraints.txt`
in [geomeTRIC format](https://geometric.readthedocs.io/en/latest/constraints.html).
Use it with the exported atom order and an optimizer that supports these
constraints. Saving an XYZ alone does not enforce constraints. ChemRefine
does not attach this file automatically to an engine or submit a job.
