# Quantum energies along a torsion scan

Use a small molecule in the [3D builder](sketch.md) to compare a force-field
profile with electronic energies at the same geometries. This step runs
only on this computer and requires the [CPU backend](../engines/installing.md)
used for [frontier orbitals](desktop-orbitals.md). The force-field controls
remain usable without the optional engine.

## Compare six geometries of butane

1. Build the SMILES `CCCC` with explicit hydrogens. Select C1, C2, C3 and C4
   in order, with the two central carbon atoms defining the rotation axis.
2. Run a rigid or relaxed [torsion scan](torsion.md) with 60° spacing. The six samples
   cover a full turn without repeating the first geometry. Export the
   force-field curve if you want to retain it for comparison.
3. Select HF, STO-3G and multiplicity 1 for a quick neutral butane example.
   Review the engine, atom and electron counts, total charge, basis size,
   number of geometries and time limit.
4. Confirm this exact calculation within five minutes. Each angle gets
   its own single-point calculation. The atomic positions at that angle
   stay fixed. Select points along the resulting curve to inspect them.
5. Export the curve. The JSON record retains the original scan mode and
   force field, the actual sampled geometries and angles, the engine version,
   electronic state settings and the ordered total energies in hartree.
   Relative energies use the lowest sampled value in each curve as zero.

## Interpreting a profile

After a successful calculation, the solid line shows the quantum profile.
The dashed line shows the original force-field profile. Each has its own
sampled minimum set to zero. **Swap profiles** switches the values in the
table and the export without rerunning the calculation. Export each separately
to keep both sets of energies.

The rigid scan rotates one fragment while preserving its internal coordinates.
The relaxed scan allows the force field to adjust the geometry at each target
angle. Both supply fixed geometries to the quantum step. The difference
between two curves reflects the energy models on those particular structures.
Compare points using the same charge, multiplicity, method and basis.

A coarse scan can miss extrema. Its maximum need not be a transition
state. Check whether the chosen electronic state remains appropriate
throughout the rotation. Independent converged solutions can differ in
electronic character. There are no vibrational or thermal corrections,
and a minimal basis is useful only for an initial inspection.

## Local calculation limits

Use 30°, 45° or 60° spacing for 12, 8 or 6 geometries. Choose HF or PBE
with STO-3G or def2-SVP. Each scan supports up to 18 atoms from H through
Ar, 1–80 electrons, 120 basis functions, charge −4 through +4 and
multiplicity 1–7. Atomic separations must stay within 0.30–12 Å.
The worker uses two CPU threads and a 90-second limit for the entire
series, with a maximum of 64 self-consistent field iterations per point.

If one calculation fails, the desktop withholds the entire quantum series.
Try a smaller basis or a coarser grid, check the molecular state and
review again. Approval is single-use and applies only to the reviewed
geometry series and settings.
