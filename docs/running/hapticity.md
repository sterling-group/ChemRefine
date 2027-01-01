# Haptic π coordination

Use **π Face** in the [catalyst builder](catalyst.md) to place a ligand
through a contiguous group of atoms. [Hapticity](https://goldbook.iupac.org/terms/view/08174)
counts the ligand atoms in that contact. An η⁵ cyclopentadienyl ring uses
five carbons. ChemRefine assigns one site direction to the face as a whole.
This geometric convention does not determine the electron donation or
how much space remains for other ligands.

## Build a sandwich complex

1. Start an Fe(II) centre with a linear template. The two site directions
   point toward the two ring centroids.
2. Select **π Face**, choose **Cyclopentadienyl (Cp)** and set **Height (Å)**
   to 1.65. Choose **Preview face**, inspect the contacts and select
   **Attach face**.
3. Add a second Cp on the opposite site. Each ligand contributes a formal
   charge of −1, giving neutral Fe(C₅H₅)₂. Check for 21 atoms, two distinct
   groups of five carbons and no added atom at either centroid.
4. Compare **Twist (°)** values differing by 36° on one ring. For regular
   pentagons this exchanges eclipsed and staggered arrangements. Inspect
   the projection along the centroid axis before assigning a conformation.

With both heights at 1.65 Å, the idealized model gives 3.30 Å between the
centroids. Its regular 1.41 Å C–C edges give Fe–C distances near 2.040 Å.
These numbers check the geometry construction. For comparison, the
[gas electron diffraction study by Bohn and Haaland](https://doi.org/10.1016/S0022-328X(00)82382-7)
reported an Fe–C distance of 2.058 ± 0.005 Å. The builder does not fit
experimental structures or minimize the electronic energy.

## Select a ligand

The presets have explicit hydrogen positions and idealized planar faces.
The listed distances are editable modeling choices. Choose starting
distances appropriate to your metal, ligand and electronic state.

| Hapticity | Ligand | Formal charge | Starting height (Å) |
| --- | --- | ---: | ---: |
| η² | Ethene, ethyne | 0 | 1.80 |
| η³ | Allyl anion | −1 | 1.80 |
| η⁴ | s-cis-1,3-Butadiene | 0 | 1.80 |
| η⁵ | Cyclopentadienyl (Cp) | −1 | 1.65 |
| η⁵ | Pentamethylcyclopentadienyl (Cp*) | −1 | 1.70 |
| η⁶ | Benzene, toluene | 0 | 1.70 |
| η⁶ | Hexamethylbenzene | 0 | 1.75 |
| η⁷ | Tropylium cation | +1 | 1.70 |
| η⁸ | Cyclooctatetraenyl dianion | −2 | 1.80 |

Check the ligand charge explicitly. The builder makes no automatic
oxidation-state assignment for a noninnocent ligand. For instance,
[alternative charge assignments for a coordinated C₇H₇ ring](https://doi.org/10.1021/acs.organomet.1c00376)
can imply different metal oxidation states. The η⁷ preset uses the
tropylium convention only.

With a free ligand, use a single closed-shell structure with all hydrogen
positions supplied. Select 2–8 connected π atoms. For a substituted arene,
select the ring atoms and omit the substituents. The screen checks
connectivity and unsaturation, allowing charged termini adjacent to a π
bond. Confirm the selected face and protonation yourself. The builder
rejects a collinear multi-atom face or a face with an RMS distance above
0.25 Å from its fitted plane.

## Understand the preview

The centroid is the unweighted mean of the selected coordinates. The
builder initially aligns the fitted plane normal with the site direction
and seats the centroid at the requested axial height. For a two-atom face it
uses the bond and the most transverse adjacent substituent to define the
plane. A linear alkyne has no unique plane, so the builder uses a
perpendicular approach to its axis.

Use the face controls in the ligand's local frame. Local Z follows the
metal-to-site direction. Local X starts along the in-plane projection of
the chord from the lowest numbered face atom to the next lowest. Y
completes a right-handed frame.

- Height (1–4 Å) locates the centroid along Z.
- Slip (0–1.5 Å) translates the centroid along positive X.
- Tilt (−45° to +45°) rotates the ligand about Y through its centroid.
  Positive tilt turns the plane normal from Z toward X.
- Twist rotates this entire arrangement around Z at the metal. It changes
  the azimuth of the slip and tilt as well as the orientation of the ligand.

**Flip face** uses a proper rotation to show the other side, preserving
internal distances and stereochemistry. The initial search samples 60
rotations at 6° increments around the site direction. **Twist (°)** offsets
the best sampled orientation. Steric ranking excludes intentional
metal–face contacts. Check the individual metal–atom distances even
when no short contact warning appears.

| Quantity | Meaning |
| --- | --- |
| Centroid distance | Distance from the metal to the selected atom mean |
| Height | Perpendicular distance from the metal to the fitted plane |
| Slippage | Lateral displacement of the metal projection from the centroid |
| Tilt | Acute angle between the metal–centroid line and the face normal |
| Planarity | RMS perpendicular displacement of the selected atoms from the plane |

At zero input slip and tilt, an aligned pose has zero tilt and slippage
within numerical precision. The controls use the original site axis. The
measurements use the final face plane, so they can differ after manual
adjustments. For example, at 2.0 Å axial height and zero slip, a 30° tilt
gives a perpendicular height of about 1.732 Å and a measured slippage of
1.0 Å. These diagnostics measure geometry only. A stereochemical assignment or a change in hapticity
requires independent chemical judgment.

## Bind the other side of a ring

Use **Inspect → Share face** on a singly bound π ligand. Select the
additional metal, formal charge, site template, height and twist.
**Preview change** places it on the opposite side along the face normal.
Confirm with **Share face**. Both metals reference the same physical
ligand. The template site is A, or D for the cap of a piano stool. The
metal–metal separation does not assert a bond between the metals. This
operation clears the spin declaration, so review the electronic state
of the new assembly.

Removing a shared ligand detaches it from **both** metals. Use Undo to
recover the previous geometry and site assignments.
