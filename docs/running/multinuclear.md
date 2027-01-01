# Multinuclear catalyst assemblies

Open **3D builder → Catalyst → Centre**. Start with a single metal or
choose a complete example under **Clusters and π complexes**. All examples
are geometric constructions. Counterions and solvents are omitted, and
the charge and spin require chemical review.

## Try a mixed coordination sphere

Choose the ruthenium dimer and select **Use complex**. Its two Ru(II)
centers each have one terminal chloride, two shared chlorides and a
benzene cap. The assembly has 30 atoms, four chloride ions and two neutral
arenes. Counting each shared chloride once gives net charge zero.

1. Select **M1** or **M2** to change the active metal. The highlighted metal
   owns the ordinary site controls. **Shell only** keeps all metals, donors
   and π face members visible.
2. In **Inspect**, select a chloride marked μ₂. Preview its removal.
   The charge increases by one and a vacancy appears at each Ru.
3. Accept the removal. Open [**Bridge**](bridges.md), choose chloride and
   inspect the proposed sites. Use a 2.40 Å target on each side to reproduce
   the starter's guide distances. Inspect the Ru–Cl–Ru angle and close
   contacts. **Attach bridge** adds one chloride and two contacts.
4. Compare the [π faces](hapticity.md) using the centroid distances, tilt,
   slippage, planarity and individual metal-to-carbon distances.

The active metal label uses metal order, starting with M1. Binding sites
are local letters, starting with A. For example, M2B means site B of the
second metal. Atom labels refer to the full molecular graph. A π face
occupies one site even when several atoms bind the metal.

## Build or modify a cluster

In **Metals** select an operation, preview it and accept the change.
The existing structure stays unchanged until you accept.

- **Add another metal** adds a homo- or heterometallic center. Set its
  formal oxidation state, geometry and offset relative to the selected
  metal in global Cartesian axes. The offset can have length 1–40 Å.
  Site orientation rotates around fixed X, Y and Z axes in that order.
- **Change active geometry** fits the chosen template to occupied
  directions with a proper rotation. Empty templates also allow manual
  orientation. The procedure preserves atom positions.
- **Set metal–metal bond** records an explicit order of one, two or three,
  or removes the bond. Neither a bridge nor a short separation implies
  a metal–metal bond. These links are independent of ligand-site counts.
- **Move partner sphere** translates the partner and its terminal ligands
  together. Detach bridges first. Check all interatomic distances after
  moving a sphere, especially in a cluster with other metal bonds.
- **Remove active metal** requires that its ligands be removed first.
  It also removes any direct bonds to that metal.
- **Share a π face** adds a new center on the other side of a bound
  group without duplicating the ligand. See [face sharing](hapticity.md#bind-the-other-side-of-a-ring).

The builder accepts up to eight metal centers. Adding or deleting a metal
clears the total spin declaration. Use **Inspect → Charge & spin** to
set the active metal's formal oxidation state and the whole system's
multiplicity. This does not model magnetic coupling or select a broken
symmetry state. A charge consistent with electron parity can still
correspond to an unsuitable electronic state.

## Starters to compare

| Example | What to inspect |
| --- | --- |
| Ferrocene | Two η⁵ faces, each centered 1.65 Å from Fe in the initial model |
| Bis(benzene)chromium | Two η⁶ contacts to neutral arenes |
| Zeise anion | One η² ethene and three chloride ligands on Pt |
| Ruthenium arene dimer | Two shared donors, two π faces and two piano stools |
| Palladium chloride dimer | Two square planes and a pair of μ₂ chlorides |
| Copper acetate paddlewheel | Four separate spanning acetates, axial sites left open |
| Triiron oxo core | One μ₃ oxide on three incomplete Fe(III) spheres |

The triiron core is deliberately incomplete and formally +7. Add the
intended remaining ligands before considering a calculation. The starting
metal separations, conformations and target lengths are construction guides.

## Save and reopen

Use **Inspect → Save site report**. The extended JSON includes all metals,
the active template and its peers, ligand components, π contacts and
bridge assignments. Additional CSV tables list all metal pairs with explicit
orders and all bridging ligands with donor sets. Within a shared-atom
bridge the angle is measured at the common donor. For a shared π group
the angle is measured at its centroid. For distinct donors, inspect both
metal–donor distances and the linker geometry.

Use **Save structure** to retain [connectivity and coordinates](coordination-files.md).
The SDF stores the structure, not a unique set of template letters.
The editor compares templates with the same number of sites as the
observed contacts and selects the closest fit for each metal independently. Check these suggestions before further editing. In particular,
use **Metals → Change active geometry** to restore the intended geometry
of an incomplete sphere or a piano stool. The JSON report preserves the
original assignments for comparison.
