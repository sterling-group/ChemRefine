# Place a fragment

In the [3D builder](sketch.md), start with benzene, pick a ring carbon and
choose **Hydroxyl**. The preview replaces that carbon’s hydrogen with
–OH. Check for a phenyl ring bearing one oxygen and one hydroxyl hydrogen.
The resulting formula should be C₆H₆O. Accept the preview to edit the product
or discard it to keep the original structure.

## Select the attachment site

- Pick a hydrogen to specify exactly which one to replace. This matters when
  the hydrogens on a site point toward different sides of a ring.
- Pick a B, C, N, O, Si, P or S atom to search across its eligible hydrogens.
  Hidden hydrogen positions on that site are estimated for the search.
  Isotopically marked, mapped and charged hydrogens are protected.
- Confirm imported connectivity and formal charges first. A site without a
  replaceable hydrogen needs a different edit. The operation creates one
  covalent single bond. Metal coordination and multi-point linkers require
  separate modeling.

The preview keeps all remaining scaffold coordinates fixed. It removes the
selected explicit hydrogen, if any, and appends the new group. Atom numbers
after a removed hydrogen shift by one. Recheck any saved atom selections
before using the product in a calculation.

## Choose a group

The library covers carbon chains, rings, oxygen, nitrogen, halogens and
sulfur. Alternatively, enter a single fragment SMILES using one terminal
`*` attached by a single bond to a heavy atom.

| Fragment SMILES | New substituent on benzene |
| --- | --- |
| `*OC` | Methoxy, bonded through oxygen |
| `*CO` | Hydroxymethyl, bonded through carbon |
| `*C(=O)N` | Carbamoyl |
| `*c1ccncc1` | 4-Pyridyl |

Use at most 160 characters and 24 atoms written in the fragment, including
the attachment point. Omit atom maps, radicals and disconnected components.
The product can contain at most 256 atoms including visible hydrogens.
Specify stereo explicitly where needed. An unspecified stereocenter can
acquire a definite orientation in the embedded fragment.

## Read the placement

The builder first embeds a temporarily capped substituent with ETKDGv3
(seed 42). It attempts a short UFF relaxation of the capped group where
parameters are available, removes the cap, and aligns the new bond with the
original hydrogen direction. The trial bond length uses the UFF equilibrium
distance where available and a sum of covalent radii otherwise.

For each eligible direction, the search samples rotations about the new bond
at 15° intervals. A one-atom fragment needs one pose per direction. A manual
twist is measured from the best sampled orientation. The search ranks
interfragment atom pairs by their summed squared overlaps below 95% of
the combined van der Waals radii. It skips directly bonded pairs and pairs
two bonds apart. A close contact indicates a distance below 75% of the
combined radii. The shortest contact uses the same pair exclusions and can
be absent for a small molecule.

Use the contact count as a steric guide. The search samples one internal
conformer of the group and does not calculate an energy, account for
solvent or optimize the rest of the scaffold. Inspect the suggested pose,
formal charges, hydrogen count and stereochemistry. If needed, rotate
the group or change the site. After accepting, **Relax geometry** can
also move the parent atoms. Add missing hydrogens before calculating
[frontier orbitals](desktop-orbitals.md).
