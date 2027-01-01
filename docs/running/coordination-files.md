# Exchanging metal complexes

Use **Save structure** in the [catalyst builder](catalyst.md). Keep
`molecule.sdf` and `sketch.json` together. Choose the SDF when reopening a
complex in ChemRefine, especially if you declared a spin multiplicity.
Open a single 3D record with all hydrogen positions supplied.

| File | Preserved information |
| --- | --- |
| `molecule.sdf` | V3000 molecular structure and optional `CHEMREFINE_MULTIPLICITY` property |
| `molecule.mol` | V3000 molecular structure, without a spin declaration |
| `molecule.xyz` | Real atoms, coordinates in ångströms, net charge and optional multiplicity in the comment |
| `sketch.json` | Full-precision graph, atom annotations, formal charges, optional multiplicity and review warnings |

XYZ has no donor assignments or bond orders. Loading coordinates alone
cannot reconstruct a coordination sphere. Keep the coordination report
to recover placement choices, including site labels and geometric measurements.

## Point donors, bridges and metal links

A dative bond points from its donor to the metal. For a chloride shared
by two metals, the file contains one chloride atom, one charge and two
directed type-9 bonds. A bridging ligand such as acetate can also use two
different donor atoms in the same covalently connected fragment.

An explicit bond between two metals is a separate bond of order 1, 2 or 3.
Neither a short distance nor a shared donor creates a metal–metal bond
automatically. Check these choices in the exported graph before handing
off a structure to another program.

## Haptic π contacts

Each π contact in the JSON graph contains a metal index and the member
atom indices of one connected ligand face. Graph indices start at zero.
Two metals may contact the same face. A single atom cannot be counted as
both a point donor and part of a π contact to the same metal.

In the V3000 MOL and SDF, each contact adds a `*` marker at the face
centroid with a directed type-9 bond to the metal. The bond carries
`ATTACH=ALL` and an `ENDPTS` list. The first list value gives the number of
face atoms, followed by their V3000 atom identifiers. These markers follow
the [RDKit haptic representation](https://www.rdkit.org/docs/source/rdkit.Chem.rdmolops.html#rdkit.Chem.rdmolops.HapticBondsToDative).
A program displaying markers as ordinary atoms may show extra entries.

For example, an η⁵/η⁵ ferrocene graph has 21 real atoms. The V3000
representation contains 23 atom records because of the two centroid
markers. ChemRefine removes the markers on import, retains the endpoint
groups and computes formula, charge and electron counts using only the
real atoms. The XYZ contains 21 atoms. The sketcher omits the SMILES
summary for haptic structures to avoid losing the face assignment.

Verify an external program's support before converting a file containing
haptic groups. In particular, check the number of real atoms, metal
identities, charge, spin, donor directions and the member indices of each
π face. Separate point bonds from several consecutive atoms do not
unambiguously encode a single grouped interaction.
