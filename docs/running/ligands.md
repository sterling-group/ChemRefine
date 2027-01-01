# Choose and place a ligand

In the [3D builder](sketch.md), open **Catalyst** and select a metal and
coordination geometry. A donor is a specific ligand atom. A site is a
direction around the metal. Each selected donor occupies one site on that
metal. A ligand's **denticity** is the number of donors it uses.

## Choose an example

| Denticity | Examples | Placement to inspect |
| --- | --- | --- |
| 1 | Water, ammonia, chloride, hydride, CO, acetonitrile, phosphines, IMes | One empty site and the direction of the donor bond |
| 2 | Ethylenediamine (en), bipyridine (bpy), phenanthroline, dppe, acetylacetonate, oxalate | Adjacent sites and the resulting bite angle |
| 3 | Terpyridine, diethylenetriamine, triazacyclononane | A meridional set for terpyridine or a triangular face for the macrocycle |
| 4 | Salen, cyclam, cyclen, porphinato, tren | Four roughly coplanar sites for salen or a folded set for tren |
| 5 | N4Py | Four pyridyl donors and one amine, leaving a sixth site open on an octahedron |
| 6 | EDTA | Two nitrogen and four oxygen donors occupying an octahedron |

For a first check, choose Pd(II), square planar, and dppe. Place its
two phosphorus donors on adjacent sites. Add one chloride at each open
site. The draft should have two Pd–P and two Pd–Cl contacts and total
charge zero. Inspect every contact, the P–Pd–P angle, and the disposition
of the phenyl rings before exporting.

For an iron example, choose Fe(II), octahedral, and N4Py. Its first donor
is the central amine. Place the four pyridyl nitrogens around the equator.
The remaining site lies opposite the amine. The preset uses the ligand
connectivity described in the [original N4Py iron study](https://pubs.acs.org/doi/10.1021/ic980983p).
ChemRefine generates its own starting coordinates.

## Define a custom ligand

For a custom SMILES, enter a single free molecule and select donors in
the order you want them matched to sites. The builder numbers atoms
from one in written order. Ring digits, branch delimiters and hydrogen
counts inside brackets do not add atom numbers. An explicit `[H]` does.
Hydrogens that the builder adds come after the written atoms. Atom map
numbers are independent labels. Internal graph indices start at zero.

| SMILES | Builder donor numbers | Result |
| --- | --- | --- |
| `NCCN` | 1, 4 | A neutral N,N chelate |
| `NCCO` | 1, 4 | A neutral amino alcohol |
| `NCC[O-]` | 1, 4 | An anionic amino alkoxide |
| `[O-]C(=O)CN` | 1, 5 | Glycinate, O first |
| `[C-]#[O+]` | 1 | Neutral CO through carbon |

The donor picker screens element, formal charge and local connectivity.
It cannot decide which lone pair binds, whether a ligand deprotonates or
whether an electronic state is plausible. CO and the N-heterocyclic
carbene presets use charge-separated representations with zero net ligand
charge. Hydride, methyl and halides each contribute −1 to the formal
charge sum. Inspect protonation, atom order and stereochemistry.

SMILES input is limited to 256 printable ASCII characters, 64 written atoms
and 160 atoms after adding hydrogens. Use one connected closed-shell ligand,
one to six distinct donor atoms, and ordinary covalent bonds. Omit salts,
metal atoms, existing coordination bonds and radicals. For a particular
conformation, prepare the free ligand in the builder first. Confirm
connectivity and add explicit hydrogen positions. Placement uses a supplied
3D structure as a rigid body. The final complex can have up to 256 atoms.

## How starting conformers are made

The library and custom SMILES use ETKDGv3 with seed 42 and one thread.
The builder tries one conformer for a single donor or up to eight for a
chelate. When UFF parameters are available it relaxes the free ligand.
For chelates, a mobile geometric guide pulls donors toward a shared
coordination region. It is removed before placement. This guide has no
metal force-field parameters.

The initial guide distance is 2.30 Å for P, As, S and Se and 2.05 Å for
the other donors. Preset-specific donor pairs can span opposite sites.
Distance restraints on nearby atoms discourage the ligand from folding
through the guide. These are modeling choices for generating trial poses.
The metal–donor distances in the placement panel apply in the subsequent
rigid fit.

Failed minimizations and changes to specified stereochemistry disqualify a
pose. The builder retains up to four candidates close to the lowest
restrained score for that input. Never interpret that score as a binding
energy or compare it across ligands. Check the assembled geometry and use a
suitable electronic structure method for metal-specific validation.
