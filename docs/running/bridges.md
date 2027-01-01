# Place bridges between metals

Open **Catalyst** in the [3D builder](sketch.md) and prepare at least
two metal centres. Use **Bridge** to bind one ligand to two or three
different metals. The focused centre comes first, followed by its partners
in the order you choose. Each centre contributes one site.

## Choose the connectivity

- **Shared donor**. A single atom bonds to every selected centre. A
  μ₂-chloride has one Cl⁻ and two directed contacts. A μ₃-oxide has
  one O²⁻ and three contacts. The ligand contributes its charge once.
- **Spanning ligand**. Distinct atoms of the same molecule bind in
  metal order. Acetate and formate use their two oxygens, pyrazolate
  uses two nitrogens, and 4,4′-bipyridine uses its terminal nitrogens.
- **Custom structure**. Prepare a connected free ligand with explicit
  hydrogen coordinates. Pick a single shared donor or one distinct
  donor per metal. Use [ordinary chelation](ligands.md) for multiple
  donors binding one metal. Mixed shared and distinct donor patterns
  within a three-centre bridge require a different model.

A [π face](hapticity.md) groups several atoms into one metal contact.
A bridge instead spans multiple metal centres. Neither operation implies
a metal–metal bond. Declare that bond separately if the model requires it.

## Fit a bridge

1. Choose a ligand and the partner metal or metals. In **Binding sites**,
   select one open position per centre. Leave a position automatic to
   include its vacant directions in the search.
2. Use **Targets (Å)** to specify one distance for all contacts or a
   distance per metal in binding order. The library defaults are adjustable
   construction guides. Choose distances appropriate to your metals,
   charge state and coordination environment.
3. Select **Preview bridge**. Compare the fitted distances and site
   offsets with your targets. Inspect any short contacts, especially
   around bulky adjacent ligands. A lower score indicates a better
   geometric match within this search.
4. Where applicable, adjust **Twist (°)**. The zero setting uses the best
   sampled orientation. Two distinct donors define the rotation axis
   through their positions. For a shared donor the axis usually runs
   outward from the metal midpoint or centroid through that atom.
   A single atom has no visible twist. Three distinct donors fix the
   ligand orientation.
5. Choose **Attach bridge** to accept. In **Inspect**, check the site
   occupied at each metal. Removing the bridge releases all those
   sites together. **Swap bridge** exchanges the whole ligand.

Changing centres leaves the original atom indices and all site assignments
intact. Detach a bridge before translating one of its participating spheres.

## Check a structure

| Starter | What to inspect |
| --- | --- |
| [Pd₂(μ-Cl)₂Cl₄]²⁻ | Two shared chloride atoms and four terminal ones. Each Pd has four contacts. Each Pd–Cl–Pd angle is 90° in this idealized construction. |
| Cu₂(μ-OAc)₄ | Four separate acetate molecules. Each Cu receives one oxygen per acetate and has a vacant axial site. |
| Fe₃(μ₃-O) core | One oxide and three Fe–O contacts. The three Fe(III) centres and oxide give +7 before further ligation. This is an incomplete core. |

For a reproducible paddlewheel, place two Cu(II) centres 2.64 Å apart
along Z. Use square pyramids, rotating the second template by 180° about
X so the open axial sites point away from each other. Match equatorial
sites A–A, B–D, C–C and D–B. Use 1.96 Å for each Cu–O target. The free
ligand's O···O span differs from the Cu···Cu separation, so the final
Cu–O vectors can deviate slightly from ideal even when the bond lengths
match. The four acetate charges cancel the +4 from the metals.

The coordination report's bridge table lists each ligand once and
identifies its metal, site and donor indices. Metal–donor–metal angles
apply only where two metals share an endpoint. Distinct-oxygen acetate
bridges have no single shared atom at which to measure that angle.

## Understand the limits

The search screens donor spans and fits up to 24 ordered site combinations.
For a shared donor the requested distances define intersecting spheres.
If they cannot intersect, reconsider the distances or centre positions.
A two-donor fit preserves the full ligand including its donor separation.
A three-donor fit uses a proper rigid alignment and a bounded numerical
refinement. No fit moves the host atoms or reflects the ligand.

Placement uses fixed coordinates, distance preferences and estimates of
steric crowding. Results have no energetic interpretation. Check donor
protonation, bond orders, oxidation states, total charge and spin coupling
before choosing an electronic-structure method. Always inspect the complete
assembly before optimization.
