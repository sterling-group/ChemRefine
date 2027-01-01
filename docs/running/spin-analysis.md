# Comparing spin states and magnetic exchange

Use a **state comparison** to ask which of the tested multiplicities has
the lowest electronic energy. Use **magnetic exchange** to ask how
assumed local spins interact on a fixed structure. The second calculation
produces a spin model. Its lowest multiplet can differ from the lowest
individual electronic determinant.

## Read a state comparison

Start with the [3D builder](sketch.md) or a [metal complex](catalyst.md).
Check total charge, explicit hydrogens, atom order and the proposed spin
states. Multiplicity is 2S + 1. Even-electron systems can have odd
multiplicities, and odd-electron systems can have even multiplicities.
Electron parity alone cannot select a state.

1. For a vertical comparison, calculate each multiplicity on the same
   geometry. The desktop checks each coordinate against the reviewed
   input within 10⁻⁷ Å.
2. For a relaxed comparison, each multiplicity starts from the same
   structure and optimizes separately. Inspect the final structures for
   ligand loss, changes in coordination or different conformations. Verify
   stationary points with a frequency calculation. Constraints restrict
   which structures can be found.
3. Inspect convergence, orbital stability and the difference between
   measured ⟨S²⟩ and S(S + 1). A failed stability check, an unavailable
   requested check, a missing spin diagnostic, or an absolute deviation
   above 0.10 prevents assignment. Disabling the check leaves stability
   untested. Internal stability only probes the allowed orbital rotations.
4. Compare rows within the same calculation. Differences in kcal/mol
   and eV use the lowest converged, geometrically comparable row as zero.
   The gap is the separation between the two lowest such rows. Check the
   status before interpreting that number.

| Status | Interpretation |
| --- | --- |
| Candidate | All requested states passed the checks and the two lowest are more than 1 kcal/mol apart. |
| Unresolved | The two lowest are close or a spin or stability diagnostic failed. |
| Incomplete | At least one calculation failed, is missing, or used inconsistent coordinates. |
| Single | Only one multiplicity was tested. |

The 0.10 and 1 kcal/mol thresholds are desktop screening choices. They
give no error bound on an energy or a multiplicity. Repeat with different
starting orbitals, geometries, basis sets and methods. Check for competing
states of the same multiplicity and consider strong correlation, spin–orbit
effects, solvation, zero-point energies and thermal corrections as needed.
A candidate is the lowest **tested** electronic state under these assumptions.

## Assign local spins

Choose two to four magnetic sites. Select a local spin **S** from ½ to 3
for each site. The sum of the displayed **2S** values cannot exceed 20.
For two spin-½ centers, choose S = 0.5 (2S = 1) on each.
The calculation assumes these local spins
persist across the selected solutions. Reconsider this model for
delocalized radicals, redox-active ligands or strongly mixed valence.

A plus or minus sign designates the initial local orientation. Read the
arrows and exported signs in the displayed site order, which can differ
from the molecule’s atom order. The JSON records it in `source.spec.centers`
with zero-based atom indices. The desktop
uses one configuration for each global reversal pair, with total spin
projection M nonnegative. Two, three and four centers give two, four
and eight determinants respectively. All must use the same ordered geometry.
A broken-symmetry row is labeled by 2M + 1. It can mix total spins.

- Check that each Mulliken spin population has the requested sign and
  a magnitude of at least 20% of the chosen 2S. The atomic populations
  must sum to 2M within 10⁻⁵. The cutoff checks for collapsed or inverted
  solutions. These populations depend on the orbital basis and partition.
- The reference ⟨S²⟩ for an ideal collinear product is M² + Σ Sᵢ.
  This equals S(S + 1) for the fully aligned reference. For other
  patterns it includes the contributions of multiple spin sectors.
- Incomplete, unstable or inconsistent solutions withhold the fitted
  couplings. The raw energies and diagnostics remain useful for review.

## Exchange convention and fitting

ChemRefine uses **H = −2 Σ(i < j) Jᵢⱼ Sᵢ · Sⱼ**, summing each pair once.
Positive J favors parallel alignment. Negative J favors antiparallel
alignment. Compare signs and factors of two before importing a value
into another model.

For **two sites**, the
[Yamaguchi approximation, equation 5.170](https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/magnx.html)
gives

```text
J = (E_BS − E_HS) / (⟨S²⟩_HS − ⟨S²⟩_BS)
```

The desktop withholds J if this denominator is below 5% of the ideal
collinear separation 4S₁S₂. A tiny denominator would amplify the
uncertainty of the underlying calculation.

For **three or four sites**, the desktop fits an intercept and all
pair couplings by least squares. If pᵢ is the orientation +1 or −1,
the model for a row is

```text
E(p) = E₀ − 2 Σ(i<j) Jᵢⱼ pᵢ pⱼ Sᵢ Sⱼ
```

This is a collinear energy mapping. The
[discussion of energy mapping and least squares](https://www.nature.com/articles/s41524-026-02161-3)
provides further context. For other treatments of multicenter determinants
see the [recomposition method](https://doi.org/10.1021/acs.jctc.2c01022).

Three sites have four parameters and four energies. Even a perfect
fit gives no independent check. Four sites have seven parameters and
eight energies, leaving one residual degree of freedom. The desktop
withholds couplings for insufficient rank, a design condition number
above 10⁶, or a maximum absolute residual above the larger of 0.10 cm⁻¹
and 5% of the sampled energy range. Small residuals alone cannot verify
the assumed local spins or rule out higher-order interactions.

## Interpret the multiplets

The solver constructs H and the total S² operator at M = 0 for integer
total spin or M = ½ for half-integer total spin. Each multiplet contributes
one vector to this sector. Resolving total spin first keeps the spin
labels valid even when levels of different spin coincide in energy.
The resulting energies are exact for the **fitted isotropic Hamiltonian**
up to numerical precision. Magnetic anisotropy and external fields are
outside that model.

The levels table groups coincident multiplets of the same spin within
10⁻⁷ cm⁻¹. The number of copies counts independent multiplets and the
total degeneracy includes their 2S + 1 projections. The sum of all
degeneracies must equal the product of the local multiplicities.
A repeated lowest multiplet gives zero gap. A gap below 1 cm⁻¹ triggers
a near-degeneracy warning. Those display and screening thresholds are
independent of method accuracy.

## Check a stretched hydrogen dimer

Select **Try a small example → Stretched H₂**. The atoms are 2.000 Å
apart with local 2S values 1 and 1. The following run used fixed-geometry
HF/def2-SVP with the local solver (PySCF 2.15.1). Both solutions passed
the internal stability checks. This example tests the sign convention
and analysis path, without validating a metal complex.

| Pattern | Energy (Ha) | ⟨S²⟩ | Atomic spin populations |
| --- | ---: | ---: | --- |
| + + | −0.9881691512 | 2.0000000 | +1.0000, +1.0000 |
| + − | −1.0027734600 | 0.9043739 | +0.9758, −0.9758 |

The calculation gives J ≈ −2925.52 cm⁻¹. For two spin-½ centers the
singlet-to-triplet model gap is −2J ≈ 5851.04 cm⁻¹. The broken-symmetry
energy difference itself is a different quantity. ChemRefine uses
approximately 219474.6314 cm⁻¹ per hartree, consistent with the
[NIST conversion](https://cccbdb.nist.gov/hartreex.asp).
