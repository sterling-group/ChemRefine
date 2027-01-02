# Reaction paths

Open **Reaction paths → Hydrogen transfer**. For a walkthrough, use **?** and select lesson 75 in [guided tutorials](guided-tutorials.md).

## Follow a complete study

1. Start with the recorded local example. Three hydrogen atoms exchange partners along five fixed collinear geometries. Move the slider or click a point. The atom labels retain their input order. The endpoints have a 100 Å separation, compressed to 3 Å for display only.
2. Inspect the doublet, then compare the cation singlet and triplet curves in the state selector. The neutral reference is ROHF followed by CASSCF(3,3) with aug-cc-pVTZ. The ionized calculations use CASCI(2,3) with the orbitals fixed at each neutral geometry. Each state uses its own first frame as the energy zero. Do not read vertical ionization energies from the relative curves.
3. Read the occupations, spin expectation and residual between corresponding neutral points in the two directions. The neutral difference between the central and first geometries in the recorded example is 71.6546 kJ/mol. The [Fernando and Sterling preprint, supporting information p. S-5](https://arxiv.org/pdf/2609.28711#page=19) gives 71.66 kJ/mol. This is an electronic energy difference at the sampled geometries. It does not establish a saddle point, an intrinsic reaction coordinate (IRC) or a thermal barrier.
4. To calculate fresh values, use **Review run**, then **Run locally** with the required CPU engine installed. The calculation uses the bundled hydrogen workflow. Approval expires after five minutes. There is a five-minute runtime limit and no remote fallback. The workflow requires converged reference, multiconfigurational and fixed-orbital calculations. The desktop checks frame order, final table energies, spin and occupation sums. Only completed results appear in **Sessions**.
5. Choose **Add panel** at the geometry and profile, then **Build study report**. Check the [publication proof](publication.md) and export the PDF, structures, tabulated energies and evidence together.

## Review a candidate transition state

Open **Imaginary modes**. Compare the single-mode example (−312.39 cm⁻¹) with the low-frequency displacement of the two-mode case (−14.08 cm⁻¹). Play or scrub the motion and select a contact to isolate its distance change. The maximum displayed displacement is 0.32 Å. Positive mode direction is arbitrary. A single imaginary mode is meaningful only when it follows the desired change and the stationary point and Hessian are trustworthy.

To import one Cartesian displacement, use XYZ in ångström with three additional unweighted Cartesian displacement components per atom. A header can include `mode=6 frequency_cm1=-312.39 imaginary=6:-312.39`. List all negative modes as comma-separated index and frequency pairs. If the list is missing, the number of modes is unknown. The viewer does not calculate a Hessian.

## Check the endpoints

Open **IRC endpoints**. The small exchange animation here illustrates the input convention with synthetic coordinates. Replace it with your own ordered, nonperiodic multi-frame XYZ file. Join both directions through the saddle in trajectory order. Keep identical atom indices and add `energy_hartree=-1.2` to every comment if you want an energy trace. A second XYZ containing the expected reactant and product lets the viewer compare the forward and reversed endpoint assignments.

The contact screen uses 1.18 times the sum of the covalent radii for the inner threshold (0.80 Å for H–H), and 1.32 times the sum for the outer threshold. It reports an edge change only across both thresholds. Reference comparisons count mismatched inner-threshold edges. Atom order is your responsibility. Confirm minima by separate calculations and inspect coordination, stereochemistry and weak contacts manually. See the [IRC method description](https://www.faccts.de/docs/orca/6.1/manual/contents/structurereactivity/irc.html).
