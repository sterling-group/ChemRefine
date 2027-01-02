# Activation barriers and kinetic shares

In **Study desk → Discovery**, open **Activation barriers**. Select **Two-path
example** for a worked calibration. The synthetic channels have free-energy
barriers of 60 and 63 kJ/mol at 298.15 K. Equal prefactors give the lower
channel about 77.03% of the first events. The displayed electronic energies
rank them in the opposite order. The example cannot supply an observation.

## Review an archived comparison

1. In **Results**, build a reaction figure with **Gibbs energies** and one
   common first-state zero. Choose the same reactant observation at the start
   of every path. Each path then needs its own transition state and product.
   A single path can stop at a transition state. For multistep systems use
   the reaction network.
2. In Discovery select **Use Results profile**. If a reaction network was
   imported from an archive, **Use network profile** reads its original
   archive references. Manually edited network energies are excluded.
3. Check each electronic state and the actual displacement or reaction path
   in the source calculation. Confirm that every transition state connects
   its assigned minima and that the chosen reactant is the intended ground
   state. The desktop checks mode counts. It cannot establish connectivity
   or prove a global minimum from the frequency table.
4. Enter temperature in kelvin, solvent and model (or gas phase), standard
   state, method, basis and thermal correction settings for each occurrence.
   Cite a record that documents them. **Copy conditions to all** copies only
   the common conditions. The current archive lacks structured fields for
   the temperature, solvent and standard state. These are researcher
   attestations. The desktop does not recompute thermochemistry at a new
   temperature or convert between standard states.
5. Optionally provide an absolute uncertainty bound for each free energy in
   kJ/mol. Leave an unknown bound blank. Confirm the conditions and kinetic
   assumptions, then select **Review barriers**. Inspect the warnings and
   **Archived energies and checks**.
6. **Save study evidence** attaches the full comparison to the active study.
   It includes the original revision identifiers, output digests, actual
   energies, conditions, cited records and ranges. Save the evidence before
   changing the source figure.
7. Rank your own design, select a candidate and channel and use **Assign to
   design**. Verify that the ligand, group, composition and product assignment
   correspond to this candidate. The desktop checks the candidate identifier,
   spin multiplicity and presence of an element when the metal label is a
   chemical symbol. Free-text ligand and group names require human verification.
   After confirmation, the desktop rereads the archived evidence and updates
   the design CSV. The source column contains the transition state and
   reactant revision prefixes, step numbers, zero-based observation indexes,
   temperature and comparison digest. Displayed row numbers start at one.
   Capture the updated design separately to retain it in the study.

## Data checks

The calculation uses verified **scientific** catalog revisions and the
original Gibbs and electronic energies in hartree. Only evaluated, converged
observations with recorded normal termination qualify. Reusing an evaluation
as a different state is rejected. The comparison requires matching isolated
composition, isotope counts, charge, spin, engine and method labels.
Incomplete method labels remain visible in the warnings. When step
fingerprints or operations differ, Results requires an explicit review.
Fingerprints include the inputs, so the researcher must independently verify
that the underlying settings match. Declared temperature, medium, standard
state and settings must agree across the comparison.

The archived full frequency listing must support the recorded imaginary
modes, with one negative mode at each first-order saddle and none at a
minimum. Recorded path or sampling evidence may not contradict the energy
or modes. The direct-channel model accepts a positive activation free energy
up to 1,000 kJ/mol and a saddle above its product. These are the limits of
this workflow. Treat submerged barriers and reversible channels separately.

## Interpretation

ΔG‡ is the saddle Gibbs energy minus the shared reactant Gibbs energy,
converted to kJ/mol. ΔE‡ uses the corresponding electronic energies. The
table reports ΔΔG‡ relative to the lowest free-energy barrier among the
selected paths. No maximum along a sampled scan is substituted for a saddle.

With competing irreversible channels, equal transmission coefficients and
equal effective prefactors, the [Eyring equation](https://doi.org/10.1002/9781118468586.epoc1012)
gives a first-event share proportional to exp(−ΔΔG‡/RT). The shares sum
to 100% across only the included channels. A single path has no reported
selectivity. Shares do not predict isolated yields when other products,
conformers, unequal multiplicities of pathways or subsequent reactions matter.

An absolute barrier bound adds the reactant and saddle bounds. The common
reactant cancels in kinetic shares. The lower share uses the highest allowed
energy of that saddle against the lowest energies of its competitors. The
upper share reverses those choices. These are worst-case ranges over the
supplied bounds, without a probability distribution. Missing bounds leave
the relevant range blank. Review any disagreement in ranking between
electronic and free energies or any overlap of saddle energy ranges.
