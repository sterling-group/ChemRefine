# Reaction network

Open **Reaction network** in ChemRefine Desktop to edit a small mechanism, test a
thermodynamic assumption or compare competing channels. All calculations run in
the local desktop process. The tool does not launch an electronic structure job.

## Try the two-channel example

1. Choose **Competing paths**. This replaces the current model. Save any edits in
   the desktop session first.
2. In the map, the double arrow connects the reactant to a bound intermediate.
   Two exit steps form products A and B. Drag the states to arrange the map.
   Select a numbered ‡ or use **States and steps** to edit it.
3. At 298.15 K the supplied illustrative model gives about 81% A and 19% B.
   Both paths share the same intermediate. Their relative activation free
   energies determine this split. Product well depths alone cannot predict it.
4. In **Temperature response**, move the sample slider toward 430 K. The larger
   activation entropy on route B makes it more competitive as temperature rises.
   The vertical marker identifies the selected calculation along the log-rate curve.
5. In **Standard states and turnover**, set the mean regeneration time to 0.10 s.
   The turnover frequency drops below 10 s⁻¹. Selectivity is unchanged because
   the specified reset returns to the same state after either exit.
6. Choose **Add to report** to capture the current diagram in
   [Publication](publication.md). Choose **Export data and figures** to save the
   numerical evidence, CSV tables, vector PDF and SVG, and a 600 dpi PNG. A
   temperature sweep adds a long-form CSV. The export uses a new directory in
   an existing local folder.

The example is synthetic. For populations alone, choose **Conformers** and
edit the relative Gibbs energies and degeneracies. A list without any absorbing
products can have an equilibrium distribution even though it has no product rates.

## Build a model or bring in a measured profile

**New model** starts with one state. Add states, mark products as absorbing,
then add steps and choose their endpoints. Energies may be in kcal/mol, kJ/mol
or Hartree. Changing units rescales the entries. Enter each saddle on the **same
energy zero** as the wells. A blank saddle marks an unmeasured step with a dashed
line. The model allows up to 36 states and 60 steps, including parallel steps.

To reuse observations, open **Results**, assemble a reaction diagram with a
common first-state zero and preview it. Choose **From Results** in the network.
The importer merges occurrences by pinned revision, step and row. Every branch
must start at that same reactant and end at a product. Repeated observations
need consistent roles. Each saddle goes between two distinct minima. A shared
saddle is counted once when the endpoints also match.

The archive copy keeps its assignments and energies pinned. Each step initially
points in the order shown in Results. Check mode assignments, methods,
temperature, solvent and standard states before enabling the rate calculation.
This requires recorded convergence, normal termination, method metadata,
no imaginary frequencies for minima and one recorded imaginary mode at every
saddle. A negative frequency alone cannot establish the reaction path. Check the
displacement vectors and endpoint connectivity, including an IRC where needed.
**Make an editable copy** removes the evidence links so that you can explore a
manual hypothesis. Original archived results remain unchanged.

## Thermochemical conventions

- **Gibbs energy** uses the supplied free energies. For a sweep, the underlying
  inputs stay fixed. This is a sensitivity test. Accurate predictions across
  temperature need temperature-dependent free energies.
- **H and S** evaluates `G(T) = H − TS` with entropy in J mol⁻¹ K⁻¹. The code
  converts the energy unit before subtracting. H and S stay fixed. Heat capacity
  changes, tunneling and automatic low-frequency corrections are outside the model.
- Electronic, enthalpy-only and zero-point-corrected energies can be plotted.
  The workspace requires a Gibbs model before it computes rates or populations.
- **Pressure → concentration** adds `RT ln(c° RT / p°)` per independently
  translating species, using coherent units. Enter pressure in bar and
  concentration in mol/L. With the default 1 atm and 1 mol/L at 298.15 K this
  adds about 1.89 kcal/mol per species. The inverse transformation changes
  the sign. If two free solutes form one complex, set their reactant count to
  two and the complex count to one. Set the saddle count explicitly too. This
  ideal reference conversion supplies neither solvation nor activity coefficients.
- A degeneracy of `g` contributes `−RT ln(g)` to the effective energy. Keep
  the default of one when symmetry or spin weights are already included. The
  **Boltzmann** column normalizes `exp(−Gᵢ/RT)` over all displayed minima. It
  describes a hypothetical equilibrated set only when the members are physically
  interchangeable on that reference. Reactive product shares come from the
  separate first-passage calculation.

## What the kinetic model solves

The model follows one conserved center between states with constant reservoir
activities. Supply **effective first-order** barriers at those activities.
Absolute binding concentrations, mass-action depletion, competing centers,
surface coverage interactions and reactor transport require a more general
kinetic model. The molarity setting changes the standard reference only.

Each enabled direction uses the [transition-state expression](https://goldbook.iupac.org/terms/view/T06470)
`kᵢⱼ = κ (kᴮ T/h) exp[−(G‡ − Gᵢ)/RT]` in s⁻¹. A reversible step shares a saddle
and transmission factor in both directions, so the forward-to-reverse rate
ratio is `exp[−(Gⱼ − Gᵢ)/RT]`. Steps from one state compete through their sum.
See the [master equation treatment](https://chem.libretexts.org/Bookshelves/Physical_and_Theoretical_Chemistry_Textbook_Maps/Non-Equilibrium_Statistical_Mechanics_%28Cao%29/01%3A_Stochastic_Processes_and_Brownian_Motion/1.02%3A_Master_Equations)
for the probability flow behind this construction.

1. Divide the outgoing rates by their sum to obtain a jump matrix P. Product
   rows are zero. Solve `(I − Pᵀ)v = e_start` for expected visits.
2. For each transient state, residence time is visits divided by total exit rate.
   Summing these gives the mean first-passage time. Multiplying each residence
   by its directional rate gives expected events, including revisits.
3. The terminal visits give first-arrival product shares. Their sum must be
   one to within 10⁻⁷. With one product per independent regeneration cycle,
   turnover is `1 / (mean passage time + mean reset time)`. Without this
   assumption the interface labels the inverse passage time separately.
4. **Rate control** is the decrease in log frequency divided by 0.001 after a
   0.001 RT increase in one saddle energy. Both directions shift together.
   This is a local finite-difference sensitivity at fixed well energies.

For a check, two irreversible exits with a common source, equal κ and barriers
differing by `RT ln(2)` give 2:1 product shares. For `R ⇌ I → P` with
forward, reverse and exit rates a, b and c, the mean first-passage time is
`1/a + 1/c + b/(ac)`. Both checks are covered in the offline tests. Rates are
withheld for disconnected or trapped states, incomplete or submerged barriers,
extreme numerical ranges or unstable linear solves. The energy diagram and
the specific reason remain available.
