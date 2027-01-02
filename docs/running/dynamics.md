# Reaction dynamics

Open **Dynamics** on the desktop. Each tab starts with an illustrative model.
Calculations start on the action button. Editing any input clears the previous
analysis. Save a project record to keep the inputs, their SHA-256 digest and
the numerical arrays together.

## Batch trajectories

The **Concentrations** example starts with 0.5 M each of A and B. These form
an intermediate I reversibly, and I gives two competing products P and Q.
Choose **Solve trajectories** to inspect concentrations, compare light and
heavy variants and select a cell on the temperature–pressure map. At 300 K
and 1 bar the light example gives about 69.04% P, the fraction expected from
the 2 kJ/mol barrier difference between the two irreversible exits.

For an editable model use a separate line per species.

```text
A | 0.50 | 1 | -
B | 0.50 | 1 | -
I | 0 | 2 | -
P | 0 | 2 | product
Q | 0 | 2 | product
```

The fields give name, initial molarity, a conserved positive weight and role.
Here each molecule of I, P or Q contains two starting units. The weighted
total must be conserved step by step. Check stoichiometry, atom and charge
balance independently. Names begin with a letter. No spaces, operators or
expressions are needed.

```text
A + B -> I | 65 | 75
I -> P | 70 | -
I -> Q | 72 | -
```

Each step has a reaction, forward activation free energy and reverse
activation free energy in kJ/mol. Use a dash for irreversible steps. Integer
coefficients such as `2 A` specify both stoichiometry and elementary reaction
order. Every absorbing product starts at zero. Products have no outgoing
steps. The manual editor accepts up to 18 species, 30 reactions and at most
three molecules on each side.

The homogeneous constant-volume model integrates `dc/dt = S v(c)`. Each
directed flux is `v = k ∏ cᵢ^νᵢ`, with ν the reactant coefficients for that
direction. Eyring rates use unit transmission, a 1 M standard state and
`k = (k_B T / h) exp(−ΔG‡ / RT) (1 M)^(1−order)`. Manual barriers are held
fixed during the temperature scan. Temperature dependence is a sensitivity
test unless supported by temperature-dependent inputs.

**Load current reaction network** copies a snapshot of the existing network.
The server reopens pinned archive references, checks unchanged observations
and enforces the original kinetic eligibility rules. A review, confirmed
convergence and termination, mode evidence, valid barriers and a suitable
Gibbs or H/S model remain necessary for an archived input. Electronic energy
alone never supplies a rate. Imported channels retain their transmission
factors and reversible saddles. H and S remain fixed during temperature scans.
The batch starts at the selected network state. First arrival at a product
absorbs that fraction of the population. No catalyst renewal is applied.

First-order concentrations use the exact linear matrix exponential. Higher
orders use implicit BDF with relative tolerance 2 × 10⁻⁸ and absolute tolerance
10⁻¹² M. The solver checks for failed integration, negative concentrations and
a relative balance discrepancy above 10⁻⁶. Excessively stiff or slow solves
can be refused. Narrow the conditions, shorten the time or disable sampling.

### Selectivity, isotope response and uncertainty

The map evaluates five temperatures and five logarithmically spaced pressures
at the observation time. A cell shows the selected product concentration as
a fraction of the molar sum of absorbing products. Totals at or below 1 nM
are unresolved. No selectivity is assigned to such cells.

- The explicit pressure factor is `(P / 1 bar)^n` on a single chosen step.
  It models an imposed kinetic sensitivity. A reaction network with existing
  standard-state pressure dependence must use zero extra order.
- The heavy variant divides both rates for the chosen step by the supplied
  light/heavy rate ratio. This preserves their equilibrium ratio. Its
  finite-time total product response depends on all steps and can differ
  substantially from the intrinsic isotope factor.
- The ±σ map scenarios shift that one light barrier by one specified standard
  deviation in kJ/mol. These two scenarios isolate local sensitivity.
- At the starting temperature and pressure, the uncertainty table reports
  5th, 50th and 95th empirical percentiles for final light concentrations.
  It uses 32 independent Gaussian barrier draws with seed 20270102. Forward
  and reverse rates share each step's shift. Negative-barrier draws are
  excluded. At least half must remain. The intervals describe the supplied
  error model, with limited sampling resolution.

## Energetic span

Enter one exergonic catalytic cycle on a single kJ/mol scale, pairing every
intermediate Iᵢ with the saddle Tᵢ that follows it. The final saddle leads to
the first intermediate shifted by the reaction free energy ΔGᵣ. For a pair
of saddle i and intermediate j, define `Dᵢⱼ = Tᵢ − Iⱼ`, adding ΔGᵣ if i < j.
The largest D gives the energetic span. The exact single-cycle turnover
frequency uses all pairs, evaluated with a log-sum-exp for numerical stability.

```text
TOF = (k_B T / h) [1 − exp(ΔGᵣ / RT)] / Σᵢⱼ exp(Dᵢⱼ / RT)
```

Normalized row and column sums quantify control shares. Inspect these shares
when several terms are close. This [energetic span model](https://doi.org/10.1021/ar1000956)
assumes fixed activities, a single cycle and unit transmission.

## Vibrations and ensembles

On **Ensembles**, supply conformer name, base energy in kJ/mol, positive integer
degeneracy and positive vibrational frequencies in cm⁻¹. Use a common reference
and the same number of modes for each conformer. Include all desired
nonvibrational corrections in the base. Exclude zero-point and thermal
vibrational contributions from this input to avoid counting them twice.

The [Grimme quasi-RRHO approach](https://doi.org/10.1002/chem.201200497)
interpolates harmonic and free-rotor entropies with harmonic weight
`1 / [1 + (ν₀ / ν)^4]` and limiting inertia 10⁻⁴⁴ kg m². ZPE and thermal
vibrational energy remain harmonic. The cutoff defaults to 100 cm⁻¹.
For conformer free energies Gᵢ and degeneracies gᵢ the ensemble evaluates
`−RT log Σᵢ gᵢ exp(−Gᵢ / RT)`. Check for duplicate conformations and consistent
symmetry factors before assigning degeneracies.

## Vibrational isotope effect

Enter matched light and heavy reactant and saddle spectra. Each TS line must
have exactly one negative frequency, excluded from the vibrational partition
function. Remove rigid motions. Enter any other contribution to the heavy
minus light activation free energy separately in kJ/mol. The displayed factor
is `exp[(ΔG‡heavy − ΔG‡light) / RT]`. With the default zero extra term it
includes only vibrational contributions. Tunneling, isotope-dependent
transmission and rotational or translational corrections are outside that
default. Transferring the factor sets the batch start temperature and holds
the factor fixed during its scan.
