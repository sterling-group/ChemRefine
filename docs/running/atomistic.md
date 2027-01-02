# Molecular dynamics

Use **Molecular dynamics** to propagate atomic coordinates in an isolated cluster
or molecule. For kinetic rate equations, use **Dynamics**.

## Try a short calculation

1. Select **Water · MMFF94**. For a small plumbing check choose 24 steps, save
   every 2, discard 2 and use 8 bins. Choose **Review settings**. Check the
   inferred connectivity, the selected distance (one-based atom rows) and
   the force-evaluation budget.
2. Choose **Confirm and run locally**. Review alone evaluates no forces.
   Each ticket belongs to a single input and expires after five minutes.
   Refresh the session list after any interrupted request. Retrying the same
   confirmed ticket returns its original job.
3. Play the trajectory or select a time on the trace. Drag to rotate and
   scroll to zoom. Inspect the energy, temperature, distance and RMSD.
   Picking a cluster jumps to its first member. **Use frame as new input**
   starts a new geometry draft with fresh velocities on the next confirmed run.
4. Save the movie and data in an existing local parent folder. The new private
   folder contains a fixed-camera GIF (up to 100 frames in the chosen window),
   one full saved-frame XYZ per window, a CSV trace, and a JSON record including
   input geometry, settings, versions, histogram counts and hill centers.
   The CSV starts cluster and window numbers at one. JSON indexes start at zero.
   The eight newest launches stay available in this window. Capture the record
   in a project or export before closing.

This short check exercises the controls. A few femtoseconds cannot establish
equilibration or a converged free energy.

## Geometry, potentials and limits

Paste plain XYZ in Å or take the coordinates from a builder. Use explicit
hydrogens, natural masses and 2–96 atoms. Check the charge, spin and units.
The viewer draws distance guides. Builder connectivity does not cross XYZ.

| Choice | Interpretation |
| --- | --- |
| Classical MMFF94 | RDKit infers one fixed topology. Inspect its SMILES before running. Closed-shell molecules only. Interfragment nonbonded terms are enabled. The [native force field](https://www.rdkit.org/docs/cppapi/classForceFields_1_1ForceField.html) returns kcal/mol and Cartesian gradients. |
| Classical Lennard-Jones | One neutral species, no periodic cell or pair cutoff. The [12–6 potential](https://docs.lammps.org/pair_lj.html) uses ε in eV and the zero-crossing σ in Å. The argon preset is illustrative. |
| Ab initio | [PySCF analytic gradients](https://pyscf.org/pyscf_api_docs/pyscf.grad.html) with a fresh RHF or UHF solution at each position. H–Ar, at most 16 atoms, 170 basis functions and 200 total steps. Choose STO-3G or def2-SVP. Failed SCF convergence or spin-square deviation above 0.1 stops the run. No excited-state following or stability proof. |
| Machine learning | An installed [MACE ASE calculator](https://mace-docs.readthedocs.io/en/latest/guide/ase.html) with a local MACE-OFF checkpoint for neutral closed-shell molecules. Verify the model's training domain, elements, units and provenance. Up to 4,000 total steps. |
| Recorded XYZ | Load 2–801 ordered frames, confirm that each row tracks the same nucleus, and specify the uniform interval in fs. Coordinates yield geometry statistics and occupancies only. This reader cannot infer velocities, bias history or a canonical ensemble. |

The model loader is restricted to a checkpoint selected by the local operator
before launching the desktop. Set `CHEMREFINE_ATOMISTIC_MODEL` to its absolute
path and `CHEMREFINE_ATOMISTIC_SHA256` to an independently trusted digest.
Only use trusted model files because model deserialization can execute code.
The worker checks the digest on review and again before loading the verified
bytes in private scratch space. No project supplies executable paths and no
model is downloaded. The worker requires the installed model package and
ChemRefine in its environment.

The private CPU worker uses two threads and a 30-minute deadline. The total
budget across windows is 40,000 classical steps, 801 saved frames and 32,000
saved atom positions. The stride must divide the number of steps.
Choose a step well below the fastest vibrational period and check energy
drift at a smaller step. The 1 fs molecular and 5 fs pair-model caps do
not establish stability.

## Ensemble and enhanced sampling

The integrator uses [ASE units](https://docs.ase-lib.org/ase/units.html).
Maxwell velocities and the stochastic kicks have zero net linear momentum.
Rotations remain active, giving 3N − 3 kinetic degrees of freedom. The seed
generates independent streams per window. Nonzero friction selects
[BAOAB Langevin dynamics](https://docs.lammps.org/fix_baoab.html) in ps⁻¹.
Zero friction gives unbiased velocity Verlet with constant total energy in
the small-step limit. Temperature and instantaneous total energy fluctuate
under the thermostat.

The distance coordinate is the straight-line separation of the selected
rows. Distance histograms use **every** post-discard integration step.
The initial geometry remains in playback. Potential, added bias and kinetic
energies are reported separately in eV.

- Unbiased canonical runs estimate the relative distance profile from
  −kBT ln P. It includes radial entropy. A second plot uses a joint histogram
  of distance and mass-weighted radius of gyration when there are at least
  three atoms, 64 saved production frames and variation on both axes.
- [Standard metadynamics](https://www.plumed.org/doc-v2.9/user-doc/html/_m_e_t_a_d.html)
  deposits a constant-height Gaussian after each production interval.
  The added energy at the deposition point includes the new hill. Its force
  there vanishes. The displayed negative final bias is an exploratory
  filling estimate. It has no reweighting or convergence guarantee.
- Each umbrella window begins at the supplied geometry with an independent
  velocity draw. The spring adds ½k(r − r₀)². Allow enough equilibration for
  each center. [Binned WHAM](https://pmc.ncbi.nlm.nih.gov/articles/PMC2736582/)
  solves normalized window offsets in log space to a dimensionless change
  below 10⁻⁹ within 4,000 iterations. Adjacent histograms must share occupied
  bins. The reported overlap sums the binwise minimum of the two normalized
  histograms. Check sensitivity to bin width and window spacing.

Empty bins stay blank. Relative energies use the lowest sampled value as
zero. Short runs, poor overlap, large hills and serial correlation can distort
the result. Repeat with independent seeds, inspect block stability and assess
uncertainty separately. These estimates do not correct for autocorrelation.

## Structural analysis

RMSD and per-atom RMS fluctuations use an unweighted proper rigid fit to the
first saved frame, with no reflections or atom permutations. Radius of gyration
uses the center of mass. Clustering compares each geometry with existing
leaders by fitted RMSD and assigns the nearest within the cutoff. Otherwise
the frame becomes a new leader. Results depend on frame order. All saved
frames, including equilibration and every umbrella window, enter these
descriptive summaries. Counts do not establish basin probabilities.
