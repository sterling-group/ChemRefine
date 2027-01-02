# Electronic structure in the 3D builder

Open **Home → Electronic structure**, choose a calculation from the
**3D builder**, or use the shortcut on a committed [Catalyst](catalyst.md)
structure. These calculations run on the computer hosting the desktop.
They use a local CPU engine and do not submit to a cluster or contact
a paid provider.

## Before you start

Install the desktop and the CPU solver together on a supported Linux
or macOS system. Use a checkout containing the electronic workspace.

```bash
uv tool install --reinstall --python 3.12 '.[gui,pyscf]'
chemrefine gui
```

1. Build or import a molecule. Check the position of every nucleus,
   the charge on each component and the resulting net charge.
2. Complete missing hydrogen positions on free ligands before assembly.
   Confirm the connectivity of an XYZ import. Accept or discard any
   uncommitted editing preview first.
3. Choose a mode, method and basis. **Review calculation** checks the
   electron count, orbital basis and required core potentials. It does
   not solve the electronic structure. Review the listed resources and
   settings, then select **Run locally** within five minutes.
4. Monitor the SCF and optimization steps or cancel the run. You can
   move to another page in the same window. The calculation uses the
   snapshot you reviewed. Any edit requires a new review before a
   different calculation can start.

The [solver guide](electronic-solver.md) explains basis availability,
limits, convergence criteria, stability restarts and assumptions.
One electronic worker runs at a time, including orbital and torsion
calculations. Each run is limited to two CPU threads and 30 minutes.
Keep the desktop session open. Closing it stops its worker. No unattended
resubmission or fallback occurs.

## Choose a scientific question

### Optimize one state

Select **Optimize**, a target multiplicity and the allowed number of
steps. Click an atom or use **Freeze atom** to hold its Cartesian
coordinates fixed. Select it again to release it. At least one atom must
remain movable. Bonds and ideal coordination geometry do not constrain
the optimizer.

The plot shows accepted geometries. Energy and maximum force have
independent vertical scales. Click the plot, drag the step slider or
select **Replay** to inspect the coordinates. Step zero is the input.
**Apply final geometry and spin** uses the final eligible state even if
the slider is displaying an earlier frame. The original atom order,
site assignments and pins are retained, and coordination distances and
angles are recalculated. Review any substantial changes in bonding.
**Undo** restores the previous graph. A converged force test does not
establish a vibrational minimum.

### Search for a ground-state candidate

Select **Spin search**. Choose two to eight multiplicities that could
reasonably describe this electronic system. The available values match
electron parity. The choice of states is a chemical assumption.

- Keep **Relax each state independently** off to compare states at one
  geometry.
- Enable it to optimize every multiplicity from the same starting
  structure. Check that the final structures describe the intended
  complexes. Frozen coordinates restrict the comparison.

Select a row to inspect its energy, spin expectation, internal stability
and atomic spin populations. When available, **Open orbital levels**
sends the selected state's orbital energy and occupation table to
[Orbitals](desktop-orbitals.md). A level diagram is distinct from a signed
volumetric surface. The state worker does not produce orbital cubes.

The ranking uses relative electronic energies at the selected level
of theory. A candidate is conditional on the tested states and
geometries. The program withholds an assignment when data are incomplete,
the lowest energies are too close or a diagnostic fails. In particular,
a single optimized multiplicity cannot establish a ground state. See
[spin analysis](spin-analysis.md) for the screening thresholds.

To check sensitivity, choose **New calculation** before applying a
result. Repeat the same search with another method or basis and use
**Compare another calculation**. Keep the graph, spin list and protocol
fixed. Each set uses its own lowest energy as zero. Incompatible,
incomplete or unresolved comparisons are rejected.

### Fit magnetic coupling

Select **Coupling** and specify two to four magnetic atoms in order.
For each site choose its local spin S. The worker uses twice-spin integers
internally. For two spin-½ sites, select S = 0.5 on both. The multiplicity
of the full molecule does not establish the local spins. Check the partner
sites, protonation and oxidation states independently.

The calculation uses one fixed geometry for all determinants. Inspect
the signs of the final atomic populations, which can differ from the
initial spin seeds. Spin colors show Mulliken spin populations at the
atoms. They do not depict a continuous spin density. Curved links label
fitted exchange constants, not chemical bonds.

Open **Spin multiplets** to inspect the spectrum of the fitted isotropic
Hamiltonian. Selecting a pair highlights the corresponding sites and
coupling in the viewer. A broken-symmetry determinant is not a pure-spin
state and cannot set the builder's multiplicity. The ground spin of a
fitted Hamiltonian is a separate result from an electronic spin search.

## Small reproducibility checks

Open **Try a small example** in the electronic panel. Loading an example
is undoable and does not launch the worker.

- **Stretched H₂** uses a 2 Å separation, HF/def2-SVP and two local
  spin-½ sites. It illustrates the sign convention and spin-resolution
  checks. You can switch to Optimize, choose a singlet, freeze one atom
  and watch the other move toward it.
- **Copper dimer** is a constructed chloride-bridged Cu(II) pair.
  HF/STO-3G is a deliberately small diagnostic test. A converged
  determinant may still be unstable. If that happens, inspect the
  warnings and leave the fit unresolved. This example does not supply
  a validated exchange constant for a real material.

## Save the evidence

The desktop retains up to eight jobs in memory. Enable automatic recovery in
[Sessions](desktop-sessions.md) to keep completed results after restart.
Use **Calculation history**
to reopen a run. If the structure no longer matches the source, the
calculation remains available for inspection and export but cannot
overwrite the builder.

Choose an existing folder and **Export calculation** before closing
the window. Each export creates a private directory containing the
reviewed geometry, settings, raw rows and diagnostics in JSON, plus
state and spin-population CSV files. Where available, it also contains
separate XYZ trajectories, optimization histories, orbital tables,
coupling and multiplet tables, and SVG, PDF and 600 dpi PNG figures.
The JSON uses zero-based indices. Human-facing atom and row numbers
start at one. Treat incomplete trajectories as diagnostics only.
