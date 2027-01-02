# Transition-metal chemistry

Open **Metal lab** in the desktop. Oxidation and spin enumeration, ideal coordination isomers and SOC text analysis work offline without an electronic structure installation. The other panels show a calculation for review before they run.

## Choose metal states

For neutral Fe(NH₃)₄Cl₂, enter `Fe`, ligand charges `0 0 0 0 -1 -1` and total charge `0`. Choose **Enumerate**. The result is formal Fe(II), d⁶, with possible multiplicities 1, 3 and 5. The enumeration assigns no energetic preference.

- Enter up to four metal sites, for example `Fe:2/3 Fe:2/3`. Each suffix restricts that site's oxidation states. Without a suffix the search uses all integers giving zero through ten d electrons.
- Enter one formal charge per ligand, including bridging ligands once. Use `0/-1` to try alternative assignments. **From ionic sketch** sums charges for each connected nonmetal fragment after excluding the metals. Check protonation, explicit H and formal charges before using this shortcut.
- The program conserves charge, computes the formal d count as group number minus oxidation state, and enumerates local twice-spin values from the parity minimum to the smaller of the electron and hole counts. It couples the local spins by angular-momentum addition. These assumptions omit ligand spin, non-innocent bonding and delocalization. Review unusual assignments against a bonding model. See the [IUPAC definition of oxidation state](https://goldbook.iupac.org/terms/view/O04365/1000).
- Select a row and choose **Compare multiplicities in sketch**. This transfers the allowed multiplicities for that charge assignment to the reviewed electronic solver. For two to four magnetic centers, **Use local spins for broken symmetry** transfers the selected positive local 2S values. The sketch must have the same charge, metal order and explicit hydrogens. Check ligand identity yourself. Only spin choices transfer. No formal charge, bond or geometry is changed.
- In the solver, inspect the sites, method and basis before confirming. The high-spin reference and collinear spin reversals are evaluated at the same geometry. Inspect site populations, ⟨S²⟩, convergence and stability before interpreting the exchange fit. A broken-symmetry projection is not a spin eigenstate.

## Compare coordination arrangements

Choose **Coordination isomers** and enter identical labels for equivalent monodentate ligands. Try `NH3 NH3 NH3 NH3 Cl Cl` on an octahedron for cis/trans, or `NH3 NH3 NH3 Cl Cl Cl` for fac/mer. Each row is one class under proper spatial rotations of the ideal sites. Select a row to see the numbered projection. Dashed bonds recede from the viewer. A mirror number points to a distinct partner. **Self** denotes a superimposable mirror.

The calculation covers square planar, tetrahedral, trigonal bipyramidal, square pyramidal, trigonal prismatic and octahedral shapes. It counts ligand placements, excluding chelation constraints, linkage modes, steric feasibility, internal ligand stereochemistry and relaxation. See [Structures of Metal Complexes](https://chem.libretexts.org/Bookshelves/Inorganic_Chemistry/Inorganic_Chemistry_%28Saito%29/06%3A_Chemistry_of_Transition_Metals/6.01%3A_Structures_of_Metal_Complexes).

## Run a local calculation

Use plain, nonperiodic XYZ in Å with all hydrogen coordinates. Atom numbers start at 1. Each charge and multiplicity must agree with the electron count. The local PySCF worker supports 1–48 atoms from H to Kr, up to 220 basis functions, charge −12 to +12 and multiplicity 1–15. Check basis availability during review.

1. Set the method and basis. HF uses RHF or ROHF. PBE and PBE0 use RKS or UKS with a level-3 grid. The basis choices are STO-3G and def2-SVP. STO-3G is for small demonstrations. Compare methods and basis sets before drawing chemical conclusions.
2. Select **Review local calculation**. This checks the state and basis without solving. Then select **Confirm and run locally** within five minutes. A changed plan requires fresh review. Repeating an identical confirmed request returns the same job.
3. The worker shares the desktop electronic CPU slot, requests two threads and has a 30-minute timeout. A calculation can be cancelled. Results require converged references, finite energies and ⟨S²⟩ within 0.10 of the target. Inspect orbital character and possible root changes separately.
4. Review **Provenance and evidence** for coordinates, inputs, engine version, energy in hartree and diagnostics. The eight most recent jobs remain available in the current window. Capture the result in a project or add a note or diagram to Publication before closing. Project captures are snapshots. Drafts contain no launch approval.

### Spin crossover and MECP

**Spin crossover** translates all moving rows by the same vector. The first moving row and fixed anchor define the varied distance. The two multiplicities are evaluated at each of 3–21 common geometries. The diagram subtracts one minimum over both series. The reported gap is B minus A in kJ/mol. The program linearly interpolates sign changes and lists exact sampled zeros. A rigid scan can miss a crossing elsewhere.

Select a sample and choose **Use selected point as MECP seed**, or enter a geometry directly in **MECP search**. A small test input uses charge 0, multiplicities 1 and 3, HF and STO-3G.

```text
3
Methylene
C 0 0 0
H 0.87 0 0.68
H -0.87 0 0.68
```

The search minimizes the mean energy subject to equal energies using SLSQP with analytic gradients. It stops after 48 iterations or 96 geometry pairs. A **stationary crossing candidate** requires optimizer success, absolute gap at most 10⁻⁶ Eₕ, gradient-difference norm above 10⁻⁷ Eₕ/Å and residual tangent gradient norm at most 10⁻⁴ Eₕ/Å. The desktop recomputes these tests from the final pair. The plot tracks optimizer steps and does not describe a reaction path. No projected Hessian, seam-minimum certification, state tracking or spin–orbit mixing is included. For the distinction between locating and characterizing a crossing, see [MECP theory and projected frequencies](https://www.faccts.de/docs/orca/6.1/manual/contents/structurereactivity/mecp.html).

### Active space for CASSCF

Enter literal element shells separated by commas, such as `Fe 3d, O 2p`. Each target covers every matching atom. Start with **Also optimize with CASSCF** cleared. AVAS projects the HF orbitals onto MINAO shells. Occupied and virtual orbitals enter at or above the threshold. All singly occupied orbitals are retained by construction. The result includes the electron and orbital counts, determinant dimension at fixed spin projection, AO labels and selected starting orbital coefficients. The displayed indices refer to the AVAS blocks.

For a small test, use the methylene example and target `C 2p` at 0.20. To optimize, enable CASSCF and review again. This reruns selection and optimizes only spaces with 2–5,000 determinants, up to 8 active orbitals and up to 100 basis functions. Larger spaces are never silently truncated. Review the final spin, natural occupations and sensitivity to the targets and threshold. See [PySCF AVAS](https://pyscf.org/pyscf_api_docs/pyscf.mcscf.html#module-pyscf.mcscf.avas) and [CASSCF active-space choices](https://pyscf.org/user/mcscf.html).

### Ligand binding

Enter every row of the departing ligand and choose its charge, multiplicity and the remaining fragment's multiplicity. The remainder is the exact complement and receives the residual charge. Review all three states. The vertical dissociation energy is the sum of the two isolated fragment energies minus the complex energy. Binding uses the opposite sign. The program flags fragment spins that cannot couple to the parent spin.

The fragments retain their complex geometries and use their own basis functions. No counterpoise, relaxation, solvent, zero-point or thermal correction is applied. These electronic energy differences are distinct from binding free energies.

## Analyze external spin–orbit results

**SOC input** generates an ORCA 6 B3LYP/def2-SVP TD-DFT/TDA input with `DOSOC TRUE` for a closed-shell singlet. The user must check the reference, number of roots and appropriateness of this basis. The panel neither installs nor runs external software.

In **SOC analysis**, identify the job, program version and method. Paste one block starting with `CALCULATED SOCME BETWEEN TRIPLETS AND SINGLETS`, including the `cm-1` unit line and `T S Z X Y` header. Each row must contain distinct triplet and singlet root indices as a pair and three complex components. The analysis preserves the printed Cartesian order and computes the norm from all six real and imaginary parts. RMS is that norm divided by √3 for equally populated triplet sublevels. Neither value establishes a transition rate. Check the full output for convergence and root assignments. The excerpt stays labelled as external evidence, separate from local calculations.

For the input format and the distinction between summed and averaged coupling strengths, see the [ORCA SOC tutorial](https://www.faccts.de/docs/orca/6.1/tutorials/spec/SOC.html) and [excited-state dynamics manual](https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/esd.html).
