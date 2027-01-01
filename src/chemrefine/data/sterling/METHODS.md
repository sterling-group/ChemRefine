# Reproduction notes

These are portable method reconstructions. The [source list](NOTICE.md) distinguishes the authors' data, independent inputs, and external software. A valid YAML file means ChemRefine can read the inputs. Numerical agreement, convergence and the identity of a saddle require separate checks.

## Running a study

- Open `Browse.html` or [the workflow index](WORKFLOWS.md). Each **individual** folder contains `input.yaml`, `seed.xyz` and the required `templates/`. The header placeholders have been replaced with portable local defaults. The starting budget is four CPU cores per pipeline. CUDA jobs request one GPU. The runner processes workflows sequentially.
- `python study.py copy CASE NEW_FOLDER` expands the pinned database graph and deduplicates shared species. A whole paper also brings its external companion files. The copy stores the input checksums in `study.json`. Supply executable paths at copy time. Use a path without spaces for ORCA.
- With a copy in place, use `python study.py plan NEW_FOLDER`, then `python study.py resume NEW_FOLDER --only ID` for a reviewed calculation. Review input scripts before running them. For an edited scientific input, use the raw output and label it as a new protocol. The comparison report refuses inputs changed since copying.
- The report combines matched IDs and explicit coefficients. It leaves missing results blank. When a new run supplies all ingredients it calculates the observable and its difference from the source value. Free energies require a successful frequency calculation and the correct type of stationary point. A frequency count alone cannot establish chemical identity.
- The publication collection contains **no access grants for computation**. External programs, model checkpoints and appropriate compute resources must be available on the machine running the job. A database import never starts a calculation.

## C1–C7 · ChemRefine demonstrations

The [journal data](https://doi.org/10.1021/acs.jctc.5c01881.s002) include separate spreadsheets, input templates and final geometries. The [protocol supplement](https://doi.org/10.1021/acs.jctc.5c01881.s001) and [open manuscript](https://doi.org/10.26434/chemrxiv-2025-cvg1x) differ in some details. Where the templates and prose disagree the alternative is identified below.

**C1.** The dimethylaniline workflow retains 95% cumulative Boltzmann weight followed by a 10 kcal/mol DFT window. A DFT-only CPU branch uses the deposited dimethylaniline coordinates. Eight panel jobs use the already deposited geometries, one file per species. This prevents global sorting of unrelated molecules. Evaluate (charge, multiplicity) = (−1, 2), (0, 1), (+1, 2) with each method. Use E(neutral) − E(anion) for reduction and E(cation) − E(neutral) for oxidation. These reproduce the sign convention in the final spreadsheet. The fixed-geometry panel and CPU branch use RIJCOSX AutoAux. The full single-molecule ladder uses def2/J and TightSCF. The diffuse anion can converge to different solutions. Inspect the orbitals, spin expectation and auxiliary basis before comparing energies. The reference panel uses UMA-S-1 with the OMol head and ωB97X-D4/ma-def2-TZVPP. Report gaps in eV. Recompute MAE and RMSE from paired differences. The spread of a single model's absolute energies has no electrochemical interpretation.

**C2.** The 49-atom heme is C₂₄H₁₈FeN₆. The quintet optimization uses B3LYP-D4/def2-SVP with def2-TZVP on Fe. DFT and UMA then score the same coordinates. Compute each gap as E(state) − E(quintet). The sheet's printed gap column reverses this sign. The CPU-only variant starts from the deposited final frame and omits the optimization and UMA stages.

**C3.** The complete workflow uses the ma-def2-TZVPP TDDFT basis specified on S18. The alternative uses def2-TZVPPD from the deposited template. Compare like spectra, retain oscillator strengths, and keep the vertical energy gap separate. The spreadsheet's repeated step-4 label cannot unambiguously supply a step-5 singlet energy. Export an ORCA 6 absorption table with `python study.py spectrum FILE.out --kind uv`.

**C4.** The relaxed scan uses atom pairs 19–5 and 17–6, indexed from zero. Five high-energy structures enter the saddle search, three enter an explicit OptTS/Freq step with TS-targeted normal-mode sampling. The report checks that one imaginary mode moves both forming bonds in phase. It uses a 0.05 minimum absolute projection in the normalized mode as a screening heuristic. Inspect modes and endpoints manually. The main job follows the manuscript for the final single point. The separate archive score retains the UKS, GuessMix, ωB97X-D3BJ and CPCM settings of the deposit. Compare the same two-dimensional coordinate path on each available ML potential. Verify each checkpoint's training domain.

**C5.** The fresh search follows the archive's PBE step. A second calculation takes the first 15 deposited low-energy structures and includes D4 with PBE as in the manuscript. A third evaluates B2PLYP-D4 on the 15 optimized structures. The source spreadsheet contains six energy blocks, the supplied workflow only five stages. The reported rank of the original winner is 11 in block six. Preserve identities after reordering. A newly generated ensemble can have different members.

**C6.** The free host is neutral. DOCKER assigns −1 to chloride. All subsequent steps explicitly set −1 for the entire complex. The native GFN2-xTB option works for the conformer examples in ORCA 6.1.1. For DOCKER and SOLVATOR make an external xTB executable available, for example via `XTBEXE`, and check its parameter files. The hydration series contains 31 inputs, the bare complex and 1–30 waters. Keep every size. Calculate G(n) − G(n−1) − G(water) in identical conventions. The first positive increment in the deposit occurs at water 8.

**C7.** The workbook provides metrics and an initial ensemble, but no complete split assignment or trained checkpoints. This collection keeps the following experiments separate.

| Selection | What it runs |
|---|---|
| `c7-quick` | A CPU software test with native xTB energy and force labels and one epoch of scratch MACE. |
| `c7-prepare` | The full 470-geometry starting ensemble. Optimize with ωB97X-D4/def2-SVP, SMD(o-dichlorobenzene) and compute modes. This is expensive. |
| `c7-goat` | A separate stochastic search when a new ensemble is wanted. |
| `c7-{equilibrium,nms,mixed}-{scratch,tune}` | Six ready-to-run 16-frame pilot datasets, DFT labels via EnGrad, then MACE or MACE-OFF fine-tuning. Resolve any replay-data requirements before launch. |

Pilot structures come from independent native GFN2-xTB optimizations and numerical frequencies on the first 16 deposited conformers. Each had 90 real vibrational modes. The seeded sampler selects one mode and one sign per structure, using a 0.15 Å norm across all atoms. The mixed set uses disjoint parents. The production preparation command below instead uses the completed DFT minima. It creates six new fitting inputs and estimates an epoch count near 3,200 optimizer updates. Replay batches and the actual training log determine the achieved count.

```bash
python study.py copy C7 decane --orca /absolute/path/to/orca
python study.py plan decane --only c7-quick
python study.py resume decane --only c7-quick
# After separately running and checking all of c7-prepare
python study.py decane decane dft-sets --orca /absolute/path/to/orca
python study.py plan dft-sets --only c7-mixed-tune
```

The new fit uses named train, validation and test files. Compare the achieved counts with Table S3. Its training/validation/test rows are 362/40/45, 320/35/40 and 569/63/158, which do not all follow the stated 80/10/10 split. Do not assume exact membership or identical data augmentation. Confirm the reported RMSE units from raw training logs before comparison.

For dynamics use the MACE environment and a **trusted** local checkpoint produced by the fit. The driver uses 298.15 K Langevin dynamics by default. Time and ensemble choices are explicit reconstruction settings.

```bash
python decane/external/decane/dynamics.py decane/c7-quick/outputs/step2_fit/train/train.model decane/c7-quick/seed.xyz md-check --steps 100
python study.py trajectory md-check/trajectory.traj > decane-metrics.csv
```

Check the checkpoint name and specify `--head` for a multihead fit. The quick model only tests data flow. The analysis exports aligned RMSD, mass-weighted radius of gyration, nine C–C distances and seven signed torsions per frame. The external ORCA input files are short 10-step checks. Run each in its own directory beside the supplied seed. The xTB dynamics input uses native GFN2-xTB with SMD as an explicit alternative to the manuscript's CPCM-X. The manuscript discusses about 100 ps while captions S4–S6 in the journal supplement say about 100 ns. Establish the target trajectory length before budgeting production work.

## J1–J2 · Iron carbene transfer

The [article's computational methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC13894299/) explicitly identify ChemRefine. The new jobs start at deposited stationary points. A geometry optimization or OptTS/Freq calculation precedes a single point at the higher level. A new mechanistic search would additionally repeat the spin-dependent relaxed scans.

- Use B3LYP-D3(BJ)/def2-SVP with def2-TZVP on Fe, followed by ωB97X-D3(BJ)/def2-TZVPPD. Model the environment with CPCM ε = 4. The calculations request quasi-RRHO treatment, a 100 cm⁻¹ reference frequency and 298 K. Add the spreadsheet's 1 atm to 1 M correction once. Confirm electronic entropy in the thermochemistry section before adding any spin factor externally.
- Restricted and broken-symmetry singlets have separate inputs. The latter use UKS GuessMix and a triplet single point at the **same geometry**. For approximate spin projection the analysis uses E(BS) + [E(BS) − E(T)] × ⟨S²⟩BS / [⟨S²⟩T − ⟨S²⟩BS]. Inspect spin densities and stability. A converged SCF can still give an unintended state.
- Compare open-shell H transfer against each polar conformer. The spreadsheet gives 14.970 kcal/mol for H transfer and 19.737 for polar conformer B. Compare H and Me addition to allyl phenyl sulfide separately, then use each ylide as the rearrangement reference. The workbook gives 13.331 kcal/mol for the H shift, while the paper reports 13.4.
- The two paths share the Me carbene and the separated heme reference. Those jobs are reused once. Crossing checks evaluate two electronic energies at deposited geometries. Locating a new minimum-energy crossing point requires a separate search.

## J3–J5 · Cyclopropanation and spirocycle assignment

The [paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC13894258/) reports ORCA 6.1.1. The archive supplies Cartesian structures, including an atomic-number table for 3r. The conversion restores atom symbols and XYZ headers. Conformations and spin-state solutions have separate IDs.

- **J3.** Use r²SCAN-3c with CPCM ε = 4 for geometry and frequency calculations. Most iron workflows contain two B3LYP-D4 single points. The energy-table heading on S49 specifies def2-TZVP with def2-TZVPP on Fe and N, while S48 specifies def2-TZVPP throughout. Automated comparisons use the table convention and retain the alternative. Check orbital stability. The closed-shell carbene and concerted saddle are deliberately retained as unstable controls. The stability-only step suppresses population output to avoid an ORCA 6.1.1 failure observed after an instability verdict. The separate B3LYP-optimized radical branch follows the table footnote.
- **J4.** The file named Fe3Br-singlet has an odd electron count. Its reported electronic energy identifies the S = ½ row on S49, so the calculation uses a doublet. Check spin labels against the table. Compute E versus SCE as [G(oxidized) − G(reduced)] in eV for one electron, minus 4.44 and 0.241 V. The sextet capture saddle and crossing checks are separate. The paper's effective multi-surface discussion and an isolated sextet barrier need different references.
- The literal expressions on S53 with BDE = 52.4 kcal/mol, interaction = 0, ΔG = 19.7 and solvent reorganization range 16.1–30.0 give 22.05–25.525 kcal/mol. The authors quote 20–24 kcal/mol. The report preserves both and does not substitute a fitted expression.
- **J5.** The ECD supplement prints “r2scan-2c” in a paragraph that also refers to “2x”. The adaptation uses the documented r²SCAN-3c method and 3r geometry. Compare the deposited stereoisomer to its reflected control. GOAT selects the initial low-energy conformer. After optimization with SMD(n-hexane), request ten ωB97X-D4/def2-TZVP roots with TDA disabled. Export `python study.py spectrum FILE.out --kind sticks` or generate the shifted signed curve with `python study.py spectrum FILE.out --kind ecd`. The latter applies −0.40 eV and area-normalized Gaussian broadening with 0.20 eV FWHM. It is a relative spectral shape. Compare signs with Fig. S8 before assigning configuration.

## J6 · Nickel hydroalkylation

Start with [the calculations on pp. S82–S86](https://doi.org/10.1021/jacs.4c17586.s001). Optimizations and frequencies use CPCM(acetonitrile)/ωB97X-D4/def2-SVP. The high-level single point uses SMD(acetonitrile)/ωB97X-D4/def2-TZVP. The independent screen uses GOAT, 30 PBE-D4 steps and five low-energy structures. The reaction profiles instead start at the published stationary points. Low-spin neutral nickel structures in these profiles are doublets. Assumptions about spin, solvation and reference states must be rechecked if ligands change.

Use G = E(high) + G(low) − E(low) with a 0.0030198283 Eh standard-state correction per dissolved species. The N₂ job also calculates a gas-phase high-level energy, which more closely matches the supplied N₂ reference. The analysis uses this energy and the 1 atm thermal convention for N₂. The solution energy remains available.

| Route | Balanced comparison | Published barrier |
| --- | --- | ---: |
| Hydrometalation first | G(B*-2) − G(B-1) − G(propene) | 26.623 kcal/mol |
| Carbene first | G(B*-5) + G(MeCN) − G(B-1) − G(MDA) | 11.526 kcal/mol |

The first B-1 reoptimization left two methyl rotations with negative curvature. The distributed B-1 seed starts from that optimized model with its terminal methyls rotated by 21° and 29°. TightOpt and DefGrid3 produced a verified minimum. The original B-1 coordinates are retained under `external/nickel/`. The independent `j6-bts-5-tight` job starts from a 37° rotation of the acetonitrile methyl on the optimized B*-5 saddle, uses TightOpt and DefGrid3, and recomputes the Hessian every 20 cycles. Compare its barrier separately to quantify sensitivity to low-frequency torsion.

Start with a six-workflow comparison after copying J6 into `nickel-work` and checking the plan.

```bash
python study.py resume nickel-work --only j6-b-1 --only j6-propene --only j6-bts-2 --only j6-mda --only j6-mecn --only j6-bts-5
python study.py report nickel-work
```

To examine a computed mode, run `python study.py mode nickel-work/j6-bts-5/input.yaml 7` with the index from that output. Change `--step` and `--structure` for a different calculation.

Default comparisons require zero imaginary modes for minima and one for saddles. S82 allows one additional persistent mode below 50 cm⁻¹ after inspection. If a new output meets that exact condition, inspect its displacement, verify that the proper reaction mode is retained and confirm that ORCA excluded the imaginary mode from the thermochemical sum. Only then use `--reviewed-soft-mode ID=INDEX` on `report` with the **new output's zero-based mode number**. The exception is recorded. It never changes the Hessian or edits a result.

## H3 · Hydrogen transfer preprint

The original Q-Chem 6.2.1 / aug-cc-pVTZ calculations include CASSCF(3,3), ωB97M-V, CCSDT and frozen-orbital ionization. The linked Q-Chem inputs keep the second job's read directive. The standard Q-Chem parser can return the last generic SCF line. Check the raw correlated energies and each job of an ionization pair separately. The external H₂/H• ALMO-EDA inputs retain their fragments outside ChemRefine's single-molecule writer.

The independent `h3-pyscf` pipeline solves a neutral doublet with ROHF and CASSCF(3,3), then uses the same orbitals at the same geometry for singlet and triplet H₃⁺ CASCI(2,3). It writes `pino.json` for each frame with kinetic energies, electronic energies, occupations and spin expectations. These five points check asymptotes, two approaches and a saddle. They do not determine an entire minimum-energy path.

For larger batches download a CSV with `x,y` distances from the [authors' grids](https://github.com/SHFernando/Pauli-exclusion-in-H2-H-barrier/tree/a7d9c2a77432a82ec2f0623e352629b6393bc78d/2D-PES_energy_csv) or [path data](https://github.com/SHFernando/Pauli-exclusion-in-H2-H-barrier/tree/a7d9c2a77432a82ec2f0623e352629b6393bc78d/cas_csv_data_FOR_PLOTTING). The following command only prepares input files.

```bash
python study.py surface h3-pyscf BL_energies_doublet_MEPtrace_cas.csv path-sample --start 0 --stride 10 --limit 20
chemrefine resume path-sample/input.yaml --dry-run
```

Use `points.csv` to associate results with both distances. Both original trajectory files repeat the saddle. One additional CASSCF pair near 1.733 Å differs between the CSV and the trajectory. A row-by-row join can silently mismatch energies.

## EDA · Lewis acid catalysis preprint

The public PyA3EDA demonstration is BF₃-catalyzed addition of acrolein and 1,3-butadiene. It is a training example for a method the preprint also applies to carbonyl–ene and aldol reactions. The study-specific numerical inputs for those other reactions were not independently available. Do not assign the BF₃ numbers to those systems.

The original tutorial includes approximate coordinates, including an implausible 0.738 Å B–O contact. This collection uses independently regenerated starting structures. Reactants and products were prepared with native GFN2-xTB. For both saddles, a simultaneous two-distance scan from the product supplied an initial guess, followed by an independent r²SCAN-3c/SMD(water) optimization and Hessian. The resulting geometries are starting points for the Q-Chem protocols, with BF₃ listed first in each complex. Inspect the two forming C–C bonds and the BF₃–carbonyl interaction. All eight full-system Q-Chem preparations use the example's ωB97X-V/def2-SVP optimization and ωB97M-V/def2-TZVPPD energy levels with SMD water.

ChemRefine regenerates job one's entire molecule block. Retain the fragment calculations in PyA3EDA. The following commands build and inspect its own inputs without running a solver.

```bash
python study.py copy EDA lewis-work
cd lewis-work/external/PyA3EDA
pya3eda build config.yaml
pya3eda status config.yaml
```

Supply optimized, chemically verified geometries for quantitative use. Preserve catalyst-first ordering in each complex, check the constrained and unconstrained surfaces, and review the software's own [execution and extraction procedure](https://sterling-group.github.io/PyA3EDA/user-guide/tutorial/). Compare the barrier change with the frozen, polarization, charge-transfer and applicable confinement terms. The final decomposition requires a compatible Q-Chem installation.
