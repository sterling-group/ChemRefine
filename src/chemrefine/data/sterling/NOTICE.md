# Data attribution and reuse

This is an independent reconstruction of studies listed by the [Sterling Lab at The University of Texas at Dallas](https://labs.utdallas.edu/sterling/publications/). The authors and institutions have not endorsed this release.

## Journal data

The public ACS Figshare records below designate their supplementary files **[Creative Commons Attribution–NonCommercial 4.0 International](https://creativecommons.org/licenses/by-nc/4.0/)**. Retain credit, the source and license links, and a description of changes when sharing adapted material. The ACS-derived research inputs and tabulations in this collection retain those terms. For uses outside the license, contact the rights holders or supply independently licensed structures and reference data.

| Credit and article | Supporting files | Use in the collection |
|---|---|---|
| Ignacio Migliaro, Markus G. S. Weiss and Alistair J. Sterling. [ChemRefine](https://doi.org/10.1021/acs.jctc.5c01881), JCTC 2026. | [Protocols](https://doi.org/10.1021/acs.jctc.5c01881.s001), [data](https://doi.org/10.1021/acs.jctc.5c01881.s002) | Redox, spin, spectra, click reaction, conformers, hydration and decane cases. The [public ChemRefine examples](https://github.com/sterling-group/ChemRefine/tree/64b26bcf526d4336de39201d55fb1fbcd7a3262b/examples/tutorials) also supply initial molecular structures. |
| Yining Wang, Mary G. Siriboe, Satyajit Roy, Ignacio Migliaro, Alistair J. Sterling and Rudi Fasan. [Dichotomic carbene transfer](https://doi.org/10.1021/jacs.6c02960), JACS 2026. | [Data](https://doi.org/10.1021/jacs.6c02960.s001), [supplement](https://doi.org/10.1021/jacs.6c02960.s002), [open manuscript](https://pmc.ncbi.nlm.nih.gov/articles/PMC13894299/) | Iron, radical, saddle and ylide geometries, spin and energy references for J1 and J2. |
| Aakash Pal, Shrivatsa Thulasiram, Z. Jaron Tong, Andy A. Tran, Bo M. Couture, Juan D. Villada, Alistair J. Sterling and Rudi Fasan. [Stereoselective cyclopropanation](https://doi.org/10.1021/jacs.6c16304), JACS 2026. | [Data](https://doi.org/10.1021/jacs.6c16304.s001), [methods](https://doi.org/10.1021/jacs.6c16304.s002), [open manuscript](https://pmc.ncbi.nlm.nih.gov/articles/PMC13894258/) | Iron species, reactants, reaction paths, spin states, electron transfer and 3r stereochemistry. |
| Nikita Kvasovs, Valeriia Iziumchenko, Alistair J. Sterling and Vladimir Gevorgyan. [Nickel hydroalkylation](https://doi.org/10.1021/jacs.4c17586), JACS 2025. | [Methods](https://doi.org/10.1021/jacs.4c17586.s001), [data](https://doi.org/10.1021/jacs.4c17586.s002), [open manuscript](https://pmc.ncbi.nlm.nih.gov/articles/PMC12503504/) | Nickel intermediates, transition states, reference molecules and energy comparisons. |

**Changes.** Coordinates were parsed as data, checked, assigned portable names and rewritten as XYZ with new comments. Original job paths were removed. Selected frames were combined or separated for individual calculations. Changes include a reflected control for spirocycle 3r, a preconditioned nickel starting structure and a small, newly calculated set of decane normal-mode displacements. Some reference quantities are recomputed from absolute energies. The new pipeline definitions, selection rules, analysis and limitations are described in [METHODS.md](METHODS.md). The source archives were checked against their file metadata. No scripts from the ACS deposits were executed or redistributed.

### Public archive checksums

| Data file | SHA-256 of original ZIP |
|---|---|
| [ct5c01881_si_002.zip](https://ndownloader.figshare.com/files/61785594) | `f79ff76a7d297fee6a682d3bf8cb733c620c9cbef566bd0f2fb42a595629d926` |
| [ja6c02960_si_001.zip](https://ndownloader.figshare.com/files/65370755) | `c4d4064e59358f8bf201f25903d01ef6959e7bc721b56fc63f141475c02c7ad8` |
| [ja6c16304_si_001.zip](https://ndownloader.figshare.com/files/71178321) | `a54d3b6a16039f411d8c6fd810321b937d84440d00aa4bb4367d442a08930131` |
| [ja4c17586_si_002.zip](https://ndownloader.figshare.com/files/52609338) | `538c52df74957e97129738ff4fb65bea0aa9551e0d777142939e48839741bd1f` |

## Preprints and code

- Shehan H. Fernando and Alistair J. Sterling. [Hydrogen atom transfer and Pauli exclusion](https://arxiv.org/abs/2609.28711), arXiv preprint. See the authors’ [Q-Chem inputs, energy grids and plotting data](https://github.com/SHFernando/Pauli-exclusion-in-H2-H-barrier/tree/a7d9c2a77432a82ec2f0623e352629b6393bc78d). This collection constructs collinear geometries and includes an independent PySCF implementation. The full source grids are available separately from the authors.
- Markus G. S. Weiss and Alistair J. Sterling. [Physical Origins of Lewis Acid–Carbonyl Catalysis](https://doi.org/10.26434/chemrxiv.15013226/v1), ChemRxiv preprint. The accompanying BF₃ example uses [PyA3EDA](https://doi.org/10.5281/zenodo.22738497) by Markus G. S. Weiss and adapts the [Diels–Alder templates at revision aec84cd](https://github.com/sterling-group/PyA3EDA/tree/aec84cd43bfd95618e4640dd431da0c41e66ea51/examples/diels-alder). Example coordinates were regenerated independently. Geometry thresholds were moved into the optimization settings, and duplicate SCF convergence lines were removed. The [GPL v3 license](external/PyA3EDA/LICENSE) accompanies those files.
- ChemRefine and the workflow utilities are distributed under [AGPL v3 or later](LICENSE). The original research data and the separate external teaching example retain their own terms. Cite the primary paper or preprint for each study used. ORCA, Q-Chem, third-party engines and hosted checkpoint weights are separate products and are not included.
