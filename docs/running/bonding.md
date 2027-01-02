# Bond analysis

Open **Bond analysis** in the desktop. It analyzes existing data locally. It does
not launch an electronic structure calculation, run a licensed analyzer, or
submit jobs. All built-in tables and the Gaussian pair are synthetic examples.

## Compare two results

1. Open **Tables & comparisons** and choose **Activation strain**. The example
   peak is at coordinate 4, about 13.81 kcal/mol above the separated fragments.
2. **Pin reference**. Change the AB energy on that line from -149.978 to
   -149.977 Ha and select **Analyze table**. For **Total** the change is
   +0.628 kcal/mol to three decimal places.
3. Select another numeric column or filter the rows. Comparison uses exact
   labels, never row positions or interpolated coordinates. The reference
   column and Δ show matched entries only. Check for omitted labels in both
   files. The strain plot always uses the full path. Other charts use the
   visible page. Summary metrics use every record.
4. **Add panel** sends the chart and its provenance to Publication.
   **Add findings** sends the metrics and interpretation notes. Keep the
   original files for reproducibility. Drafts store display choices. A project
   capture may include analyzed rows, field metadata and source digests.

Paste CSV or TSV with the headings in the example, or select **Open file**.
Use unique labels, at most 500 rows, 1,024 characters per line and 512 KiB per
table. A decimal point and scientific notation including Fortran D exponents
are supported. Source digests refer to the submitted text. Editing an example
changes its provenance to an edited table.

## Inputs and scientific scope

- **Activation strain** uses `coordinate,ab_ha,a_ha,b_ha,a_ref_ha,b_ref_ha`.
  Supply one increasing or decreasing path. A and B are isolated fragment
  energies at each frozen geometry. Keep both relaxed references fixed. Strain
  is (A − Aref) + (B − Bref), interaction is AB − A − B, and their sum is
  relative electronic energy. Maintain identical electronic states, energy
  conventions and levels of theory. The maximum is only a sampled value.
  See [Bickelhaupt and Houk](https://doi.org/10.1002/anie.201701486).
- **EDA** takes signed values in kcal/mol. It subtracts the sum of electrostatics,
  Pauli, orbital and dispersion terms from the reported interaction. Only use
  a decomposition with these terms and avoid counting dispersion twice.
  **ETS-NOCV** takes one positive eigenvalue magnitude and one signed orbital
  contribution per complementary pair. A partial sum can omit weaker channels.
  Compare only identical fragment definitions and conventions.
  See the [ETS-NOCV method](https://www.scm.com/doc/ADF/Input/Advanced_analysis.html).
- **NBO** accepts a numbered donor / acceptor section of the second-order
  perturbation table, one block at a time, or `donor,acceptor,e2_kcal,gap_ha,fock_ha`.
  Convert wrapped lines, nonstandard formats and split spin sections to
  separate tables. The reported stabilization magnitude is read directly.
  Compare the count to the source and check printing thresholds. A reported
  term is not a bond dissociation energy. See the
  [NBO manual](https://nbo6.chem.wisc.edu/nboman.pdf#page=36).
- **QTAIM** needs verified stationary points. Supply density and the ordered
  eigenvalues of its Hessian in atomic units. Their sum is the Laplacian.
  Zero, one, two or three positive eigenvalues classify nondegenerate
  attractor, bond, ring or cage points. Bond ellipticity is |λ₁/λ₂| − 1.
  Inspect small eigenvalues, gradient residuals and paths in the topology
  program. The reader does not search for critical points or integrate basins.
  See [critical point conventions](https://research-repository.st-andrews.ac.uk/bitstream/10023/11649/1/VanMourik_2016_CPL_QTAIM_AM.pdf#page=4).
- **Fukui** uses net atomic charges at fixed geometry from the same charge
  model. The three columns correspond to N−1, N and N+1 electrons. It calculates
  f⁺ = q(N) − q(N+1), f⁻ = q(N−1) − q(N), dual = f⁺ − f⁻ and radical =
  (f⁺ + f⁻)/2. Both sums must be within 0.02 of one. This check catches many
  omissions but cannot validate atom mapping or electronic states.
  See [condensed Fukui functions](https://www.scm.com/doc/GUI/Fukui.html).
- **Multireference diagnostics** take spin-summed spatial natural occupations
  in [0, 2], or reported coupled-cluster T1 and D1 values. Σ n(2−n) is a
  quadratic unpaired-electron index over the supplied orbitals only. Fractional
  occupations and large singles are reasons to investigate, with no automatic
  classification. See [unpaired-electron indices](https://www.osti.gov/servlets/purl/2311185#page=7)
  and [diagnostic limitations](https://doi.org/10.1088/2516-1075/ae60b9).

## Spatial fields

Open **3D fields** to try a synthetic pair of normalized Gaussians. For an
archived example, open **Orbital lab**, load water, return and select
**Use Orbital lab density**. The panel reuses the total density stored in that
window. Confirm field identity and units before loading any external data.

Use one scalar dataset per axis-aligned cube, Z fastest, at most 24 MiB each.
Grid count signs select coordinates in bohr (positive) or Å (negative).
Scalar values must be in atomic units in either case. Two inputs must share
axes, sampling, origin and the complete ordered atom block. Each imported
field must vary. Derived fields require at least 5 samples on each axis and
at most 1,000,000 points. The reader stores float32 samples and evaluates
finite differences in float64. Check convergence with finer grids and larger
boxes. Mask boundaries, near-zero curvatures, finite grid edges and surface
smoothing can create artifacts.

- **NCI** uses total density ρ to calculate the dimensionless reduced gradient
  |∇ρ| / [2(3π²)^(1/3)ρ^(4/3)] and the sign of the middle eigenvalue of the
  density Hessian. Values outside 10⁻⁸ to 0.05 e/bohr³ are masked with 100
  and signed density zero. Gradients are capped at 100. The scatter plot uses
  gradients up to 2.5. Check the selected contour, which may differ from 0.5
  when the sampled range excludes that value.
  See [NCIPLOT](https://pmc.ncbi.nlm.nih.gov/articles/PMC3080048/).
- **IGMH** accepts a δg inter cube and a sign(λ₂)ρ cube. Alternatively,
  **Derive from two densities** takes the two *Hirshfeld-partitioned* fragment
  densities of a single system, covering all its atoms, then computes
  |∇ρA| + |∇ρB| − |∇(ρA+ρB)| and signed total density. Isolated fragment
  calculations have a different meaning. The desktop does not construct a
  Hirshfeld partition. See [Lu and Chen](https://doi.org/10.1002/jcc.26812).
- **ELF and LOL** accept dimensionless cubes in [0, 1]. The two-input option
  assumes a real closed shell and a positive kinetic energy density
  τ = ½ Σ nᵢ|∇φᵢ|². With T = (3/10)(3π²)^(2/3)ρ^(5/3) and
  W = |∇ρ|²/(8ρ), ELF = 1/[1+((τ−W)/T)²] and LOL = 1/(1+τ/T).
  Negative τ−W samples trigger a warning. Derived localization and IGMH
  values are zero below 10⁻⁸ e/bohr³.
  See [electron localization conventions](https://onetep.org/wp-content/uploads/2022/09/eld_v1.pdf#page=3).
- **ETS-NOCV** takes an exported pair deformation density in e/bohr³.
  Grid sums of positive and negative lobes provide a check on the sign
  convention and box extent. Associate the correct channel at the source.

For NCI and IGMH the desktop uses red for negative and blue for positive
sign(λ₂)ρ. XY slices show this signed density. Interaction plots sample up to
4,000 points uniformly in grid order. Surface geometry still uses the full
grid. For signed deformation fields teal indicates gain and orange loss,
assuming increased density is positive. **Save PNG** stores the view and
source metadata in a new local folder after confirmation.
