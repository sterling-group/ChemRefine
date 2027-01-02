# EPR and X-ray absorption

The **EPR** and **XAS** tabs in **Spectroscopy** analyze imported data
locally. The built-in examples are illustrative. **Analyze spectrum** does
not start an electronic structure calculation.

## Import and compare

- Paste whitespace- or comma-separated numeric columns. Prefix comment
  lines with `#`. Use a unique, space-free label for each atomic site.
- Alternatively, select a single normally terminated ORCA 6.1 text output
  up to 24 MiB. The importer shows the extracted tables for inspection and
  identifies the source by its text digest. Check convergence, state,
  selected atoms and units against the source. Editing those tables changes
  the source label.
- Optionally supply 3–20,000 experimental pairs with unique abscissas in
  the same units and the same signal convention. Enter a manual shift to
  add to the prediction axis. On shared experimental points, the app
  interpolates the prediction linearly and fits one nonnegative amplitude
  by least squares. It reports the RMSE in measured signal units, Pearson
  correlation when defined, scale and overlap counts. Baseline correction
  and alignment are your responsibility. Prepare compatible normalized
  data before comparison.
- Add the plot or notes to **Publication**. The report caption records
  the source, shift, input hash and comparison metrics when present.

## Electron paramagnetic resonance

Enter three dimensionless positive principal g magnitudes or three rows of
a Cartesian g matrix. For a matrix the app uses its singular values to
derive principal magnitudes. The signed atomic populations are tabulated
and summed separately. They depend on the population scheme and cannot
replace a spatial spin density or predict hyperfine couplings by themselves.
For a three-dimensional view, open an α − β spin density cube in **Visuals**
from this tab and inspect both signs on a surface or slice.

Each hyperfine row specifies one nuclear site, its spin I, and isotropic A
in MHz or three principal values whose mean supplies A. For example,
`N1 1 40` supplies a spin-one nucleus. Two equivalent spin-half sites get
two rows with different labels. Native import reads the g matrix, printed
isotropic couplings and the final Mulliken spin populations when available.
See the [ORCA EPR tutorial](https://www.faccts.de/docs/orca/6.1/tutorials/spec/EPR.html),
[hyperfine tensor definitions](https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/epr.html)
and [population analysis manual](https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/population.html).

The simulation models an isolated electron spin S = ½ at high field.
For a field direction **n** in the principal frame it uses
`g_eff = sqrt(sum((g_i n_i)^2))`. For each nuclear projection combination
it places a line at
`B = (1000 ν_GHz − sum(A_MHz m_I)) / ((μ_B/h) g_eff)` in mT, using
`μ_B/h` in MHz/mT from SciPy's physical constants. The model includes
equal-weight nuclear projections up to 1,024 combinations and limits
the total hyperfine offset to less than 10% of the microwave frequency.
The powder approximation averages 8,192 equally weighted directions on
a hemisphere for anisotropic g. Turning it off uses the arithmetic mean g.
The display normalizes the broadened absorption or its first derivative
by the maximum absolute amplitude. Width is the Gaussian absorption FWHM.

Consult the [electron Zeeman Hamiltonian](https://chem.libretexts.org/Bookshelves/Physical_and_Theoretical_Chemistry_Textbook_Maps/Electron_Paramagnetic_Resonance_%28Jenschke%29/03%3A_Electron_Zeeman_Interaction/3.02%3A_Electron_Zeeman_Hamiltonian),
[hyperfine selection rules](https://chem.libretexts.org/Bookshelves/Analytical_Chemistry/Physical_Methods_in_Chemistry_and_Nano_Science_%28Barron%29/04%3A_Chemical_Speciation/4.08%3A_EPR_Spectroscopy)
and [NIST Bohr magneton in Hz/T](https://physics.nist.gov/cgi-bin/cuu/Value?mubshhz%7Ccategory=elecmag_in).
The model omits anisotropic A, nuclear quadrupole effects, orientation-dependent
transition strengths, saturation, exchange and zero-field splitting. Use
a suitable spin-Hamiltonian solver for those cases.

## X-ray absorption

Choose the source format explicitly. For a native output the importer
selects the [ORCA 6 electric-dipole absorption table](https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/ops.html),
using its eV and `fosc(D2)` columns. Confirm that the external calculation
targeted the intended core transitions and edge. Optical spectra can use
the same table layout. Review the [external program's XAS intensity options](https://www.faccts.de/docs/orca/6.1/manual/contents/utilitiesvisualization/utilities.html)
when quadrupole or other contributions matter.

| Source | Columns | Interpretation |
| --- | --- | --- |
| Sticks | Positive energy in eV, nonnegative oscillator strength | Up to 4,096 transitions. Area-normalized Gaussian broadening with the selected FWHM in eV retains summed strength. |
| Sampled spectrum | Strictly increasing energy in eV, absorption | 5–32,768 points. The signal is preserved without additional broadening. |

The plots label peak positions before the optional axis shift. For a
sampled spectrum, a largest positive derivative at an interior point
is a candidate edge location. This [edge convention](https://docs.xrayabsorption.org/Workshops/APS2007/Bare_Intro.pdf#page=27)
can be sensitive to noise, overlapping peaks and background. Inspect
the range and the data before assigning an edge or chemical shift.
