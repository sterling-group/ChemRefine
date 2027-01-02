# Spectroscopy and peak assignments

Open **Spectroscopy** to compare transition tables with a measured trace,
animate imported normal modes or test mass spectral assignments. This desktop
workspace analyzes existing data. It does not submit electronic calculations.
The built-in examples illustrate input conventions. They contain no
experimental observations.

## Start with a spectrum

1. Select the technique. Paste a table or import text using commas or
   whitespace between columns. Start comment lines with `#` and omit headers.
   Give a transition a label by adding `|` and plain text after its numbers.
2. For IR, Raman, UV–Vis or NMR, optionally supply a measured trace as
   position and signal, one point per row. Use 3–20,000 unique positions.
   Convert transmittance to absorbance first if you want positive absorption
   maxima. For mass spectra supply centroid m/z and nonnegative intensity.
3. Set the width, alignment and matching tolerance. Choose **Analyze
   spectrum**. Select a peak or table row. A shared match (*) means two or
   more predicted lines selected the same observed maximum.
4. **Add plot to report** captures the displayed figure. **Save analysis**
   writes inputs, settings, a fingerprint and numerical results to JSON in a
   new local folder, plus the assignment CSV and a comparison CSV when
   applicable. Use the project capture to keep spectrum records together.

A horizontal shift adds to the prediction axis after any vibrational scaling.
Within the overlap, linear interpolation gives predicted values at the
measured positions. The amplitude factor is the larger of zero and the dot
product of prediction with measurement divided by the prediction's squared
norm. RMSE uses the scaled values. Pearson correlation compares the original
shapes and is unavailable for constant signals. There is no automatic shift,
baseline subtraction, extrapolation or noise model.

Line matching takes the closest observed local maximum within the selected
tolerance. Endpoint samples cannot define an interior maximum. The reported
difference is observed minus aligned prediction. Review noise peaks, line
overlap and competing assignments. A close fit alone cannot establish a
chemical identity.

## Infrared and Raman

Use a wavenumber or Raman shift in cm⁻¹ followed by a nonnegative intensity.
For example, `1000 0.8 | proposed ring stretch` supplies one band. The
visualization uses Gaussian peaks at the specified full width at half maximum
(FWHM) with the input strengths as heights. Raman activities are displayed
as supplied. Apply any laser-frequency, temperature or instrument corrections
before loading the strengths.

For animation import a [Molden vibration file](https://www.theochem.ru.nl/molden/molden_format.html)
containing one set of `[FREQ]`, `[FR-COORD]`, `[FR-NORM-COORD]` and `[INT]`.
The reader requires consecutive vibration numbers starting at one, 2–160 atoms
and one intensity row per frequency. Raman uses the second intensity column.
Geometry is converted from Bohr to Å. Nonpositive frequencies are listed
separately and omitted from the spectrum.

Select **Animate mode**. Each atom moves sinusoidally along its supplied
Cartesian displacement. The display amplitude sets the maximum displacement
across atoms. It has no thermal or time calibration. The strongest bond
projection is the absolute first-order length change along a distance guide
for unit maximum displacement. This is a [stretching diagnostic](https://chem.libretexts.org/Bookshelves/Physical_and_Theoretical_Chemistry_Textbook_Maps/Supplemental_Modules_%28Physical_and_Theoretical_Chemistry%29/Spectroscopy/Vibrational_Spectroscopy/Vibrational_Modes/Normal_Modes).
A mode can mix several internal coordinates.

## NMR

For one observed nucleus type, enter a chemical shift in ppm, an integral,
and optional coupling groups in `J:count` form. For example,
`1.25 3 7:2 | methyl` gives a triplet with spacing 7 Hz and total weight 3.
Use the resonance frequency of the observed nucleus in MHz. Width is in Hz,
while the match tolerance is in ppm.

For isotropic shielding input, enter the reference shielding in ppm at the
same level of theory. The [relative frequency convention](https://goldbook.iupac.org/terms/view/C01036)
gives δ = (σref − σ)/(1 − σref × 10⁻⁶) when both shieldings are in ppm.
Each group of equivalent spin-½ partners produces [binomial components](https://teaching.ncl.ac.uk/chemmodels/teaching/drylabs/nfodrylb.html)
with symmetric spacing |J| divided by the operating frequency in MHz. The
groups combine independently. Lorentzian lines use a common FWHM.
This first-order approximation omits strong coupling, exchange, higher-spin
nuclei and second-order shifts. Assignments apply to individual components.

## UV–visible

Supply excitation energy in eV or vacuum wavelength in nm and oscillator
strength. Append the excited-state label or proposed orbital character
after a vertical bar. The wavelength conversion uses
[the photon relation E = hc/λ](https://physics.nist.gov/cuu/pdf/factors_2022.pdf).
The plotted Gaussian is defined in nm. It treats oscillator strengths as
relative peak heights. It does not predict absolute molar extinction.

## Mass spectrometry

Enter the complete elemental composition of the ion, including any adduct
atoms, and its signed nonzero charge. For example, protonated ethanol has
composition `C2H7O` and charge +1. Formulas use element symbols and counts.
Isotopic labels, parentheses and charge suffixes are unsupported.

The [RDKit isotope table](https://www.rdkit.org/docs/source/rdkit.Chem.PeriodicTable.html)
provides the installed masses and natural abundances. Independent isotope
probabilities and their first mass moments are [convolved](https://pmc.ncbi.nlm.nih.gov/articles/PMC4461193/)
by nominal mass. Each bin with probability at least 10⁻¹² is placed at its
probability-weighted exact mass. This loses fine structure within a nominal
bin. The reported reference sums each element's most abundant isotope.
The m/z calculation subtracts signed charge times electron mass in u, then
divides by absolute charge. Measured and predicted heights each normalize to
their own base peak. Matching errors are in ppm.

Candidate product formulas must be proper subsets of the ion composition.
For the optional graph analysis, use a neutral, connected, unlabeled SMILES
with the same composition. The program cuts each non-ring heavy-atom single
bond once and tests either side as the product with all precursor charge
retained. It reports the complementary [neutral loss](https://pmc.ncbi.nlm.nih.gov/articles/PMC2853470/)
and possible measured centroid. Bond numbers follow the parsed graph.
Rearrangements, charge partition, precursor selection, collision energetics
and fragment yields need separate evidence.

## EPR and X-ray absorption

See [EPR and X-ray absorption](resonance.md) for spin populations, tensors,
hyperfine couplings and external absorption data.
