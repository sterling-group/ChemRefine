# Electronic surfaces and spectra

Open **Visuals** in ChemRefine Desktop. Both views use files you select on this
computer. Work stays in the local session unless you choose **Export figure**.
Opening a file does not run an electronic structure calculation or contact
a provider.

## View an orbital or density

1. In **Electronic surfaces**, choose the type of quantity your calculation
   produced. For **HOMO** and **LUMO**, check the spin channel, occupations and
   orbital indices in your engine output. These labels record your choice.
   The viewer cannot determine the highest occupied or lowest unoccupied
   orbital from the scalar field alone.
2. Choose a Gaussian cube file. For multiple datasets, enter the one-based
   **Dataset** position and choose **Load field**. The cube's own orbital ID
   appears separately when supplied.
3. Set a positive isovalue in the file's scalar units. Teal marks the positive
   lobe. Orange marks the negative lobe for signed fields. The overall sign of
   an orbital is arbitrary. Electron density must be nonnegative.
4. Rotate by dragging, zoom by scrolling and adjust opacity to see the
   molecule. **Reset camera** restores the starting view. Molecular bonds and
   smoothed isosurfaces are visual guides.

For an electrostatic potential map select **Electrostatic potential on density**.
Load the density first and a single potential field second. Both files must
describe the same atoms, coordinates, origin, axis spacing and grid shape. The
surface follows the density isovalue. The colors sample the potential at the
nearest grid points. Red is negative, white is zero and blue is positive.
The color limit is symmetric about zero. Values beyond it saturate. Match the
units and color limits when comparing calculations.

**XY slice** shows one plane of the original field, with X to the right and Y
up. Move the slider to step along Z. For a mapped density this view displays
the potential itself. If WebGL is unavailable, the desktop still provides
the slice viewer.

Use plain ASCII cube files with two comment lines, positive X-, Y- and
Z-aligned axis vectors and X outermost, Z fastest. Positive grid counts
specify bohr and negative counts specify ångströms. The viewer converts
geometry to ångströms and leaves the scalar values in the input units.
Fortran D exponents and interleaved datasets are accepted. Each file is
limited to 24 MiB, 1,500 atoms, 64 datasets, 2–512 grid points per axis,
2,097,152 grid points and 4,194,304 scalar values in total. Split larger
files or use a coarser output grid. A particularly complex contour can also
exceed the screen mesh limit.

## Plot an IR, Raman or UV-Vis spectrum

Choose **Spectra**, then the measurement and data type. Import two numeric
columns separated by commas, tabs or spaces. Use a dot for decimals. A
`#` at the beginning of a line marks a comment. Provide positive
wavenumbers or Raman shifts in cm⁻¹, or positive wavelengths in nm for UV-Vis.
Check your units before importing. The viewer does not convert eV to nm or
transmittance to absorbance.

The following is an illustrative IR transition list.

```csv
frequency,intensity
1080,0.3
1650,1.0
2970,0.5
```

- **Transitions** accepts up to 2,048 lines with nonnegative strengths.
  Set Gaussian full width at half maximum (FWHM) to zero to see only sticks.
  With positive width, every stick sets a peak height. Overlapping Gaussian
  contributions add. No area normalization or experimental calibration is
  implied. The optional vibrational scale factor multiplies line positions
  before broadening.
- **Measured trace** accepts up to 20,000 samples at unique positions.
  The display sorts the samples by position and draws straight segments
  between them. Negative baseline-corrected signals are allowed. No scaling
  or broadening is applied.

Each text file may occupy up to 1 MiB. A header is optional. For example,
use `shift,activity` for Raman and `wavelength_nm,absorbance` for UV-Vis.
Choose **Plot spectrum** after changing a setting. IR runs from high to low
wavenumber. Move the pointer over the figure to inspect the nearest plotted
sample. Click to hold the reading or use the slider.

## Save a figure

Choose an existing folder, click **Export figure** and confirm. Every export
creates a new private subfolder. Electronic fields save a PNG of the current
view up to 4,096 pixels on its long side, plus a JSON record of the source
hashes, coordinates, field assignment and rendering settings. Retain the
original cubes and check the exported image before publication.

Spectrum exports include an editable SVG, vector PDF, 600 dpi PNG,
CSV table of input and displayed positions, and JSON with the settings
and plotted samples. The interactive cursor is excluded from the figure.
Review the data and metadata before sharing them.
