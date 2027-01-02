# Publication

Use **Publication** to produce a local study report, combine selected figures
or add custom panels to a report. No external rendering service is required.

## Assemble a report

1. Select an archived calculation step or a completed five-frame hydrogen
   transfer study. The recorded hydrogen example works offline. For an
   independent figure plate, start with captured panels alone.
2. In a source workspace, use **Add to report** or **Add figure**. In
   [Reaction network](network.md), arrange the nodes first. Each capture
   freezes the current view. Capture a new panel to reflect later changes.
3. Set a report title, arrange and caption the panels, and choose one, two
   or three columns. Supply interpretation and bibliographic details in the
   notes and references areas. Add appropriate credit for all borrowed work.
4. Preview the report. Check every page, verify each energy reference and
   inspect the structure and spin assignments before exporting.
5. Choose an existing local destination and export. The studio reconstructs
   the source and checks it against the preview. A changed source, changed
   panels or a new app session needs a new preview.

The studio supports 12 panels, each up to 16 megapixels, 12,000 pixels per
side and 12 MiB of compressed PNG data. Keep combined captures below 48
megapixels. Encoded panels, captions and text must fit the 48 MiB request.
Capture at the final readable size. Increasing output DPI cannot recover
detail missing from an input image.

## Reading the result

Archived reports show recorded electronic energies in Hartree versus archive
frame. Evaluated observations without explicit failure flags are included.
Review the number that lack confirmed convergence or normal termination.
Different structures can have different compositions. The frame axis gives
archive order, and it carries no automatic mechanistic interpretation.
The structure is the first plotted observation or the first frame if the
step has no eligible energies. The report projects onto the two principal
spatial axes. Lines mark geometric neighbors. The full isolated-molecule
coordinates are retained separately. Periodic geometries require a format
that preserves the cell.

The hydrogen example shows a neutral doublet and two cation branches. The
plot references each branch to its own frame 1. The underlying CSV retains
absolute energies, spin expectations and active-space occupations. The
quoted difference is the sampled electronic energy at frame 3 minus frame
1 on the neutral doublet. A stationary point or a kinetic barrier requires
additional evidence. The DOI and input hash come from the packaged study.

A private output folder contains the complete PDF, a 300 dpi PNG of the
first page, full-resolution panel PNGs, notes, references and JSON provenance
with SHA-256 file digests. Long captions continue in a supplement.
Study reports also include methods, energy CSV, XYZ coordinates and
machine-readable evidence. User-supplied captions and references stay distinct
from recorded calculation evidence. Review these materials for confidential
information before sharing.
