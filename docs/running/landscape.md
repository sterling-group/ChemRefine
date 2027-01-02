# Energy surfaces

**Energy surfaces** maps two internal coordinates on a rectangular grid.
Use **Pentane** for an example, or pin two measurements in the 3D builder
and choose **From 3D builder**. Use one connected closed-shell nonmetal
molecule with explicit bonds and hydrogens, up to 100 atoms.

1. Enter one-based atom numbers along bonded, non-ring paths. Two atoms
   define a distance (0.5–4 Å), three an angle (10–170°), and four a torsion
   (−180–180°) with a single central bond. Choose distinct coordinates.
2. Set increasing limits and 3–33 points per axis. **Review local scan**
   shows the force field and number of evaluations. **Calculate surface**
   runs the scan locally. Each site starts from the same geometry.
3. Inspect a cell to see its status, energy and available coordinates.
   **Open geometry in 3D** transfers an evaluated structure after confirmation.
   Check measured coordinates before interpreting closely spaced features.

The app uses [RDKit force fields](https://www.rdkit.org/docs/source/rdkit.ForceField.rdForceField.html),
preferring MMFF94 and using UFF when it covers missing parameters. A rigid
scan sets the selected coordinates. Relaxation adds restraints and minimizes
the structure. A fresh unrestrained field supplies the reported energy in
kJ/mol. Sites that fail convergence or miss a target by more than 0.01 Å,
0.12° for angles or 0.35° for torsions are excluded.

## Sampling and routes

A full scan can cover up to 81 sites. Adaptive sampling begins with a
3 × 3 subset and selects further points using model uncertainty, curvature
and low predicted energy, subject to a 9–81 evaluation budget. Its
[Matérn 5/2 Gaussian process](https://scikit-learn.org/stable/modules/gaussian_process.html)
uses coordinates scaled to the unit square and a fixed length scale of
0.24. The standard deviation describes model uncertainty only. The reference
is the lowest observed energy, so estimates can be negative. Estimated
cells have no calculated structure.

Choose **Set start** and **Set end** to find the path with the lowest
maximum energy, breaking ties by the fewest grid moves. Moves are horizontal
or vertical, with no wraparound or crossing failed cells. The rise is
measured from the chosen start. **Evaluate route** samples up to 81 estimated
sites on that path and recomputes the map and route. A peak is a candidate
for a separate saddle search and frequency check.

## Import and export

Import a complete, evenly spaced CSV grid with the exact header
`x,y,energy_kj_mol` and 3–64 samples per axis. Use consistent coordinates,
energy conventions and units. Imported grids carry no geometries and cannot
be relaxed. **Save maps, grid and structures** writes a new private folder
with SVG, PDF and PNG maps, a CSV distinguishing observations and estimates,
and JSON retaining available geometries and route details.
