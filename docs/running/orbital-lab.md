# Orbital lab

Open **Orbital lab** in the desktop sidebar. The two included examples run without an installed electronic structure engine. The app reads one sampled field at a time. Local calculations use the installed CPU engine only after review and confirmation.

## Explore a closed shell

1. Select **Water · singlet**. The ladder places energy levels on a linear scale and connects each level to its own row. Select the five-level window to exclude the deep oxygen core orbital. **Higher**, **Lower**, **HOMO** and **LUMO** move the selection. Change the display between eV and hartree.
2. Rotate the HOMO to see both signs of the amplitude. Compare it with the LUMO using the same camera. Changing the sign of an entire molecular orbital has no physical consequence.
3. Select **Electron density**, then **Electrostatic potential**. The 3D surface follows the density contour in electrons per bohr³. Color shows potential in hartree per unit positive charge, red for negative and blue for positive. **Slice** shows the potential itself in an XY plane. The default color limit of ±0.05 clips strong values near nuclei. Change it to compare systems on a common scale.
4. Open **NTO pairs**. Switch between **Hole** and **Particle** to see the occupied and virtual combinations for the leading pair. Read the signed coefficients and pair weight. **Add pair to report** records the leading coefficients. **Add to report** captures the current view at 2048 pixels on the longest edge.
5. Use **Save PNG** for a 4096-pixel long edge to preserve the view and rendering settings. **Save cube + table** creates a new local folder with the selected field, complete orbital table and a JSON record of the geometry and method. For a potential map the first cube is the density, the second is the potential. For an excitation the JSON includes the full real transition block, normalized pair weights and coefficient vectors.

A missing graphics context switches to a two-dimensional slice. Use **3D** to try rendering again. No field is invented for an unsampled level or a table imported without orbital coefficients. The **Orbitals** workspace can link its calculated HOMO and LUMO cubes. In **Visuals**, load a validated cube and choose **Orbital lab** to inspect it independently. For imported data, verify field type and units with the file producer.

## Check a radical

Choose **OH · doublet**. Compare the α and β series separately, then select **Spin density**. The field is ρα − ρβ in electrons per bohr³. Negative regions are possible. Check the spin expectation against S(S + 1) for the intended state. The orbital gap is evaluated within each spin series. Neither a spin gap nor a single-particle HOMO–LUMO gap provides a measured absorption energy.

## Calculate from a builder geometry

Prepare a checked structure with explicit hydrogens. Choose **Calculate from builder**, a method and basis, spin multiplicity and a field grid. **MOs on each side** controls the number of sampled occupied and virtual orbitals per channel, up to six on each side. The table retains all computed energies and occupations. Use a restricted singlet and choose S1 through S5 for a Tamm–Dancoff excitation. Leave **Ground state only** selected for unrestricted open shells.

Review the actual basis dimension, charge, state and engine. The local confirmation binds those settings and geometry for five minutes and is single-use. Limits are 24 atoms (H–Ar), 120 electrons, 240 basis functions (120 with potential), two CPU threads and 90 seconds. Larger basis sets or excitation calculations can exceed these limits. A failure or a nonconverged solution does not replace the last result. Save important fields before changing results or closing the window. A workspace draft keeps display and sampling preferences only.

The sampled grid uses 32, 48 or 64 points per axis with a four-bohr margin. Density is obtained from the AO density matrix. The potential combines nuclear and electronic contributions using the [molecular electrostatic potential integrals](https://pyscf.org/_modules/pyscf/tools/cubegen.html). Grids are single precision for display and exchange. A coarse grid around a nucleus is unsuitable for accurate numerical integration. Check sensitivity to geometry, method, basis, grid and isovalue before interpreting a surface.

## Reproduce a pair decomposition

For an independent transition, choose **Import transition**. Use real coefficients in an orthonormal molecular orbital basis, with occupied orbitals on rows and virtual orbitals in columns. No overlap matrix, atomic orbital representation, complex phases or separate de-excitation block is assumed. Pasting the following block and clicking **Decompose matrix** gives normalized weights of 64% and 36%.

    0.60, 0
    0, 0.80

The decomposition is X / ‖X‖<sub>F</sub> = U Σ Vᵀ. Columns of U and V give the hole and particle coefficients. Each weight is a squared singular value. The original Frobenius norm remains visible. The largest hole coefficient sets a common sign for both members. Individual vectors in a degenerate subspace can rotate, so compare the subspace rather than one pair. Singular values below 10⁻¹⁰ of the normalized matrix are omitted. Standalone blocks have no spatial fields. For calculated transitions the desktop combines these vectors with the same occupied and virtual MO coefficients used in the reference, sampling up to three leading pairs.

See [Martin, Natural transition orbitals](https://doi.org/10.1063/1.1558471) and the [TDA implementation](https://pyscf.org/_modules/pyscf/tdscf/rhf.html). This workspace uses only the restricted singlet TDA X block. The pair weights are neither oscillator strengths nor transfer probabilities.

## Included references

Both records were computed with PySCF 2.15.1 on a 32³ grid using HF/STO-3G, neutral molecules and unoptimized demonstration coordinates in Å. They are numerical examples, not experimental reference values.

| Record | Positions in atom order | Energy (Ha) | Check |
|---|---|---:|---|
| Water | O (0, 0, 0), H (0.757, 0.586, 0), H (−0.757, 0.586, 0) | −74.96294666 | Singlet TDA S1 ≈ 13.1995 eV |
| OH | O (0, 0, 0), H (0.97, 0, 0) | −74.36266919 | UHF ⟨S²⟩ ≈ 0.7533 |

The bundled tests reconstruct the density and spin density from the occupied orbitals, compare the hole and particle fields to their coefficient expansions, and round-trip the density and potential cubes through the field reader.
