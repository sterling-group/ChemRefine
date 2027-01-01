# HOMO and LUMO energies

Open **Orbitals** in ChemRefine Desktop and choose **Import levels**. Paste
the example below and select **Analyze**. Analysis runs locally on the supplied
data and starts no calculation.

```csv
index,occupation,energy_ev
1,2,-15.6
2,2,-10.1
3,2,-6.4
4,0,-1.5
5,0,0.8
6,0,3.7
```

Orbital 3 is the highest occupied molecular orbital (HOMO). Orbital 4 is the
lowest unoccupied molecular orbital (LUMO). Subtracting the HOMO energy from
the LUMO energy gives **4.9 eV** in this illustrative table. This one-electron
energy difference alone cannot predict an optical transition or a fundamental
gap. Compare calculations at consistent geometries, charges, spin states,
methods and basis sets.

## Import a calculation

- **ORCA output**. Supply a complete text output including `ORBITAL ENERGIES`,
  `NO OCC E(Eh) E(eV)`, SCF convergence and normal termination. ChemRefine
  checks both energy columns, then converts the more precise hartree column.
  Only the last complete block appears. If the final step is incomplete,
  has conflicting convergence evidence or lacks termination evidence, the
  diagram withholds the gap. Check that the selected block represents your
  target structure and electronic state.
- **Orbital table**. Use comma, tab or space separators and consecutive,
  unique indices within each channel. Zero-based and one-based indices
  are preserved. A header can specify `energy_ha` or `energy_ev` to override
  the unit selection. With `energy` or a headerless table, choose the
  input unit yourself. Headerless rows use index, occupation, energy and
  optionally spin in that order. Decimal and Fortran D exponents work.
  The reader accepts up to 10,000 levels and 8 MiB of input. A table cannot
  establish convergence or rule out omitted levels. Include the full
  occupation boundary and check the original calculation.
- **Orbital shapes**. A cube file describes a spatial field. To pair it with
  a level, verify the orbital index and spin in the same calculation. See
  [Electronic surfaces](desktop-visuals.md) for isosurfaces.

## Check the spin channel

For a closed shell, use occupations 2 and 0 and omit the spin column or set
it to `restricted`. For unrestricted calculations, use 1 and 0 in each spin
channel. For example, a PySCF-style orbital table in hartree could read

```csv
index,occupation,energy_ha,spin
0,1,-0.50,alpha
1,0,-0.25,alpha
0,1,-0.60,beta
1,0,-0.40,beta
```

The alpha and beta gaps in this example are **0.25 Ha** and **0.20 Ha**.
Each uses energies from its own channel. ChemRefine leaves the gap blank for
fractional occupations, singly occupied restricted levels, a missing occupied
or empty side, or an empty level below an occupied level. If both edges have
the same energy, the reported zero reflects the input precision. Tied frontier
orbitals share the same label.

## Save a figure

Review the title, displayed levels, channel warnings and gap before confirming
export to an existing folder. The diagram uses a common eV axis across spin
channels. The horizontal bars mark the actual energies. The labels spread out
where levels crowd together. Changing the displayed window leaves the gap and
the full table unchanged.

Each export creates a private subfolder with editable SVG, vector PDF,
600 dpi PNG, a CSV of all supplied levels and a JSON record containing the
source text's SHA-256 digest, settings, energies and warnings. Retain the
original calculation and method details separately. The export omits the
raw output file.
