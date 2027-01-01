# Verification of the Sterling collection

Tested on Linux on 25 December 2026 with ChemRefine 2.0.0.dev4. The project is a collection of methods and inputs. Values below are independent local checks. They do not constitute a rerun of every study or a substitute for the original data.

## Numerical comparisons

The ORCA checks used ORCA 6.1.1 with four CPU cores. The hydrogen calculation used PySCF 2.15.1 in the ChemRefine direct Python engine. Differences are in the units stated in each row.

| Workflow and quantity | Published reference | Local check | Source |
|---|---:|---:|---|
| C1 dimethylaniline reduction energy, eV | −0.805125 | −0.805135 | [Amine redox sheet](https://doi.org/10.1021/acs.jctc.5c01881.s002), panel row 11 |
| C1 dimethylaniline oxidation energy, eV | 7.309819 | 7.309921 | [Amine redox sheet](https://doi.org/10.1021/acs.jctc.5c01881.s002), panel row 11 |
| C6 isolated water G, Eh | −76.36829509 | −76.36829527 | [Microsolvation sheet](https://doi.org/10.1021/acs.jctc.5c01881.s002), row 33 |
| J1 thiophenol single point, Eh | −630.66678458 | −630.66673855 | [Wang SI](https://doi.org/10.1021/jacs.6c02960.s001), row 9 |
| J6 acetonitrile single point, Eh | −132.86655478 | −132.86655342 | [Kvasovs SI](https://doi.org/10.1021/jacs.4c17586.s002), row 24 |
| J6 N₂ single point, Eh | −109.59944418 | −109.59945591 | [Kvasovs SI](https://doi.org/10.1021/jacs.4c17586.s002), row 21, gas reference |
| J6 hydrometalation first, kcal/mol | 26.62276 | 26.71975 | [Kvasovs SI](https://doi.org/10.1021/jacs.4c17586.s002), rows 34 + 35 |
| J6 carbene first, kcal/mol | 11.52575 | 11.61368 | [Kvasovs SI](https://doi.org/10.1021/jacs.4c17586.s002), rows 40 + 41, soft-mode review below |
| J6 carbene first, tighter sensitivity test, kcal/mol | 11.52575 | 11.03158 | Alternate torsion, convergence criteria and integration grid |
| H3 neutral CASSCF saddle, Eh | −1.624132 | −1.62413156 | [Fernando and Sterling, SI p. S-5](https://arxiv.org/pdf/2609.28711#page=19) |
| H3 CASSCF barrier, kJ/mol | 71.66 | 71.65464 | [Fernando and Sterling, SI p. S-5](https://arxiv.org/pdf/2609.28711#page=19) |

### Why the settings matter

**C1.** The CPU panel template uses AutoAux and the panel geometry. Rescoring this same geometry with the separate dimethylaniline template's def2/J and TightSCF settings gave −0.37339 eV for reduction and 7.31169 eV for oxidation. More than one setting changes, and a different anionic SCF solution is possible. Keep the two protocols distinct.

**J6.** The initial B-1 optimization produced two soft methyl rotations at −18.75 and −2.29 cm⁻¹. The preconditioned geometry with the tighter protocol had zero imaginary modes. The hydrometalation saddle had one mode at −1035.32 cm⁻¹ involving the transferring hydrogen. The carbene-first saddle had a −669.23 cm⁻¹ mode dominated by C–N cleavage and a −11.17 cm⁻¹ methyl rotation. After inspecting the latter, the comparison followed the exception on [S82](https://doi.org/10.1021/jacs.4c17586.s001). The tighter alternate saddle had one mode at −669.41 cm⁻¹. Both comparisons favor the carbene-first sequence. The difference between the two tests illustrates sensitivity to low-frequency thermochemistry. The tighter test did not independently reproduce the tabulated number to 0.1 kcal/mol.

**N₂.** On the optimized geometry, the SMD single point gave −109.59430095 Eh and CPCM gave −109.60003151 Eh. The gas-phase result above is the closest to the 1 atm reference. It is an explicit reconstruction choice.

## Additional tests

- The full collection was validated and dry-run without production submissions. The isolated database test imported the graph twice, confirmed the second import created no duplicates, and verified a viewer could check out each workflow after publication. Re-exported records matched byte for byte. An altered record failed verification. Local GUI search and retrieval were exercised.
- The H3 check includes the doublet and two fixed-orbital cation states. A repeat reused all five cached points. Three more geometries selected from the authors' distance CSV ran through the grid preparation command.
- The decane CPU check used ORCA xTB labels, a 14/1/1 split, MACE 0.3.17, one epoch and 100 ASE dynamics steps. The resulting 101 frames were parsed. A separate 10-step native-xTB ORCA trajectory was parsed as well. These checks establish data flow only. The production fits, long trajectories and original model validation remain separate work.
- The external PyA3EDA 0.1.0 build produces 14 optimization inputs, including nine fragment calculations. Q-Chem execution and the complete preprint energy decomposition remain unverified. The BF₃ example uses independently regenerated structures. The r²SCAN-3c/SMD(water) saddle guesses have one imaginary mode apiece at −343.87 cm⁻¹ without BF₃ and −90.66 cm⁻¹ with BF₃. Both forming C–C distances move in phase. Connectivity at the final Q-Chem level still needs confirmation.
- A water/chloride calculation exercised DOCKER and SOLVATOR against external xTB. A separate GOAT test passed with native xTB. Small ORCA test molecules exercised spectrum parsing, solvent keywords and stability analysis. Those tests do not validate the full transporter, ECD assignment or metal spin surfaces.

The original UMA weights, full training runs, large palladium calculations, complete iron reaction networks and Q-Chem grid calculations were not run for this release. Keep any new results in a separate record with their own software versions and scientific checks.
