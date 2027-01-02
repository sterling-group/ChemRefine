# Guided tutorials

Use **?** in the desktop toolbar or press **?** while focus is outside a text field. Search by feature, compound or lesson number. **For this workspace** filters to your current page. **New lessons** filters to lessons 68–132.

Pick a lesson and use **Open** to visit the workspace. Opening the tutorial itself leaves the chemistry untouched. Normal workspace navigation can refresh status, including recent jobs and configured targets. If you are recording, use a clean practice profile and avoid opening a page that would reveal a private connection.

**Highlight control** outlines a matching visible control without clicking it. Some controls appear only after you select compatible data, expand a section or install an optional component. Use **Dock left** or **Dock right** to move the instructions out of the way. The guide leaves the remaining window interactive.

Use **Back** and **Next step** or the left and right arrow keys while focused inside a lesson. **Esc** closes the reader. **Mark complete** records your own assessment after the final check. It does not verify the calculation. A saved **Sessions** draft remembers the current lesson, step positions and completion marks. Search text and pointer activity stay out of the draft.

## Choose a starting point

| Lessons | Topics |
| --- | --- |
| 01–05 | Home, appearance, bond previews, research library and working copies |
| 06–10 | Molecules, measurements, structure formats, trajectories and constraints |
| 11–18 | Sketching, graph checks, fragments, torsion scans and images |
| 19–29 | Coordination geometry, bridging and π ligands, optimization, spin and exchange |
| 30–35 | Orbital levels, cube files, potential maps and spectra |
| 36–43 | Workflow design, records, agent review, quantum placement and estimation |
| 44–50 | Compute, cloud, pools, jobs and monitoring |
| 51–58 | Parameter sweeps, benchmarks, archives, diagrams and overlays |
| 59–67 | Projects, versioning, backups, installation, validation and support |
| 68–71 | Orbital lab, spin, natural transition orbitals and matrix decomposition |
| 72–74 | Reaction networks, populations and catalyst screening |
| 75–79 | Hydrogen transfer, mode inspection, IRC endpoints, publication and recovery |
| 80–85 | Study desk, discovery, experiment planning, validation, local review and activation barriers |
| 86–90 | Molecular drawing, stereochemistry, restraints, symmetry, periodic cells, solvent and animations |
| 91–94 | Bond analysis, activation strain, orbital contributions, reactivity and 3D fields |
| 95–97 | Atom mapping, elementary reaction searches and saddle validation |
| 98–101 | Concentration trajectories, energetic span, conformer ensembles and isotope effects |
| 102–105 | [Protocols](protocols.md), solvent setup, correlated refinement, GPU inputs and SCF recovery |
| 106–111 | [Metal lab](metal-lab.md), oxidation and spin, isomers, MECP, AVAS, ligand binding and spin–orbit coupling |
| 112–114 | Workflow canvas, branches, partial reviews, templates and Builder receipts |
| 115–117 | Energy surfaces, adaptive sampling, route uncertainty and external grids |
| 118–121 | [Molecular dynamics](atomistic.md), force models, biased sampling, trajectories and clusters |
| 122–127 | [EPR and X-ray absorption](resonance.md), IR, Raman, UV–Vis, NMR and mass spectrometry |
| 128–131 | Command palette, document tabs, linked views, dock layout, undo and presentation mode |
| 132 | Pentane from an entered structure to a surface, linked study record and report figure |

The **Local** lessons use files, examples or desktop tools. **Evidence** lessons need suitable recorded outputs. **Engine** lessons can stop at review or use an existing result. **Tour** lessons explain controls. Choosing a lesson never authorizes a job, paid service, installation, account change or file write.

## Full study with figures

Search for **75**. The included calculation follows hydrogen transfer through five frames. This lesson connects the recorded study to a report without running another electronic structure calculation.

1. Open **Reaction paths**, select **Hydrogen transfer** and use the recorded example. Inspect the source, basis and active space.
2. Choose the neutral doublet. Compare the active occupations and spin expectation. Each curve has its own initial energy reference.
3. Play the exchange and pause at the central frame. Compare both distances and the energy table against the profile. The highest sampled point does not prove a transition state.
4. Use **Add panel** by the molecule, then the one beside the energy plot. Choose **Build study report**.
5. In **Publication**, verify the H₃ evidence source and check every caption, axis and reference. Generate the preview and inspect the proof. Save the report and supporting files to a fresh destination when ready.

For mode and endpoint checks, continue to lessons **76** and **77**. Those examples illustrate the checks independently. Their presence is not validation of a saddle point in the five sampled structures.

## Practice across the research workspaces

Start with a fresh practice draft. Each lesson names a control and ends with a check you can explain in your own words. A two-step review leaves the final launch, save or external transfer to you.

1. In **Study desk**, use lesson **80** to associate a notebook observation with the correct structure. Lessons **81** and **85** let you compare a synthetic Pareto front with an activation barrier example. Keep illustrative observations separate from real candidates. Check whether uncertainty could reverse a ranking before deciding what to measure next.
2. For a small structure you can build yourself, follow [Modeling](modeling.md) lessons **86–87**. Draw a carbon bonded to F, Cl and Br, generate coordinates including H and switch the stereocenter. Try a gentle distance restraint. Record both the target and the measured result. Continue with **88–90** for symmetry, periodic cells and explicit solvent.
3. In [Bond analysis](bonding.md), lesson **91** changes one synthetic electronic energy by 0.001 hartree. Verify that the selected row changes by about 0.628 kcal/mol. In **92–94**, compare the meaning and units of an interaction energy, a donor–acceptor term and a signed density.
4. Use [Mechanisms](mechanisms.md) lessons **95–96** to inspect the ammonia inversion map and review a search without launching it. Lesson **97** needs a completed search. If none is available, practice the separate mode and endpoint checks in **76–77**. An electronic energy profile alone cannot supply a free-energy barrier.
5. In **Dynamics**, lesson **98** starts with a closed batch. Compare one product fraction at two observation times and check how changing a barrier affects the prediction. Continue with **99–101** to distinguish a single-cycle energetic span, a thermal ensemble and a kinetic isotope effect.
6. Return to **Study desk**. Use **82** to review the dependencies of a water calculation without starting it, **83** to inspect matched benchmark coverage and **84** for a local evidence review. Keep the optional Swarm control off for local practice. Verify the note against the record IDs before adding it to a manuscript.

## Follow a molecule into a study

Lesson **132** follows pentane across five workspaces. Start with a practice report and study. You can stop after reviewing the scan. The remaining steps require a completed surface.

1. In **Molecules**, enter `CCCCC` as SMILES and generate a 3D structure. Verify C₅H₁₂ and choose **Edit in 3D**.
2. In **3D builder**, use **Suggest bonds**. The copied frame contains coordinates only. Check four C–C bonds, twelve C–H bonds, their orders and the neutral charge. After review, choose **Confirm bonds & charges**. Add a structure panel to the report.
3. In **Energy surfaces**, choose **From 3D builder**. Verify the two adjacent dihedrals using consecutive carbon rows, typically `1 2 3 4` and `2 3 4 5`. Set both ranges to −150 through 150 degrees with five points each and disable adaptive sampling. **Review local scan** should show 25 sites. Check the force field before deciding whether to calculate.
4. For a completed scan, inspect the measured coordinates and any failures. Open **Contours** and choose **Add panel**. Keep the original molecule in the builder.
5. In **Study desk**, select the practice study and add the builder structure once. Select the correct molecule, choose **Energy surfaces** under **Workspace or note**, then **Add record**. Verify that the study revision changes.
6. In **Publication**, choose **Selected panels**. Caption both figures with atom order, method, units, grid and energy reference. Generate a preview. Check whether a reader could reconstruct the two coordinates from the captions. A grid maximum is only a candidate for a saddle search.

## Practice the desktop shortcuts

Lessons **128–131** use the default shortcuts. Press **Cmd** on macOS or **Ctrl** elsewhere with **K** for Search, **J** to compare molecules or **E** for presentation mode. The toolbar also opens **Preferences and shortcuts**. Search results can include commands, studies and individual records, so check the selected group before pressing Enter.

Pin a practice molecule twice to keep two editable tabs. Make a small change in one copy. Open **Compare molecules**, assign one tab to each view and enable **Link rotation**. Drag the edge to resize the dock. Rotation links the cameras, while quantitative alignment requires an explicit atom map. Edit a practice report title and move focus out of the text field. Use **Cmd/Ctrl+Z** to undo and add **Shift** to redo. These controls leave saved files and executed jobs unchanged. Press **Esc** to leave presentation mode.

## Record the presentation pointer

Open **?** and enable **Presentation pointer**. Close the reader with **Esc**. The yellow arrow follows pointer events inside the app, and a ring marks each press. Choose **Stop pointer** to remove it. This overlay does not move the system pointer or record coordinates. It cannot follow the cursor through native file dialogs, the menu bar or other apps.

In OBS, use a separate scene with the ChemRefine window as the capture source. Keep the full window, including its corners, in frame. Record a short practice clip moving across the structure and clicking a harmless view control. Play it back to check the arrow, click ring and text size. If two cursors appear, disable cursor capture on that source and repeat the test. If only the native cursor is missing, keep the in-app pointer on. Automation that directly activates a control without pointer events may produce no trail. Use actual visible pointer movements for the demonstration.

Check for private file names, paths, account details and other windows before recording. The pointer can remain on with the lesson drawer hidden. The tutorial never starts recording or uploads footage.
