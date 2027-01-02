# Workflow canvas

Open **Workflow canvas** on the desktop. The **Molecular graph** view assembles a local calculation from connected cards. **Import Builder** shows the stages and dependencies of the current Builder workflow. Use **?** for guided lessons **112–114**.

## Try a conformer screen

Start in a practice draft. Opening the canvas loads a butane structure and an editable graph without launching a job.

1. Choose **Butane example** to reset a practice graph. For your own structure, prepare one connected molecule with explicit hydrogens and confirmed bonds in **3D builder**. Choose **Use 3D draft** to copy that geometry and topology into the graph.
2. Follow **Structure → Conformers → Relax → Select → Decision**. Select **Conformers** and set **Maximum structures** to 4. In **Select**, retain at most 3 structures within 12 kJ/mol of the lowest energy. Conformer generation can return fewer structures than requested.
3. Set **Decision** to **Structure count** and **Yes when at least** to 2. If at least two structures survive selection, the entire set goes to **Ensemble**. Otherwise it goes to **Single structure**. The inactive route shows **skipped**.
4. To inspect a partial workflow, select **Relax** and choose **Review to here**. Check the ordered prerequisites and time budget, then **Dismiss**. **Review graph** checks the whole diagram. Editing the graph clears the review.
5. To execute the reviewed sequence, choose **Run locally** within five minutes. A review is single-use. If the reply is interrupted, check run status before starting another calculation. **Stop** requests cancellation. A running force-field operation can finish before the worker reaches the next cancellation check.
6. Select a completed card, then a frame in **Output structures**. Drag to inspect the geometry. Check the model alongside the energy. **Open in 3D** asks before replacing the builder draft. **Add table to report** adds the selected card's summary and input fingerprint to Publication.

An energy window selects structures relative to the lowest energy in the incoming set. Several selected entries can relax to indistinguishable conformers. Inspect geometry and symmetry before using counts as degeneracies.

## Connect operations

Use the palette buttons or drag a card onto the board. Choose the source's output arrow, **yes** or **no**, then choose the destination card. Review **Connections** in the inspector. **Disconnect** removes a link. **Undo** and **Redo** change the editable graph.

A graph has one molecular source, up to 48 cards and 100 links. A regular operation has one input. **Merge** accepts one to eight. Use different intermediate cards to bring both decision routes into one merge. Cycles, duplicate inputs and self-links are rejected. Each partial review checks the requested node and its prerequisites. Use a whole-graph review to check every path.

| Operation | Input and result |
| --- | --- |
| Structure | The ordered input coordinates, without an energy. |
| Conformers | One starting structure. Generates up to 12 ETKDGv3 conformers using seed 713. New geometries need new energy evaluations. |
| Relax | Minimizes each structure with MMFF94 or UFF, then evaluates its potential energy in kJ/mol. A failed minimization fails the card. |
| Force field | Evaluates the potential energy in kJ/mol at each supplied geometry without changing it. |
| Select | Sorts a scored set by energy, keeps entries at or below the specified window and applies the count limit. |
| Decision | Compares atom count, structure count or energy spread against an inclusive threshold. Spread is the highest minus lowest energy in kJ/mol. |
| Merge | Combines active inputs and removes identical full records. Keeps at most 48 distinct observations. Labels and source data matter, so this does not perform RMSD clustering. |
| Electronic energy | Evaluates one multiplicity for up to eight incoming geometries using the registered local electronic solver. Retains the method, basis, multiplicity, engine version, source digest and spin diagnostic. |
| Report | Passes the selected observations through for inspection, capture or addition to a report. |

The conformer and force-field operations accept a single connected, closed-shell nonmetal molecule of up to 100 atoms with explicit hydrogens. Verify the topology and force-field coverage. The electronic card checks the charge, electron count and multiplicity and requires a compatible installed local solver. It accepts only converged states meeting the spin and stability checks. Energy values are converted to kJ/mol.

**Select** and decisions based on energy spread require scored structures from a common model and spin. A merge can display different models side by side. To rank those structures, evaluate them again with the same model first. Do not interpret a difference between force-field and electronic energies as a reaction energy.

## Read execution and reuse status

- **Complete** means the operation produced output. **Reused** means the current window already holds the same non-electronic operation on the same molecular graph and input observations. Moving a card or renaming it alone can reuse results. Changing settings or upstream data changes the relevant fingerprint.
- **Skipped** means no observations arrived on the selected route. **Blocked** means a prerequisite failed to provide output. Other independent branches can finish and remain inspectable when the overall state is **inspect**.
- **Stopped** indicates an interrupted run or time limit. The budget is 15–3,600 seconds. Check the failed card and completed branches before reviewing a revised graph.

The window retains up to 48 reusable operation results. Electronic cards always request a fresh electronic calculation when a populated route reaches them. The latest run's output is replaced when a new run starts. Capture evidence in **Study desk** before replacing it. Session drafts preserve graph edits separately from calculation evidence.

## Reuse a template or inspect Builder

**Export template** checks the graph and prepares JSON containing coordinates, settings, layout and connections. Review the molecule before sharing. **Open JSON** validates a template of up to 2 MiB. A structurally valid template can still fail the chemistry review. Neither an imported template nor a restored draft contains a launch ticket.

For a calculation already in Builder, finish any raw-text edit and choose **Import Builder**. Select a stage to inspect roles, dependencies and issues. Moving a card in this view leaves the Builder sequence intact. For an unchanged saved workflow, **Watch receipts** reads the latest recorded state for each stage. **Monitor** opens the execution view. Return through **Review this step in Builder** to inspect an individual step. Editing or launching that workflow remains a Builder action.
