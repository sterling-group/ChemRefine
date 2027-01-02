# Workflow library

Start from an example that ships with your installation. Search by role, molecule,
method, engine or DOI in **Workflow library** in the [local GUI](../workflow/builder.md).
Filter by goal, role or software, or choose **Paper examples** for entries with
citations. Check the included files. Select **Copy and open in builder** to create the
suggested new folder on the displayed host. You can also type a new path or use
**Browse…** to choose an existing parent folder. A relative folder name in the desktop
app starts in your home directory. If a destination already exists, choose a different
name. The copy will never replace an existing folder.

The input preview and **Home → Start a study** show the same first XYZ frame.
Drag the example on Home to rotate it. Its sticks are inferred from
three-dimensional distances and covalent radii for display only. They can
include close contacts, especially in metal complexes or transition states.
They do not assign bond orders or change the copied files. For dissociation
scans, a labeled detail enlarges a short pair that is too small to see in
the full frame.

Select a role in the example preview for its scientific contract. **Explore 61 roles**
opens the full directory in Builder, including roles without a bundled example.
Results and project versions also show role details where the stored records
identify them. Reviewing a contract does not run a job or modify a saved version.

## Sterling Lab papers and preprints

Under **Paper examples**, choose a paper or preprint and a scientific case.
Select one calculation to inspect its starting structure, method, charge, spin,
required software, citation and verification notes. **Original tutorials**
returns to the three earlier examples. The 150 added calculations span
15 cases from four papers and two preprints. The sulfur cases use two shared
reference inputs, each counted once for the paper.

To try a CPU example, search for `h3-pyscf` and select **Copy and open in builder**.
The copy contains five geometries and its templates. Opening a copy creates
files only. Recheck electronic states, software, executable paths and resource
requirements before choosing to run. Some detailed steps are defined directly
by the templates. Their display names do not configure a new operation.

These inputs are independent reconstructions. A dry run checks preparation,
not numerical agreement. Specific historical comparisons and their limits
are recorded in the [verification notes](https://github.com/quac88/ChemRefine/blob/21cd2a763252e7c6ff90f4a8f7fb4b506b095cf9/publications/sterling/VALIDATION.md).
For multi-calculation comparisons see the
[study collection](https://github.com/quac88/ChemRefine/tree/21cd2a763252e7c6ff90f4a8f7fb4b506b095cf9/publications/sterling).
The [attribution and reuse notes](https://github.com/quac88/ChemRefine/blob/21cd2a763252e7c6ff90f4a8f7fb4b506b095cf9/publications/sterling/NOTICE.md)
include terms for ACS-derived data and the PyA3EDA example. The desktop
bundle includes these notes and the corresponding licenses under
`chemrefine/data/sterling`. Engine installations and model weights are separate.

## Find and copy a workflow

For a single-point energy of water, search for PySCF and copy the matching workflow.

```bash
chemrefine workflows list --query "water pyscf"
chemrefine workflows copy pyscf-water water-study
chemrefine validate water-study/input.yaml
chemrefine resume water-study/input.yaml --compute here --dry-run
```

The copy includes the YAML, starting structures and templates. Choose a directory that
doesn't exist yet under a writable parent. These commands leave existing work alone and
submit no calculations. The water example keeps temporary files inside the output folder.
Before running, review [the templates](../internals/security.md), install the
[required engines](../engines/installing.md) and select a [compute profile](../running/compute.md).

## Bundled workflows

This table uses the same catalog as `chemrefine workflows list --json`. **CUDA** marks
a GPU request reported by the engine’s options model. A dash leaves hardware requirements to the
selected engines and templates. The source links identify cited studies. **Example**
marks an entry without a publication listed in the catalog.

<!-- chemrefine:workflows -->

## Use the library from Python

`search` matches all query words regardless of case. `load` returns metadata for one
workflow. Supply a version to require that exact revision in the installed library.

```python
from pathlib import Path
from chemrefine import workflows

for item in workflows.search("water pyscf"):
    print(item["id"], item["version"], item["engines"])

study = workflows.load("pyscf-water", version="1.0.1")
path = workflows.copy_workflow(study["id"], Path("water-python"), version=study["version"])
print(path)  # path to the copied input.yaml
```
