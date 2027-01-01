# Work with projects in the GUI

Open `chemrefine gui` and choose **Projects**. A project groups versioned
workflows, results, datasets and artifacts. You can inspect them without
executing the workflow, launching a worker or submitting a hardware job.

## Choose a local project

**Projects** uses the local project store on the computer serving the GUI.
The desktop manages local records even if a lab service was configured
previously. Existing remote data and credentials stay in place. For shared
projects, see the [project CLI](team.md).

Choose a project from the list, or click **New project** and give it a short
ID such as `water-study`. Choose **Review change**, check the destination,
tick the approval box and click **Create project**. Every write has its
own review. After changing an input, switching projects or restarting
the GUI, review the action again.

## Add a workflow and a result

1. Choose **Register workflow**, then select a bundled example. Review the
   file list, version and revision before choosing **Save workflow version**.
   The project receives a copy of those inputs. To start from the
   [workflow library](../tutorials/library.md), choose **Register in project**.
2. In [Results](catalog.md), archive the completed calculation on the GUI host.
   Select **Add to project** to start from that result in a local project.
3. Choose **Add local result**. Search the local archive by label, formula or
   run ID. Select the result and optionally choose a workflow revision from
   this project, or paste its complete revision. The link records your
   declaration of the relationship. It does not verify how the calculation
   was run.
4. Review the result label, source revision, size and destination, then
   choose **Add result**. This adds the full saved revision, including all
   retained observations and run history.

Use **Register saved plan** to copy the inputs from a working directory.
See [Project records](team-records.md) for version rules.

## Build a dataset in a particular order

Choose **New dataset**. Enter a descriptive title, a stable dataset key
and a version such as `1.0`. Use the search box and the **Results** filter
to find the desired project records.

For each row, select a result, a calculation step and an observation, then
click **Add observation**. The dataset keeps the precise result revision and
observation position. The GUI numbers observations from one. The stored
ordinal starts at zero. Check units, molecular state and scientific settings
before combining results.

Use the arrow buttons to reorder rows. Optionally assign a training,
validation or test split. Repeated uses of an observation share one split.
The GUI accepts up to 1,000 rows per dataset. Review the ordered membership
and approve **Save dataset**. To change a saved dataset, create another
version.

## Inspect a version

Search by title, key or version. **Search** uses the visible text and type.
Use **Clear filters** to return to the full list. Starting a new search replaces
the previous read. **Stop waiting** discards its reply without changing any
records or jobs. Reads stop waiting after 20 seconds. Select a record to
see its full revision and contents. Choose **Trace provenance** to follow
its dependencies. Each arrow points from a record to an input. Click either end to inspect that
version. Repeated inputs retain their separate positions.

## Compare and reproduce a version

Use **Pin for comparison** and choose another record of the same kind.
**Compare versions** lists changed fields and, for workflows, files with
different contents. **Reproduce in Builder…** copies a specific workflow,
or the workflow pinned to a result, into a new `study-` folder under the
chosen parent. The app verifies the revision again before writing.
Check any linked external data, engine versions, executable paths and
templates before running. Opening a copy neither executes a workflow nor
proves that a past result can be reproduced with the installed software.

## Restore a private copy

1. In **Projects**, select the project and **Back up project…**.
   Choose a parent folder for a new private snapshot. Keep the snapshot
   and a separate record of its digest on trusted storage.
2. For managed restore points, choose **Restore points** and keep
   between 1 and 30 copies. Zero pauses creation and preserves existing
   restore points. A backup warning after a change means the change was
   saved. Inspect it before retrying.
3. Select **Restore a snapshot…**, choose the folder containing
   `project.json` and compare the verified digest with your own record.
   Enter a different, unused project ID. **Restore private copy** keeps
   the original project intact and grants access only to the local owner.
4. Compare revision IDs and inspect an important workflow. A restore
   does not recreate live scheduler jobs, provider credentials or engine
   installations. See [storage administration](team.md#storage-and-recovery)
   for backups on the coordinator.
