# CLI Reference

For pipeline execution, use `chemrefine <command> CONFIG [TARGET] [flags]`.
Pass the YAML config path. Recovery commands optionally take a step
**target** (a step number or its `name:`, defaulting to the latest step).
For actions that can submit jobs, `--compute NAME` selects a local machine or
scheduler. A compute profile cannot authorize QPU use. Real submissions also
require `--allow-hardware BACKEND` for the exact device.

```bash
chemrefine run input.yaml                    # full pipeline from step 1
chemrefine resume input.yaml                 # honour the cache; retry pending failures
chemrefine rerun input.yaml refine           # redo one whole step (others cache-hit)
chemrefine rerun-errors input.yaml 2         # re-attempt only step 2's failed jobs
chemrefine rebuild-cache input.yaml          # re-parse outputs on disk (no submission)
chemrefine rebuild-nms input.yaml 3          # re-resolve NMS from outputs on disk (no submission)
chemrefine run input.yaml --maxcores 128     # override max_cores from the YAML
chemrefine run input.yaml --dry-run          # validate + describe; submit nothing
```

## Commands

| Command | Argument(s) | What it does |
|---------|-------------|--------------|
| `run` | `CONFIG` | Run the full pipeline from step 1, invalidating any existing cache. |
| `resume` | `CONFIG` | Honour the on-disk cache for unchanged steps and re-attempt the pending failed jobs of any `on_failure: stop` step, then continue. |
| `rerun-errors` | `CONFIG [TARGET]` | Re-attempt one step's pending failed jobs (latest if no target), then continue: earlier steps cache-hit and submit nothing, later ones resume. |
| `rerun` | `CONFIG [TARGET]` | Redo one whole step from scratch (default: latest); every other step resumes, so one whose fingerprint no longer holds runs again. |
| `rebuild-cache` | `CONFIG [TARGET]` | Rebuild one step's cache from outputs already on disk (parse only, no submission). The steps after it are then re-reported from their caches, stopping quietly at the first one that no longer matches the configuration. |
| `rebuild-nms` | `CONFIG [TARGET]` | Re-resolve the NMS step from outputs already on disk (parse only, no submission). With no TARGET it finds the step setting `nms: true` rather than the last one. Round 1 is re-parsed and its displaced children re-read from their `attemptK/`, so re-resolving costs a read rather than a re-run of the frequencies. The steps after it are re-reported from their caches, like `rebuild-cache`. |

## Execution history and recovery

| Command | Argument(s) | What it does |
| --- | --- | --- |
| `history` | `CONFIG [--run-id ID] [--limit N] [--json]` | Read recent runs and every unresolved submission. The default limit is 20 runs, with a range of 1–100. A run ID includes attempt and task details. |
| `reconcile` | `CONFIG [--confirm-inactive ATTEMPT_ID] [--json]` | Recheck pending submissions under the run lock. Only confirm an exact attempt after independently verifying it has stopped. |

Neither command submits calculations. Check the [recovery guide](executions.md)
before confirming an attempt. For temporary cloud workers, see
[cloud recovery](cloud.md#recover-existing-workers).

## Results catalog

Use `catalog preview CONFIG --producer NAME --label LABEL` to inspect a
completed run. [Archiving and searching](catalog.md) are independent of
recovery. The [catalog command guide](catalog-cli.md) covers initialization,
approval, import, export, integrity checks, rebuilding the index and
read-only shared access.

## Scientific projects

`chemrefine team create lab` creates a private local project. Use
`chemrefine team list` and `chemrefine team search lab` to inspect it.
Add `--remote` to supported commands to use a configured team service.
See [project administration](team.md), [workflow and dataset records](team-records.md)
and [artifact and project transfers](team-objects.md).

## Workflow library and compute profiles

| Command | Purpose |
| --- | --- |
| `workflows list [--query TEXT] [--json]` | Search the [workflow library](../tutorials/library.md) that ships with this installation. |
| `workflows copy ID DESTINATION` | Copy a workflow into a new directory. No jobs are launched. |
| `compute list` | Show local capabilities and saved [profiles](compute.md) without contacting providers. |
| `compute add NAME --kind KIND --cpus N [--gpus N] [--host ALIAS]` | Save a local or Slurm profile, SSH workstation or existing VM. Use `compute remove NAME` to forget it. |
| `compute resources [--config PATH] [--json]` | List worker and service capabilities or [compare a workflow with worker limits](compute.md#check-workflow-fit). |
| `compute setup-ibm --account NAME --instance INSTANCE` | Save a new named IBM SDK account at a private terminal. [Read the storage warning first](compute.md#link-ibm-quantum). |
| `compute test NAME` | Contact IBM using the named service profile and list available devices. |

## Remote and pooled execution

Use the same arguments for planning and launching. Review the exact files,
destinations and any potential charges before supplying an approval.

| Command group | Guide |
| --- | --- |
| `remote plan DIRECTORY --profile NAME` | [SSH launch, status, wait and recovery](remote.md) |
| `pool plan NAME DIRECTORY [--workers N]` | [Create pools, compare schedules, launch, stop and recover](pools.md) |
| `cloud plan DIRECTORY --profile NAME --workers N` | [Temporary workers and automatic teardown](cloud.md) |
| `tofu plan NAME DIRECTORY --workers N` | [Operator provisioning, import and destruction](opentofu.md). Planning can contact providers. |
| `share plan POOL WORKFLOW --socket PATH` | [Member requests and operator grants](sharing.md) |

## Config tooling (`validate`, `scaffold`, `schema`, `engines`)

| Command | Argument(s) | What it does |
|---------|-------------|--------------|
| `validate` | `CONFIG [--json]` | Validate without running and report **every** finding at once: pydantic errors with their field locations, unknown engines, bad values for declared option knobs, invalid NMS knobs, plus warnings for silent no-ops (undeclared option keys, `nms: true` on an engine that cannot NMS) and for step templates or SLURM headers that do not exist yet. Warnings never affect the exit code; an unrunnable config exits 2. |
| `scaffold` | `CONFIG [--overwrite]` | Write a commented starter into every template file the config expects but lacks — step templates and the SLURM header(s) dispatch would pick. Existing files are kept unless `--overwrite`. |
| `schema` | — | Print the machine-readable schema document as JSON: the config schema, the NMS knob schema, and a descriptor per registered engine (capabilities, declared options schema). What a GUI form or an agent reads instead of this page. |
| `engines` | `[--json]` | List the registered engines: template kind, whether the engine declares an options model or is configured entirely through its template, and its capabilities. |

A first run usually goes: `chemrefine validate input.yaml` → `chemrefine scaffold
input.yaml` → edit the starters → `chemrefine run input.yaml`.

Three more entry points build on the same tooling: [`chemrefine gui`](../workflow/builder.md) (the
desktop app — [from a cluster](../workflow/builder.md#from-a-cluster) it prints
its own SSH forwarding recipe), [`chemrefine mcp`](../workflow/agents.md) (the tool server for AI
agents) and [`chemrefine agent`](../workflow/agents.md) (a terminal chat over the same tools).

## Desktop and Windows execution

Use `chemrefine gui` or `chemrefine-desktop` from an installation with the
[GUI extra](../get-started/install.md#open-chemrefine-desktop-from-python).
Use `chemrefine gui --browser` for the desktop in your local browser.
Use `chemrefine gui --no-browser` for a private URL on a headless host.

On Windows, put WSL options before the ChemRefine action. Pass Linux
paths and choose a distribution that already has ChemRefine installed.

```powershell
chemrefine wsl --distribution Ubuntu --directory /home/me/study --python /home/me/venv/bin/python run input.yaml --dry-run
```

The [Windows guide](../get-started/install.md#run-from-windows) covers
working directories, the Linux environment and transferring results.

## Qiskit inspection (`chemrefine qiskit`)

All three commands are read-only. See the [H₂ benchmark and IBM hardware
guide](../engines/qiskit-hardware.md) for a local example and the meaning
of each estimate.

| Command | Argument(s) | What it does |
| --- | --- | --- |
| `qiskit devices` | `--fake-backend NAME` or `--account-name NAME [--instance INSTANCE]`, optional `--json` | Read an offline device snapshot or explicitly query IBM for operational QPUs, queues and active-instance usage. |
| `qiskit estimate` | `CONFIG [--account-name NAME [--instance INSTANCE]] [--json]` | Estimate circuits, jobs and shots for a fresh pass. For a resolved `pauli_estimation` step this includes calibration and noise scaling. Only an explicit account lookup contacts IBM. |
| `qiskit report` | `CONFIG [--json]` | Compare validated H₂ results on disk, including available sampling errors, mitigation settings, energies before and after Z verification and any completed hardware measurement. |

## Backend environments (`chemrefine backends`)

Conflicting MLIP stacks each live in one managed environment, provisioned once and
resolved **by name** at run time (see
[Installation → available backends](../engines/installing.md#available-backends)):

| Command | Argument(s) | What it does |
|---------|-------------|--------------|
| `backends install` | `EXTRA…`, `--python` | Provision managed env(s) (e.g. `mlip-mace mlip-fairchem pyscf`), built with the same tool that created the current env (conda / uv / venv) and on the newest Python each backend supports. `--python` (a version, a command name, or a path) overrides that choice when the env is created. |
| `backends list` | — | Every known backend extra and whether its env is provisioned. |
| `backends path` | `EXTRA` | Print the managed env's `python` (exit 1 if not provisioned). |

## Global flags

| Flag | Applies to | Effect |
|------|-----------|--------|
| `--maxcores INT` | all run commands | Override `max_cores` from the YAML (≥ 1). Flag beats YAML. |
| `--maxgpus INT` | all run commands | Override `max_gpus` from the YAML (≥ 0). Flag beats YAML; omit to keep the YAML value (`None` ⇒ auto-resolve). |
| `--compute NAME` | `run`, `resume`, `rerun`, `rerun-errors` | Pin [local or Slurm dispatch](compute.md) and cap the resulting CPU and GPU budgets. |
| `--dry-run` | all run commands | Load and validate the config and describe the would-be actions; submit nothing. |
| `--allow-hardware BACKEND` | `run`, `resume`, `rerun`, `rerun-errors` | Authorize real submissions to this exact device for this invocation. Review the [workload and limits](../engines/qiskit-hardware.md#authorize-a-specific-qpu) first. Charges may apply. |
| `-v`, `--verbose` | global | Debug-level logging. |
| `--version` | global | Print the ChemRefine version and exit. |

## Failure handling

Per-step `on_failure` (in the YAML) decides in-run behaviour:

- **`stop`** (default) — cache the step's successes, then halt the run so you can fix
  the failures and `resume` (or `rerun-errors N`). The default so failures are never
  silently dropped.
- **`skip`** — drop the failed structures, keep the successes, continue.
- **`best`** — keep every structure, backfilling a failure with the best geometry
  obtained for it. A backfilled structure carries no thermochemistry, so it is
  excluded from a `sample` that ranks on `gibbs` / `enthalpy` /
  `electronic_zero_point` rather than aborting the step.

The `failed_jobs.json` ledger always records which structures failed (so they are
visible), but only `stop` failures are *pending* for `resume` / `rerun-errors` to
re-attempt.

## Legacy flag-style invocations

v1.3.1 flag-style commands are auto-translated (one deprecation warning) to the
subcommands above:

| Legacy | v2 |
|--------|----|
| `chemrefine CONFIG` | `chemrefine run CONFIG` |
| `CONFIG --skip` | `chemrefine resume CONFIG` |
| `CONFIG --rebuild_cache [N]` | `chemrefine rebuild-cache CONFIG [N]` |
| `CONFIG --rebuild_nms [N]` | `chemrefine rebuild-nms CONFIG [N]` |
| `CONFIG --rerun_errors [N]` | `chemrefine rerun-errors CONFIG [N]` |
| `--maxcores N` | unchanged |

## Exit codes

Every failure exits with a code that names its mode: the
[exit-code table](when-a-run-fails.md#exit-codes) gives each code's usual cause and what
to do, and the [Errors API](../api/errors.md) the exception behind it.
