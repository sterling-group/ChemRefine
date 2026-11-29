# Configuration

A ChemRefine run is driven by a single YAML file: top-level defaults, then an
ordered list of `steps`. The file is validated by Pydantic — an unknown key or a
malformed value fails fast with a `ConfigError` before any job is submitted.

A minimal two-step workflow (MLIP screen → DFT refine):

```yaml
template_dir: ./templates
scratch_dir:  ./scratch
output_dir:   ./outputs
input:        ./step1.xyz
charge: 0
multiplicity: 1
max_cores: 64
slurm_template: cpu.slurm.header
executables: { orca: orca }

steps:
  - step: 1
    name: screen
    engine: mlip
    operation: opt_sp
    options: { model_name: medium, task_name: mace_off, device: cuda }
    sample: { method: boltzmann, percent_cumulative: 99 }

  - step: 2
    name: refine
    engine: orca
    operation: opt_sp
    template: dft_opt.inp
    sample: { method: min, window_kcalmol: 3.0 }
```

## Top-level keys

!!! note "Relative paths are resolved against the config file"
    `template_dir`, `output_dir`, `scratch_dir`, and `input` — when given as
    relative paths — resolve against the **directory containing the YAML file**,
    not the process working directory. So `chemrefine run proj/input.yaml` from
    anywhere finds `proj/templates` and writes `proj/outputs`. A leading `~` in any
    path is your home directory, as in a shell (`./~` names a folder called `~`), and
    absolute paths are used as-is.

    Declared quantum file inputs follow the same rule, including
    `options.problem.path` and nested experiment `circuit_path` or integral-bundle
    references. They resolve when the config loads, but are required only when their
    consuming step prepares, so an upstream step can produce them first. Bundle payload
    names resolve against their descriptor's directory. See
    [quantum handoffs](../engines/qiskit-handoffs.md).

!!! warning "ORCA steps cannot run from a path containing whitespace"
    ORCA reads each geometry through `* xyzfile <path>`, which is whitespace-delimited and
    **not** a quotable field — it truncates the path at the first space — and it runs an
    ExtOpt wrapper through `sh`, which splits on one. Both paths are derived from
    `output_dir`, so an `orca`, `mlip-extopt` or `pyscf-extopt` step whose `output_dir`
    resolves under a directory with whitespace in it is **refused when the run starts**,
    before any step runs, with an error naming the cause. `chemrefine validate` warns about
    it before you run.

    A **relative** `output_dir` inherits the config file's own directory, so this can come
    from where the project lives — `~/My Drive/...` is the usual way to meet it. It can also
    come from a symlink, since the path is resolved before use. Point `output_dir` at a
    location without whitespace, or move the project.

    Everything else is unaffected and deliberately not restricted: `mlip`, `pyscf` and
    `qchem` steps run fine from such a tree (Q-Chem inlines the geometry, the script engines
    quote the path, and the generated bash quotes everything it interpolates), as do
    `template_dir` and `scratch_dir`.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `template_dir` | path | `./templates` | Directory holding the per-step engine templates and SLURM headers. |
| `scratch_dir` | path | `None` | Fast node-local working directory base. Unset ⇒ a per-calc `_work_…` dir is derived under `output_dir`; on HPC point it at node scratch (e.g. `/scratch/<user>`, written out: `$USER` is not expanded, and a `$` is refused). Must differ from `output_dir`. |
| `output_dir` | path | `./outputs` | Where per-step results, caches, and `steps.csv` are written. ORCA-family steps additionally require it to resolve to a path without whitespace — see the warning above. |
| `input` | path | `None` | Seed structures: an `.xyz` (one structure per frame), a directory of `.xyz`, or a `.csv` of SMILES (column `smiles`). Unset falls back to `<template_dir>/step1.xyz`. |
| `charge` | int | `0` | Global molecular charge (per-step `charge` overrides). |
| `multiplicity` | int ≥ 1 | `1` | Global spin multiplicity `2S+1` (per-step `multiplicity` overrides). |
| `max_cores` | int ≥ 1 | `4` | Total CPU budget the throttler enforces across concurrent jobs. The `--maxcores` flag overrides this. |
| `max_gpus` | int ≥ 0 / `None` | `None` (auto) | Concurrent-GPU budget. `None` auto-resolves: unlimited under SLURM (the scheduler places GPUs via `--gres`), the detected device count (`nvidia-smi -L`) locally. The `--maxgpus` flag overrides this. |
| `slurm_template` | str | `cpu.slurm.header` | Default SLURM header basename in `template_dir`. A GPU step auto-picks `cuda.slurm.header`. |
| `slurm_array` | bool | `False` | Submit each step as SLURM job array(s) instead of one job per structure (ignored when running locally). |
| `dispatch` | `auto` / `local` / `slurm` | `auto` | How jobs are executed. `auto` submits via `sbatch` when it is on PATH and runs the generated scripts locally via `bash` otherwise. `local` forces the local runner even when an `sbatch` binary exists (e.g. a workstation with SLURM client tools but no reachable cluster); `slurm` requires `sbatch` and fails fast when it is missing. |
| `job_timeout_seconds` | float > 0 / `None` | `None` (wait forever) | How long a step may go with **nothing finishing** before giving up with exit code `8`. The clock restarts on every completed job, so a batch that keeps draining never trips it however long the whole step takes — size it against the longest *single* job, not the step. `None` is right under SLURM: the partition's own time limit already bounds the job. Set it when nothing else will — a `dispatch: local` run, or a cluster where a job can sit in `PD` indefinitely. It bounds *waiting*, not compute, and means the same thing on the per-job and `slurm_array` paths. |
| `executables` | map | `{}` | Tool → path map for external-binary engines, e.g. `{ orca: /opt/orca/orca }`. Importable backends (mlip, pyscf, qiskit) need no entry. An engine may document extra keys: the qchem engine reads `qc` and `qcaux` as install roots — see [its section on the engines page](../engines/index.md#q-chem-qchem). |
| `steps` | list | — | **Required.** The ordered pipeline stages; `step:` numbers must form a contiguous `1..N`. |

## Per-step keys

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `step` | int ≥ 1 | — | **Required.** 1-based step number; drives directory naming and order. |
| `name` | str | `None` | Optional filesystem-safe label (letters/digits/`_`/`-`, not all-digits). Directory becomes `stepN_name/`; usable as a CLI target. |
| `engine` | str | — | **Required.** Any name in the [engine table](../engines/index.md), read in any case: `ORCA`, `Orca` and `orca` are one engine, stored as `orca`. |
| `operation` | str | `None` | Engine-defined — the [engine table](../engines/index.md) lists each engine's vocabulary, and an engine with none treats this as a free label. Read in any case, with `+` for `_`: `OPT+SP`, `Opt_SP` and `opt_sp` are one operation, stored as `opt_sp`. An engine that declares a vocabulary refuses any other value before the run starts and names the ones it reads. (`mlff_train`, or `mlip_train` on another engine, is the v1 way to ask for the trainer; it is translated to `engine: mlip-train`, with a deprecation warning.) **Optional** — when omitted, an engine that can read the run type from its template infers it (what each engine reads is in its section of the [engines page](../engines/index.md)), defaulting to a single point when the template names no run type. An explicit value always wins — give it when inspection can't decide; one that reads the outputs unlike what the template runs draws a warning when the run starts and from `chemrefine validate`. |
| `template` | str |  `stepN.<suffix>` | Engine input template basename (relative to `template_dir` if not absolute); each engine's suffix is in the [engine table](../engines/index.md). Engines without a template, such as `qiskit-experiment`, generate their worker instead. |
| `slurm_template` | str | global | Per-step SLURM header override. |
| `charge` / `multiplicity` | int / int ≥ 1 | global | Per-step overrides of the global values, held to the same bounds. |
| `options` | map | `{}` | Engine-specific knobs from the [engine guides](../engines/index.md). Molecular Qiskit choices and experiment selections are nested named components; their options are validated against their own schemas. |
| `sample` | map | `None` | Survivor filter (see below). `None` keeps every structure. |
| `nms` | bool | `False` | Opt-in normal-mode sampling (honoured only for an NMS-capable engine — the `NMS` column of the [engine table](../engines/index.md) says which). Requires a frequency calc: an NMS step whose template computes no frequencies is refused when the run starts, and reported by `chemrefine validate` on the step's `nms` field — and an explicit `operation` does not bypass the check, since `operation` never changes the generated input (it only picks the parser). The `target` (`minimum`/`ts`) is inferred from the template — a run that optimises a transition state (`OptTS`, `ScanTS`, `NEB-TS`) → `ts`, else `minimum` — unless `options.target` is set. |
| `on_failure` | `stop`/`skip`/`best` | `stop` | What to do when some structures fail (after the convergence auto-retry below): `stop` (default) caches the successes then halts so failures are never silently dropped; `skip` drops them and continues; `best` keeps all, backfilling a failed structure with the best geometry obtained for it or, failing that, the input it was submitted with — as a geometry alone, carrying no energy from the step that produced it, so it is never ranked or reported on a number this step did not compute (a step-1 seed arrives the same way). A structure that *did not converge* is first retried once from its best geometry — the failed attempt is archived under `stepN/<id>/attemptK/` — before this policy applies. An `mlip-train` step refuses `skip`/`best` outright: a training step has no per-structure failures for either to act on. |

Single-artifact engines (`mlip-train`, `qiskit-experiment`) require `on_failure: stop`;
they have no per-structure failures for `skip` or `best` to act on. A quantum experiment
passes the incoming structures through unchanged and records its numerical product in
an artifact, rather than replacing their molecular energies.

## Sample (survivor filter)

`sample` selects which structures advance to the next step. Common knobs:
`by_parent` (default `false` — filter globally; `true` filters within each
parent-ID group), `temperature_k` (default `298.15`, used by Boltzmann), and
`energy_type` (default `electronic`) — the energy the filter sorts/selects on:
`electronic`/`E`, `gibbs`/`G`, `enthalpy`/`H`, or `electronic_zero_point`/`E_ZPE`.
The non-electronic types require a frequency calc (thermochemistry); filtering
raises a clear error if the chosen energy wasn't computed.

`min` and `max` take **exactly one** selector: `count` (keep N) or
`window_kcalmol` (keep all within that energy window).

| `method` | Selector(s) | Keeps |
|----------|-------------|-------|
| `boltzmann` | `percent_cumulative` (default `99`) | Structures until the cumulative Boltzmann weight reaches the percentage. |
| `min` | `count` **or** `window_kcalmol` | The `count` lowest-energy structures (`0` = keep all), or all within `window_kcalmol` of the minimum. |
| `max` | `count` (≥ 1) **or** `window_kcalmol` | The `count` *highest*-energy structures, or all within `window_kcalmol` of the maximum (PES-style sampling). |

## NMS options (when `nms: true`)


| Key | Default | Description |
|-----|---------|-------------|
| `target` | inferred | `minimum` removes every imaginary mode; `ts` keeps the reaction coordinate and removes the rest; `random` explores. Default: **inferred** from the template (a run that optimises a transition state — `OptTS`, `ScanTS`, `NEB-TS` — → `ts`, else `minimum`); set this to override. |
| `displacement_value` | `1.0` | ± displacement (Å) per selected mode. |
| `num_random_displacements` | `1` | `random` only: how many modes to draw. |
| `ts_mode_index` | `None` | `ts` only: which imaginary mode to keep (default: the largest-magnitude one). Must name a mode the structure's frequency calculation flagged imaginary — an index that matches none is rejected per structure, since which modes are imaginary is a property of the result rather than of the config. |
| `seed` | `42` | RNG seed for reproducible `random` selection. |

## Output layout

Each structure gets its **own directory** under the step dir, so a calculation's
files sit together and never collide across structures. The input geometry is
kept as `…_inp.xyz` distinct from the engine's output geometry:

```
outputs/
├── step1_screen/
│   ├── 0/                     step1_0_inp.xyz  step1_0.{inp,out,xyz,...}  step1_0.runlog
│   │   └── attempt1/          one resolution attempt of structure 0 (see NMS)
│   │       └── 0_m5_pos/      NMS round-2 (a displaced re-run) nests under that attempt
│   ├── 1/                     …
│   ├── step1_ensemble.xyz     every final structure of the step, one multi-frame XYZ
│   ├── step1_survivors.xyz    the subset the `sample:` filter kept for the next step
│   └── _cache/                step.json + arrays.npz, manifest.json, failed_jobs.json
├── step2_refine/<id>/…
└── steps.csv                  Boltzmann summary per surviving structure
```

The two ensemble files are the step's results as geometry: `stepN_ensemble.xyz`
holds **every** parsed final structure (a GOAT step's whole conformer ensemble,
say), `stepN_survivors.xyz` only what the `sample:` filter passed on. Frames are
sorted ascending by the step's own ranking energy (the `sample.energy_type`,
electronic by default — the same energy `steps.csv` reports), and each comment
line carries `stepN id=<id> <label>=<hartree> Eh` — the label is `E`, `G`, `H` or
`E_ZPE`, naming that energy — so a frame is traceable to its structure directory and
its `steps.csv` row. Both files are rewritten
deterministically on every run of the step — `resume`, a cache hit, and
`rebuild-cache` regenerate them byte-identically.

NMS round-2 — re-optimising a displaced geometry — is an *attempt* on its parent, the
same model the convergence retry uses: the child lives inside its parent's directory
under the attempt that displaced it (`stepN/<parent>/attemptK/<child>/`), and the
winner is promoted back to the parent's canonical files — see [normal-mode
sampling](nms.md).

## Legacy (v1.3.1) configs

Old keys are auto-translated, each rewrite reported as a deprecation warning
(`initial_xyz`→`input`, `orca_executable`→`executables`, `sample_type`→`sample`,
the `mlff:`/`mlip:`/`trainer:` blocks → `options:`, `normal_mode_sampling`→`nms`, …).
`calculation_type`, a step with no `engine:` and a training step's template are
edited by hand. See [Migrating from v1 to v2](../get-started/upgrading-from-v1.md).
