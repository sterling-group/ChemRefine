# ChemRefine — operating guide for AI agents

ChemRefine runs **multi-step refinement pipelines** for computational chemistry: an
ensemble of candidate structures flows through ordered steps (conformer generation →
cheap screening → expensive refinement), each step runs one *engine* (ORCA, Q-Chem,
PySCF, MLIP potentials, MLIP training), and a *sample* filter between steps keeps only
the survivors worth the next step's cost. The workflow is a **YAML file plus a
`templates/` directory** — a reproducible artifact the user can inspect, version, and
rerun. Your job is to author and triage that artifact; ChemRefine's engine executes it
at HPC scale without you in the loop.

## The working loop

1. **Read the schema first**: `get_schema` returns the exact config schema (generated
   from the validating models — it cannot be stale) plus a descriptor per engine.
   An engine with `options_schema: null` (ORCA) is configured **through its template
   file**, not through `options:`; never invent options keys for it.
2. **Build seeds if needed**: `build_structures` (SMILES or raw XYZ → `.xyz` files;
   heed its warnings — charge/multiplicity parity mistakes produce garbage silently).
   `lookup_smiles` resolves compound names via PubChem (needs network).
3. **Write the config**, then **`validate_config` until `ok` with no surprising
   warnings**. Issues carry the field location (`loc`); warnings name silent no-ops
   (undeclared option keys, `nms: true` on an engine that cannot NMS, missing files).
   Then **`save_config`** puts the reviewed YAML on disk — it re-validates and refuses
   to write anything unrunnable, so it is also the final check.
4. **`scaffold_templates`**, then edit each starter (`read_template` /
   `write_template`) — the template *is* the calculation for template-driven engines:
   ORCA keywords, `%pal`, `%maxcore` all live there.
5. **Show the user the YAML before long runs.** The config is the reviewable protocol;
   that is the point of ChemRefine over agent-executes-everything tools.
6. **`start_run`** — returns immediately; the run is a detached process that owns the
   tree's lock and survives your session. **Never wait busily**: poll `run_status`
   (survivor counts per step, failure counts, log tail) at sensible intervals.
7. **Read results with `get_results`** (paginated `steps.csv`: energies in Hartree and
   kcal/mol, Boltzmann weights at the step's own sampling temperature and energy type).
8. **Triage failures with `get_failures`** — each record has a kind and reason, the
   payload carries the exit-code taxonomy, and the standard recovery is
   `start_run(action="rerun-errors")` (re-attempts only the pending failures, then
   continues; earlier steps cache-hit).

## Recipes

The ORCA-family `operation:` vocabulary (each engine's own list is in `get_schema`'s
`engines.<name>.operations`; the top-level `operations` is the union across engines):
`opt_sp` (optimize + single point), `sp`, `freq`, `pes` (scans), and the ensemble
generators `goat` (conformers), `docker` (poses), `solvator` (explicit solvent).

**Conformer funnel** (the canonical ChemRefine job): step 1 generates/screens cheaply
(`operation: goat` on an xtb-keyword ORCA template, or an MLIP step — `mlip`, the direct
engine, runs the model from a Python template with no ORCA, the cheapest screen), sampling
`{method: boltzmann, percent_cumulative: 99}`; step 2 refines the survivors at DFT
(`operation: opt_sp`) with `{method: min, window_kcalmol: 3}`; a final `sp` or `freq`
step does the high-level energies. Sample on `gibbs` instead of `electronic` when a
frequency calculation provides it and the question is thermodynamic.

**Transition states**: OptTS in the ORCA template (`!OptTS Freq ...`), then **verify
before trusting**: `get_frequencies` must show *exactly one* imaginary mode
(`imaginary_count: 1`; `null` means no frequency table — no evidence at all), and
`analyze_mode` on that mode must show the displacement concentrated on the intended
reaction coordinate — forming/breaking bonds at the top of `bond_changes` (negative
rate = forming, positive = breaking). A large imaginary frequency on a methyl rotor is
the classic false positive. `get_structure` returns the same structure as extended-XYZ
text — with a mode's displacement columns when you pass `mode_index`, which is what a
viewer animates. `list_structures` enumerates first: which ids a step holds and each
one's modes with their frequencies, so a mode is chosen rather than guessed at.
Called with no `step` either returns the **input seeds** instead, numbered as the
run will number them:
the one way to check what a workflow is about to compute on before starting it.
Spurious extra imaginary modes: set `nms: true` with
`options: {target: ts}` — ChemRefine displaces along the spurious modes and reruns
until the count is verified, mechanically.

**Minima**: `imaginary_count: 0` from an explicit frequency run; ChemRefine's
`nms: true` (default `target: minimum`) automates shaking off residual imaginaries.

**MLIP fine-tuning**: the `mlip-train` engine trains on the prior ensemble as a
pipeline step; its template is the backend's own config — start from the shipped
fine-tune example, not from scratch.

**Qiskit** uses the `qiskit` engine for every operation. Choose `operation` and the matching
`options.algorithm` from the schema's operation profiles. Only `sp` needs a Python
template and sets the per-structure energy in hartree. Choose solver components
from the engine's `component_catalog`. There are no gradients, frequencies or NMS.
`properties`, `dynamics`, `circuit_analysis` and `resources` generate workers and
preserve incoming energies. Keep the scheduler header and `on_failure: stop`.
With explicit inputs a report runs once. For a method supporting links, use
`options.source: previous` or `options.source: {step: solve}` to consume that
step's result for each survivor. Omit the input supplied by the link and keep
other required settings under `options.algorithm.options`. Check planned exports,
job counts and any remote budget before running.

**IBM hardware** is disabled for new submissions by default. Start with
`examples/tutorials/qiskit_hardware/input.yaml` for a local H₂ comparison.
For the local Runtime estimator, use `mitigated.yaml` in the same directory.
The `pauli_estimation` properties method accepts `z_verification` beside
`estimator` and `trex` and `zne` under `estimator.options`. Check nominal
and expanded shot counts separately. Verify the known logical Z symmetry
before borrowing the H₂ example for another molecule.
`chemrefine qiskit report CONFIG` reads benchmark results from disk.
`chemrefine qiskit estimate CONFIG` estimates a fresh pass offline. Repeat
it after the local solve to count linked Hamiltonian measurements.
`chemrefine qiskit devices --fake-backend FakeManilaV2` stays offline.
An explicit `--account-name` on `devices` or `estimate` queries IBM read-only.
Never request tokens in chat or put them in YAML. Review the exact backend,
allocation and estimated work with the user. Real execution requires a
separate CLI grant of `--allow-hardware BACKEND` for that invocation.
Inspect provider journals before any retry.

**Spin-state ladders** (the shipped spin tutorial's shape): optimise once in the
ground-state guess, then score the same survivors at each multiplicity with per-step
`multiplicity:` overrides and `sample: {method: min, count: 0}` — `count: 0` keeps
*everything*, because a ladder compares energies rather than filtering. Check electron
parity on every rung.

**Redox ladders** (the redox tutorial's shape): per-step `charge:` overrides
(−1 / 0 / +1 with multiplicities 2 / 1 / 2 for a closed-shell parent), `count: 0`
throughout; potentials come from energy differences between the charge-state steps.
Score the ladder on the MLIP surface first (`mlip-extopt` — the `omol` task carries
charge and spin), then repeat the rungs on `orca` to confirm. `pyscf` /
`pyscf-extopt` are the DFT alternatives when ORCA is not available.

**Docking & microsolvation**: `operation: docker` generates guest poses (sample the
best few), `operation: solvator` adds explicit solvent through the template's
`%solvator` block; refine survivors with `mlip-extopt` then `orca`, overriding
`charge` where the guest is an ion. `qchem` steps follow the same pattern with `.in`
templates.

## Failure triage (the ledger's vocabulary)

| ledger kind | it means | the usual move |
|---|---|---|
| `output missing` | crashed, killed, or never started (OOM and walltime look like this) | fix resources, then `rerun-errors` |
| `unparseable` | an output exists but is truncated/corrupt | inspect the file, then `rerun-errors` |
| `unreadable` | an output is there but the account running ChemRefine cannot read it; the reason names the file and the system's error | never re-run while it is unreadable: have read access restored, then `resume` (a `stop` step) or `rebuild-cache` |
| `did not terminate normally` | the program did not end cleanly: it aborted with its own error, or its job was stopped or killed — the reason then names the job's `.runlog` and how it ended | read the reason first: `exit_code=143` or `130`, or a run that left no footer, is a job that was stopped (a walltime, a `scancel`, an interrupt) and needs resources, not an edit; otherwise read the log tail via `run_status` and fix the input/template; then `rerun-errors` |
| `did not converge` | SCF or geometry unconverged | `rerun-errors` retries from the best geometry; consider a better start or looser thresholds |
| `NMS: target stationary point not reached` | displacing + rerunning never hit the target imaginary count | inspect with `get_frequencies`/`analyze_mode`; adjust `displacement_value` or the template, then `rebuild-nms` or `rerun-errors` |
| `NMS: winning child not promoted` | a displaced child reached the target, but the structure's canonical path holds another calculation: a run stopped before promoting it, or `target` was edited since the children ran; a rebuild reports it and moves no output | nothing to adjust: `rerun-errors` re-attempts the structure and promotes a winner |
| `failed` | a generic engine-reported failure | read the step's output via `run_status`'s log tail, then `rerun-errors` |

Two situations that look like they need a recompute and do not:

- **Turning `nms: true` on over a finished step** (some "minima" carry imaginary
  frequencies): edit the config, `start_run(action="resume")` — round 1 is adopted from
  disk and only the imaginary parents' displacement children are submitted; follow-up
  steps recompute only the rows whose parent the resolution changed.
- **`resume` refuses naming `rebuild-cache`**: the tree's manifest carries no provenance.
  Run `start_run(action="rebuild-cache")` once (re-parses, submits nothing), then
  resume as usual.

## Hard rules

* Steps must be numbered contiguously from 1; step/config knobs are validated
  strictly — unknown keys are errors, so write only what the schema names.
* `charge`/`multiplicity` are global with per-step overrides; check electron parity.
* Every template-driven step needs `templates/stepN.<suffix>` (or `template:` naming a
  file); scheduler-run steps need the SLURM header files. `validate_config` warns on
  gaps; `scaffold_templates` fills them.
* One driver per output tree (`start_run` refuses while the lock is held). Recovery
  actions (`resume`, `rerun`, `rerun-errors`, `rebuild-cache`, `rebuild-nms`) are the
  vocabulary for everything after a first `run`.
* Every `get_failures` payload carries `exit_codes` — exception class → process exit
  code, the whole taxonomy — so read a code's meaning from there, never from memory.
