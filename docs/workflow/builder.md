# GUI (workflow builder)

`chemrefine gui` opens a click-through builder for the workflow YAML in your browser.
Two columns, each with its own tabs: on the left **Builder** (workflow settings and steps
as forms) or **Agent** (the chat); on the right **input.yaml** (the file being built,
live) or **Structure** (a 3D view). The layout follows the IQmol submission window —
select on the left, read the resulting input on the right — and the tabs mean the editor
stays visible while the agent works in the other column.

The Run panel and the validation report sit below the right column's panels, so they
stay visible whichever tab that column is showing.

!!! tip "Try it online"
    The builder also runs on this site, no install needed: **[open the
    playground](../playground.md)** (also in the top navigation). The online copy
    builds and copies/downloads YAML from the same live schema; running validation,
    saving files, editing templates, connecting to IBM and viewing quantum
    results need the local `chemrefine gui`.

```bash
pip install 'chemrefine[gui]'
chemrefine gui                     # start from scratch
chemrefine gui input.yaml          # load an existing config into the builder
chemrefine gui --no-browser        # print the URL instead of opening it
```

**Open…** in the header loads a workflow already on disk, without restarting. That is how
you look at a **finished run**: open its `input.yaml` and the whole tree comes with it —
the Run panel with its per-step survivors and failures, the results table, and the
Structure pane with every step's computed geometries beside the seeds they came from.
Unsaved edits are never overwritten; you are asked first.

The app binds **127.0.0.1 only**, behind a per-session token carried in the launch URL —
by default on a **stable per-user port** (hashed from your username), which is what makes
the one-time cluster setup below possible.

!!! warning "On a shared machine, use `--no-browser`"
    Opening a browser for you passes the tokened URL as a command-line argument, where
    any other user on the node can read it out of `/proc`. The token is the only thing
    guarding `/api/save` and `/api/run`, so on a multi-user host print the URL and paste
    it yourself. See [the security notes](../internals/security.md).

## From a cluster

The GUI runs where the scheduler and the output tree live — the same rule as
[the MCP server](agents.md#route-1-your-own-mcp-client) — so install `chemrefine[gui]`
on the cluster and run `chemrefine gui` inside your SSH session. A login node has no
browser worth opening: the launch checks whether anything here would open a *window*
— not merely whether a display is set, since `ssh -X` sets one on nodes whose only
"browser" is lynx — and prints the route to your own machine instead. Over SSH it
prints that route even when something did open locally, because a tunnel beats a
forwarded display. Two shapes:

- **One-time** — add the two lines the launch prints to `~/.ssh/config` on your own
  machine:

    ```
    Host login.hpc.example.edu
        LocalForward 21244 127.0.0.1:21244
    ```

    Every future connection to that host then carries the tunnel silently, and the
    routine becomes: run `chemrefine gui` on the cluster, copy the printed URL, paste it
    into your local browser. The port is hashed from your username, so it holds still
    across sessions; if something else already holds it, that launch falls back to a
    free port and prints an adjusted recipe for the session.

- **Ad-hoc** — `ssh -L 21244:127.0.0.1:21244 login.hpc.example.edu` in a second local
  terminal, for exactly one session. Also the answer when a *second* concurrent
  connection with the stanza reports `bind: Address already in use` — a warning, not a
  failure: that connection works, it just carries no tunnel of its own.

Any local machine qualifies — the requirements are an SSH client and a browser. Linux
and macOS terminals and Windows PowerShell run exactly the commands above (Windows 10+
ships OpenSSH; the config file is `C:\Users\<you>\.ssh\config`). **VS Code Remote-SSH**
needs none of it, on any OS: it auto-forwards the port and makes the printed URL
clickable. MobaXterm (*Tunneling* tab) and PuTTY (*Connection → SSH → Tunnels*) store
the same forward in their session settings. OpenSSH can even add a forward to a live
connection (press Enter, type `~C`, then `-L 21244:127.0.0.1:21244`) — though OpenSSH
≥ 9.2 keeps that command line disabled unless `EnableEscapeCommandline yes` is set.

Always paste the URL the **current** launch printed: yesterday's URL reaches today's
server on the same stable port, but its token died with its session, so the page
reports a stale token — that is the gate working, not the tunnel failing. A bookmark of
the open page carries no token at all: the page moves it out of the address bar into the
tab's `sessionStorage` on load, so a bookmark needs the printed URL too.

## What the builder knows

The forms are rendered from `chemrefine schema`'s document — the same schema the loader
validates with — so every knob, enum and default is current by construction:

- **Steps**: add/remove/reorder (numbering stays contiguous automatically), engine
  dropdown from the live registry, operation, template override, `on_failure`,
  per-step charge/multiplicity. A new step takes the previous step's engine, and the
  first one waits for you to choose. An engine name is read in any case, as the config
  reads it, so a loaded `ORCA` step shows `orca`'s operations and fields.
- **Executables**: the program-name field suggests the keys the registered engines read
  from `executables:`, the ones the engine table lists.
- **Engine options**: a subform from the engine's own declared options model. Engines
  configured through their template (ORCA) say so instead of showing an invented form.
- **Quantum components**: `qiskit` exposes mapper, algorithm, ansatz, reference,
  estimator, sampler, optimizer and initial-point selectors for single points.
  For reports, select the operation and a compatible algorithm. For a linked
  report, select the source step and root. Each component has its own option fields,
  research-status label and declared supported domains. **Edit all component options
  as YAML** handles nested mappings, arrays and file inputs; **Edit all engine options
  as YAML** handles the whole option mapping. Changing a component preserves its
  existing settings, so validate afterward and repair incompatible fields.
- **Sampling**: method dropdown (`boltzmann` / `min` / `max`) with exactly that
  method's fields.
- **NMS**: toggling `nms` reveals the NMS knobs.
- Unknown option keys in a loaded config are **kept untouched** (script templates may
  read them as placeholders); the step notes them.
- **Muted values are defaults** (or, for per-step charge/multiplicity, the inherited
  workflow value): the spinner steps from them like real values, but they stay out of
  the YAML until you change them — the file carries only your deviations. Setting a
  field back to its default removes it from the YAML again.

## Qiskit and IBM Quantum

[Follow the illustrated H₂ example](../tutorials/qiskit-gui.md) to try
the controls without using hardware. In a [source checkout](../get-started/qiskit.md)
start at the repository root.

```bash
python -m pip install -e '.[gui,qiskit-runtime]'
chemrefine gui examples/tutorials/qiskit_hardware/input.yaml
```

- **Qiskit · IBM Quantum** appears above the steps when a workflow uses
  Qiskit. **Estimate saved workflow** reads local files. Check the
  **Real QPU** subtotal to distinguish simulated jobs from hardware work.
- **Saved account** accepts an existing Runtime SDK profile or a managed
  alias such as `chemrefine:lab`. **Connect an IBM Cloud API key** verifies
  an instance and saves the key on the GUI host. See [credential handling
  over SSH](../internals/security.md#ibm-quantum-credentials) before connecting.
- **Check devices and balance** queries IBM for active devices, plan and
  [resource units (RU)](../engines/qiskit-hardware.md#reading-resource-units).
  Choosing a device here leaves the workflow unchanged.
- **Quantum execution** appears on steps that use a supported sampler or
  estimator. Apply the device there, review the limits, then validate and
  save. For Pauli measurement you can also set grouping, total shots and
  pilot shots per group. Switching providers can replace provider settings.

Paths to integrals and circuits resolve from the saved YAML file's directory
on the server. Keep [complete bundles](../engines/qiskit-checkpoints.md)
with the workflow when moving it. The builder edits file references.

## The right column is the file

The local server parses and emits the workflow YAML. Tick *edit as text*
to type YAML directly, then *Apply to form* to continue clicking.
The form can normalize numeric values on save. When reusing a cached
Qiskit preparation, [save both copies consistently](../tutorials/qiskit-gui.md#confirm-the-local-results-are-reusable).
Use *Copy* to paste the current YAML into another editor.

**Validate** runs the same structured check as `chemrefine validate`: errors and
warnings appear under the YAML, each anchored to the field that caused it. **Save…**
writes the file (with a directory browser); **Scaffold templates** then fills every
missing step template and SLURM header with a commented starter, and each
template-driven step gains an *Edit template…* editor.

## The Run panel

Once a config is saved (local GUI only — the playground stays build-and-copy), a
**Run** section appears below the right column's panels:

- **Run** starts over. **Resume** reuses matching caches and **Rerun errors**
  retries failed work. Confirm the saved workflow and action. A driver
  holding the run lock blocks another launch (exit code 10).
- The **status table** shows survivors, recorded failures and cached steps.
  Expand **driver log tail** to diagnose errors. The panel polls every five
  seconds during a run.
- **Results for step** shows energies, ΔE and Boltzmann weights from
  `steps.csv`. For a Qiskit step, **Quantum results** also reads verified
  artifacts. It can show an expectation, sampling error and shot counts
  even when a standalone report has no energy row. Linked measurements
  preserve the parent energy in the table. The read-only viewer supports
  XYZ seeds and surviving structures. CSV conversion would write files.

For new IBM submissions, [review the workload and exact instance](../tutorials/qiskit-gui.md#review-without-submitting).
The GUI requires a verified Open Plan with available RU and one-time
approval for the selected backend. **Starting** includes the IBM access
check before the driver takes the run lock. A refusal can go directly to
**failed**. The GUI tracks the process until it exits. Inspect the
[provider journal](../engines/qiskit-recovery.md) before retrying.

## The Structure pane

The right column's **Structure** tab draws structures — pick what to look at, and a
structure id if you want one other than the first.

**input (seeds)** is the default, and the only view that works before anything has run:
it draws what step 1 will be handed, so *"did I point `input:` at the molecule I meant?"*
is a click rather than a run. The seeds are numbered by the same code the pipeline uses,
so the id you inspect as `2` is the `2` that turns up in `steps.csv` afterwards.

Picking a **step** instead draws that step's cached structures, so it has to have run —
which, with **Open…**, is how you compare what went into a finished run with what came
out of it.

Both boxes are dropdowns you can also type into: they offer what the step actually holds —
its structure ids, and each one's modes named by frequency, so `-820.4 cm-1 (imaginary)` is
picked rather than a mode number guessed. A step that computed no frequencies (a GOAT
search, an MLIP screen) offers no modes and says so. Both lists come from the step cache,
so they work on a tree copied off a cluster with no output files.

Give it a **mode #** and it animates that normal mode instead of drawing a still: the
displacement vectors are re-parsed from the structure's own output (the tensor is a
transient the pipeline displaces along and is deliberately not cached), so this is the
picture that goes with `analyze_mode`'s numbers — is the imaginary mode the reaction
coordinate, or a methyl rotor.

**Numbering the atoms** is a row of five blobs, each showing the label it draws, after
Chemcraft's *Labels on atoms* menu — pick one and it replaces the last:

| blob | draws | Chemcraft's name |
|---|---|---|
| *(empty)* | nothing — the default | Clear labels |
| `0` | file order, from zero | Show atoms seq. number |
| `1` | numbered from one | Show atoms seq. number |
| `C1` | element and its own ordinal — `C1, H1, H2` | Show types+numbers in group |
| `C` | the element only | Show atoms types |

Each numbering convention is somebody's default, and they disagree: file order is what
`analyze_mode` reports in `top_atoms[].index`, so that is the one to pick when reading its
output against the picture, while papers and most GUIs count from one. `C` is deliberately
not unique — six carbons all read `C`. It answers "what is this atom" rather than "which
atom is this", which is the question when reading a geometry you did not build.

The control sits with the viewer rather than with the step and structure pickers, so it
works on a [file you opened or dropped](#opening-a-structure-file-on-its-own) with no
workflow at all. Changing it redraws what is already on screen: the view angle and any
running animation survive. Labels sit at un-displaced positions while a mode animates, so
an animating atom swings through its own number.

Numbers are drawn at a size fixed in **Angstroms**, not in pixels, so one stays the size of
the atom it names at every zoom. That is not how the viewer draws labels by default — a
label is a sprite whose size is fixed in screen pixels, so it would otherwise stay put while
the molecule shrank around it — and it is why turning or zooming re-sizes them rather than
re-drawing them. The size is bounded on **both** axes: a digit's ink is 0.36 Å tall, which
fits inside the 0.60 Å hydrogen sphere, and no label's ink may exceed 0.85 Å across, so a
three- or four-character label is scaled down rather than sprawling over its neighbours.

Each number is sized from **its own atom's distance from the camera**, so it keeps the same
proportion to the atom it names wherever that atom sits in the structure. The spheres are
perspective-projected — a hydrogen at the front of an 8 Å-deep molecule is drawn about 1.4×
the size of an identical one at the back — and a label that ignored that would fit its blob
at one depth and overflow it at another. A number whose atom passes behind the camera
disappears with it.

Each number's texture is **re-drawn at the resolution it is being shown at**, so a label
stays as crisp as the atoms beside it. Those atoms are solved per pixel by a shader and have
no resolution of their own; a label is a bitmap, and drawing a bitmap larger than the pixels
it was drawn with is what makes text soft. No single texture size can serve every zoom — the
right one spans more than a factor of ten — so it is re-drawn when it drifts, rather than
picked once.

They are depth-tested too, so a number on the far side of the structure is hidden by the
atoms in front of it, as it would be in Chemcraft. Each one is pushed toward the camera
along **its own line of sight** — not along a shared view axis, which under perspective
would slide it off its atom by more the further it sat from the centre of the pane, and
swing it about as you turned the structure.

A SMILES `input:` (a `.csv`) is the one source the pane refuses: seeding from it *embeds*
the molecules and writes them into the output tree, which a read has no business doing.
Use `build_structures` to write `.xyz` seeds and point `input:` at those, or just run it.

## Opening a structure file on its own

The pane also takes a **single file**, with no workflow involved: drop one onto the
Structure tab, or use its **Open a file…** button for a file on the machine the server
runs on. This is deliberately a different door from the header's **Open…**, which loads a
workflow and brings its whole tree — steps, cache, seeds, the Run panel. This one answers
"what is in this file" and stops there; it leaves whatever workflow you have open alone.

Reading is ASE's, so it takes about ninety formats — `.xyz`, `.cif`, VASP `POSCAR`,
Quantum Espresso, CASTEP, FHI-aims, LAMMPS, and the rest. Most of those are **periodic**,
and those carry a cell, so this is the one path in ChemRefine that produces a structure
with a `Lattice=` line and the box the viewer draws from it.

!!! note "Viewing a periodic file is not computing on one"
    Nothing here makes such a structure runnable. `input:` still accepts only an `.xyz`
    file, a directory, or a SMILES `.csv`; no engine parser captures a cell, and the step
    cache stores symbols and positions. The pipeline is molecular today.

A dropped file is read from its **contents**, because over a forwarded port your browser
and the server are different machines and the browser hands over a basename and bytes,
never a path. A multi-frame file shows its last frame, as every other reader here takes
the last.

Structures are served as extended XYZ, which carries a `Lattice="…"` line for a structure
with a cell; the viewer draws the box when one is there. ChemRefine's own pipeline is
molecular today — nothing in it sets a cell — so that path is groundwork rather than a
feature you can use yet.

The viewer is [3Dmol.js](https://3dmol.csb.pitt.edu/) (BSD-3), vendored under
`static/vendor/` and loaded the first time you open the tab, so a session that never
opens it never downloads it.

## The Agent chat panel

With the `[agent]` extra installed, the left column's **Agent** tab holds the
[embedded agent](agents.md) inside the GUI — switch to it and the `input.yaml` pane on
the right stays where it is, so you watch what the agent builds.

Pick the provider and the panel shows only the fields that provider can use: local
**Ollama** and **vLLM** need nothing but a model name, `custom` needs the endpoint's
base URL, and `openai` needs a key (see the
[model-policy note](agents.md#ai-agents)).

Then press **Check connection** before you type. It runs the same preflight as
`chemrefine agent --check` — is the endpoint there, does it serve the model you named —
and Send stays disabled until it passes, so a wrong port or a typo in the model name
costs you a click rather than a turn. Changing any setting asks for the check again.

Provider and model are remembered in your browser. **The API key is not** — it lives in
the tab for as long as the tab does, and is gone on reload. Set
`CHEMREFINE_LLM_API_KEY` before launching if you would rather not retype it.

Then talk:
the agent uses the same tools as everywhere else. Mutating actions **suspend** the
agent and appear as allow/deny cards naming the exact call and its arguments; nothing
touches disk or starts compute until you click *allow*. If the turn fails after your
verdicts were applied — the model endpoint dropping, say — the cards do not come back:
the calls you allowed have already run, and nothing is left for them to answer. The
conversation keeps them, though: your message and the changes that ran, with what they
returned, are there for the agent's next turn, so it knows what already happened. The
panel needs the local server, so the online playground shows a note instead.

When the agent saves the config, **the builder loads it** — even on a turn that fails
after the save — the form and the YAML pane
update, and the right column switches back to `input.yaml` so you see what changed. The
agent is told about whichever file the builder currently has open, so *"add a freq step
to that"* means the one on your screen. If you have unsaved edits of your own, nothing is
overwritten: a notice offers the agent's version and you choose.

A first workflow, end to end: add steps → pick engines and options → Validate →
Save… → Scaffold templates → edit the ORCA keywords in the template editor → **Run**
(or `chemrefine run input.yaml` in your terminal — same thing).
