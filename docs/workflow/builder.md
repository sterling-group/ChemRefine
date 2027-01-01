# GUI (workflow builder)

`chemrefine gui` opens ChemRefine Desktop in a private window. Start in the
[Workflow library](../tutorials/library.md) to copy an example, use **Builder** to
edit steps and inspect the YAML and structures, then choose where to run in
[Compute](../running/compute.md).

In **Builder**, the left column switches between scientific roles and **Agent** chat.
The right column starts on **Plan**. Use **input.yaml** for exact settings or **Structure**
for geometry, with the Run panel and validation report below.

!!! tip "Try it online"
    The builder also runs on this site, no install needed: **[open the
    playground](../playground.md)** (also in the top navigation). The online copy
    builds and copies/downloads YAML from the same live schema; running validation,
    saving files, and editing templates need the local `chemrefine gui`.

```bash
chemrefine gui                     # open the desktop Home page
chemrefine gui input.yaml          # load an existing config into the builder
chemrefine gui --browser           # open the desktop in a local browser tab
chemrefine gui --no-browser        # print a private link to the workflow builder
```

**Open…** in the header loads a workflow already on disk, without restarting. That is how
you look at a **finished run**: open its `input.yaml` and the whole tree comes with it —
the Run panel with its per-step survivors and failures, the results table, and the
Structure pane with every step's computed geometries beside the seeds they came from.
Unsaved edits are never overwritten; you are asked first.

## Desktop window

From a checkout of this version, install the desktop extra in your Python
environment and launch the app.

```bash
python -m pip install '.[gui]'
chemrefine gui
```

The `chemrefine-desktop` shortcut opens the same app. It uses a fresh
loopback port for each session. If a native renderer is unavailable, it tries
your default graphical browser. Save your edits before closing the window or
tab. The browser fallback stops after three minutes without a request or
heartbeat from the page. On a headless host, use the CLI and SSH instructions
below.

Choose **Host details** to see which computer serves this session and which
actions it supports. Availability describes the host tools. Check the chosen
worker, provider access and software before submitting work.

On **native Windows**, you can edit workflows and templates, validate inputs,
inspect local results, manage project data and configure compute profiles.
An SSH client allows transfers to a prepared [remote host](../running/remote.md).
Local pipeline execution, Slurm, cloud provisioning and pools require a
compatible execution host. Use a Linux host over SSH, or install ChemRefine
and its dependencies inside a configured WSL distribution. To open the Linux
GUI from Windows, run the following in PowerShell and open the printed link.

```powershell
chemrefine wsl gui --no-browser
```

The WSL session uses its own paths, profiles and installed software. Detecting
`wsl.exe` alone does not establish that the distribution is ready.

!!! warning "Use `--no-browser` on a shared machine"
    The automatic launcher passes a single-use code to the browser. Other
    users may see it in the process arguments before the browser connects.
    Keep the printed manual link private. See the [security notes](../internals/security.md#the-workflow-builder-gui).

## From a cluster

Install `chemrefine[server]` on the approved submission host. In your SSH
session, run `chemrefine gui --no-browser`. The server listens only on
`127.0.0.1` and prints a private URL. Note the port and replace `21244`
below with that number.

For a single session, open a second terminal on your own machine and run
the following, substituting your cluster login host.

```bash
ssh -L 21244:127.0.0.1:21244 login.hpc.example.edu
```

For repeated visits, add a forwarding rule in your local `~/.ssh/config`.

```sshconfig
Host login.hpc.example.edu
    LocalForward 21244 127.0.0.1:21244
```

SSH, headless sessions, `--no-browser` and explicit `--port` use the workflow
builder without the privileged desktop controls. Run the desktop on your own
computer for those controls. The default builder port is stable for a given
username. If it is occupied, the GUI
chooses another available port for this launch. Use that port in a temporary
forwarding command. Once connected, open the full printed link in your
local browser, including its fragment.

Any local machine qualifies — the requirements are an SSH client and a browser. Linux
and macOS terminals and Windows PowerShell run exactly the commands above (Windows 10+
ships OpenSSH; the config file is `C:\Users\<you>\.ssh\config`). **VS Code Remote-SSH**
needs none of it, on any OS: it auto-forwards the port and makes the printed URL
clickable. MobaXterm (*Tunneling* tab) and PuTTY (*Connection → SSH → Tunnels*) store
the same forward in their session settings. OpenSSH can even add a forward to a live
connection (press Enter, type `~C`, then `-L 21244:127.0.0.1:21244`) — though OpenSSH
≥ 9.2 keeps that command line disabled unless `EnableEscapeCommandline yes` is set.

Use the link from the current launch. Reopening the GUI creates a new
token, even if the port stayed the same. The page removes the token from
the address bar and uses tab session storage when available. A bookmark
of the open page cannot authorize a new session.

## Build a workflow by task

Start in **Builder** or choose **Explore 61 roles** in the workflow library.
Search by a scientific question, a role ID such as `T05`, or a record ID such
as `D04`. Filter by kind to focus on calculations, preparation, analysis or
options. **Details** shows which records a role needs and produces, the shape
and units of each field, conditions for reuse and relevant review examples.

### Connect a calculation and a selection

1. Choose **Single-point energy** (`T05`). Enter a starting structure file and
   choose an **Implementation**. The available choices come from this
   installation’s software registry. Choose **Edit execution settings** to
   configure the method or template.
2. Choose **Add role**, then **Rank and retain low-energy structures** (`T28`).
   Under **Use with calculation**, choose step 1 and set the number to retain.
   This selection belongs to the same step as the energy calculation.
3. Choose **Add role**, then **Optimize a geometry** (`T08`) and select the
   implementation. Under **Input connections**, choose the appropriate earlier
   output. Only earlier roles that can emit the requested record type are
   listed. Inspect the requirements beside the link. A matching type alone
   does not establish that the records can be used together.
4. Read the **Plan** panel. Select a role to inspect it, move it up or down,
   or disconnect a source. **Check plan** tests the bindings and handoffs.
   **Apply to steps** updates the execution settings shown in **input.yaml**.
   Check physical inputs, templates, licenses and software on the chosen worker
   separately. Validate and save before running.

### Drafts and evidence

You can save a draft with unassigned roles or missing records. **Review**
means a local check needs evidence. **Blocked** identifies a problem with the
role, implementation, settings or transfer. Select the affected role for the
reason. Where available, choose **Evaluate records** to inspect a local decision.
Check that its inputs belong to your study. Updating a connection or replacing
upstream evidence invalidates dependent evidence.

The plan is stored in `role_plan` alongside the usual `steps`. The builder can
infer roles from an older workflow without writing them to your file. Explicit
edits convert this view to a saved plan. **Undo role edit** restores the previous
state while no later edits would be lost. Unrecognized steps remain available
for review. **Execution settings** retains advanced controls and overrides.
Review existing templates whenever you reassign an implementation. The
online playground retains the basic operation editor for offline YAML drafts.

## What the builder knows

The forms read the same schema as `chemrefine schema`. You can adjust these settings
after choosing the task and software.

- **Step settings** include the template override, failure policy, charge and spin multiplicity.
- **Executables**: the program-name field suggests the keys the registered engines read
  from `executables:`, the ones the engine table lists.
- **Method settings** use the implementation’s declared options. Engines
  configured through their template (ORCA) say so instead of showing an invented form.
- **Keep structures** selects all structures or filters by `boltzmann`, `min` or `max`.
- **Sample modes** reveals the normal-mode sampling settings on compatible steps.
- Unknown option keys in a loaded config are **kept untouched** (script templates may
  read them as placeholders); the step notes them.
- **Muted values are defaults** (or, for per-step charge/multiplicity, the inherited
  workflow value): the spinner steps from them like real values, but they stay out of
  the YAML until you change them — the file carries only your deviations. Setting a
  field back to its default removes it from the YAML again.

## Edit the YAML

In the local GUI, open **input.yaml** and tick *edit as text* to type YAML
directly, then *Apply to form* to continue clicking. *Copy* puts the current YAML on
the clipboard — handy for pasting straight into an editor on a cluster.

**Validate** runs the same structured check as `chemrefine validate`: errors and
warnings appear under the YAML, each anchored to the field that caused it. **Save…**
writes the file (with a directory browser); **Scaffold templates** then fills every
missing step template and SLURM header with a commented starter, and each
template-driven step gains an *Edit template…* editor.

## The Run panel

Once a config is saved (local GUI only — the playground stays build-and-copy), a
**Run** section appears below the right column's panels:

- **Run / Resume / Rerun errors** launch the same detached driver the CLI would —
  each behind a confirmation naming the config, because this is real compute. A tree
  already held by a live driver is refused (the run-lock, exit code 10).
- The **status table** shows per-step survivors, ledgered failures, and cache state,
  with the driver's log tail underneath; it polls every 5 seconds while a run is live
  and stops when the lock is released.
- The **results table** pages through `steps.csv` for a chosen step — energies,
  ΔE, and Boltzmann weights exactly as the pipeline reported them.

## Execution history

Open **Execution history** below **Run** and click **Refresh history** for
the saved workflow. Expand a run for its step summaries, then choose
**Show attempts** to inspect recorded jobs. An older tree can have no records.

This panel is read-only. [Inspect unresolved submissions](../running/executions.md)
on the original host before retrying. For temporary workers use
[Recover in Cloud](../running/cloud.md#recover-existing-workers).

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

For a first workflow, choose a task and software, then review the plan. Select
**Validate**, **Save…** and **Scaffold templates**. Edit the templates and check
the settings before choosing **Run**.

## Record evaluation and saved plans

For a local task, open **Evaluate records**. **Try example data** loads
synthetic records for inspection only. Return to your own records before
attaching a result. You can import a JSON input mapping or paste records and
settings. T50 and T51 also accept one isolated, plain XYZ frame in angstrom
with up to 96 nuclei. Each row gets a local ID. Preserve your original
IDs and isotopes with an explicit D01 record when identity matters.

Select **Evaluate locally** and inspect the output records. This does not
launch a solver. **Attach result to plan** records the inputs, settings,
output and revision together. Edits to linked upstream evidence require a
new review. Proposals from interatomic distances are contact hypotheses.
They do not certify a bond order, reaction mechanism or saddle point.

Save the workflow as `input.yaml` in its own portable input folder.
Use **Projects → Register saved plan** to review and freeze a version with
the declared input files and templates. Run outputs are archived separately
in Results. Local evidence may itself contain sensitive structures or
settings. Check those records before sharing a workflow or sending its folder.
