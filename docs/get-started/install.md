# Install

ChemRefine is a **light orchestrator core** plus optional **compute backends**. The core
— the pipeline, ORCA and Q-Chem driving, SLURM submission — is installed separately
and needs no backend environment of its own. Machine-learned potentials, PySCF and
Qiskit are added afterwards; see [Installing engines & backends](../engines/installing.md).

For molecular Qiskit calculations, install `chemrefine[qiskit]` or provision the
managed `qiskit` backend. See [Qiskit installation](../engines/installing.md#qiskit-nature)
for optional providers and [the H2 tutorial](../tutorials/qiskit.md) for a first run.

## Open ChemRefine Desktop from Python

On a personal computer, install the GUI from the desktop branch with
[uv](https://docs.astral.sh/uv/getting-started/installation/). This places
ChemRefine in its own Python environment. On macOS you can use this route
without downloading a DMG.

```bash
uv tool install --python 3.12 "chemrefine[gui] @ https://github.com/sterling-group/ChemRefine/archive/refs/heads/feat/quac-desktop.zip"
chemrefine gui
```

If the shell cannot find `chemrefine`, run `uv tool update-shell` and open a new
terminal. For later launches just run `chemrefine gui`. Add an input path to open
an existing workflow. Use `--browser` to open a tab instead of a window.
This development link follows the branch. For reproducible installations,
replace `refs/heads/feat/quac-desktop` in the URL with the full commit SHA.

Python installations include the desktop workspace and diagnostics. Installer
updates, packaged engine management and packaged reference checks require a
standalone build. See [installing engines](../engines/installing.md) to set
up local calculations in a Python installation.

## Standalone desktop installers

Choose a ChemRefine Desktop preview from [GitHub Releases](https://github.com/quac88/ChemRefine/releases).
The Windows EXE, macOS disk images and Linux packages include their own Python runtime.
Check the release notes for OS requirements and signing status. See
[supported platforms](#supported-platforms) for execution options and storage. The Python installation steps
below are for developers and CLI users.

Use [Jobs and Tools](../running/desktop-tools.md) to inspect saved work, install
local engines and check scientific results directly in the desktop.

## Requirements

--8<-- "README.md:requirements"

Which program each engine needs is in the [engine table](../engines/index.md), along with
its options.

The base install pulls the scientific stack (`numpy`, `pandas`, `ase`, `rdkit`) plus
`pyyaml`, `pydantic`, `typer` and `packaging` — the exact version floors live in
`pyproject.toml`, held by CI's own floors job.

## Install ChemRefine

A dedicated environment is **recommended, not required**. Two reasons, both concrete: a
managed backend environment is built with the tool that created the environment you have
**activated**, and the backends land beside that environment when it is writable — so
deleting the environment removes them with it. On a system Python they land in
`~/.chemrefine/<interpreter tag>` instead and outlive any uninstall.

=== "pip"

    ```bash
    python -m venv ~/chemrefine-env && source ~/chemrefine-env/bin/activate
    pip install chemrefine
    ```

=== "uv"

    [`uv`](https://docs.astral.sh/uv/) is a single binary that needs no pre-installed
    Python and can bootstrap one — the fastest path on a bare system:

    ```bash
    curl -LsSf https://astral.sh/uv/install.sh | sh
    uv python install 3.13        # only if the system has no Python
    uv tool install chemrefine    # isolated install, `chemrefine` on PATH
    ```

=== "conda"

    ```bash
    conda create -n chemrefine python=3.13 -y
    conda activate chemrefine
    pip install chemrefine
    ```

### From Git (unreleased changes)

The development version installs straight from GitHub — a drop-in replacement for
`chemrefine` in any command above:

```bash
pip install "chemrefine @ git+https://github.com/sterling-group/ChemRefine.git"
```

### From source (contributors)

```bash
git clone https://github.com/sterling-group/ChemRefine.git
cd ChemRefine
pip install -e ".[dev]"   # every tool the gates call — pytest, mypy, mkdocs,
                          # ruff, pre-commit, build, pip-audit
pre-commit install        # REQUIRED — installs the hook itself, which the line
                          # above does not; CI runs these same hooks
```

## Check it works

```bash
chemrefine --version
chemrefine --help
chemrefine backends list     # known backends + which have an environment
```

Then run something: [Your first run](first-run.md).

## Supported platforms

ChemRefine separates the host you use to edit a study from the worker
that runs calculations. The desktop preview uses the existing
[workflow builder](../workflow/builder.md), including Compute, Results
and Projects. Its host details show which actions are available. A
detected tool still needs a working account and compatible software.

| Host | Desktop and files | Calculation route |
| --- | --- | --- |
| Linux | Desktop window or browser, local projects and catalogs | Direct Bash jobs, Slurm on configured hosts, SSH and cloud workers |
| macOS | Desktop window or browser, local projects and catalogs | POSIX execution where Bash, the engine and its script tools are present, or a remote Linux worker |
| Native Windows | Desktop preview, local projects, workflow authoring, validation and result exchange | Explicit WSL2 bridge or transfers to an existing POSIX worker using OpenSSH |

Only Linux hosts can serve the local UID-based sharing sockets. The
authenticated [team client](../running/team.md) can use a configured
network coordinator independently of those sockets. Use WSL2 or a POSIX
host for pool execution, cloud worker management and OpenTofu. Engine,
driver, CPU architecture and license support depend on the selected installation.
Only the compatible Linux platform wheel includes the optional compiled planner.

### Install the desktop preview

From a checkout of the fork in a dedicated Python environment run the
following. A Python 3.12 environment matches the installed-desktop test jobs.

```bash
python -m pip install ".[gui]"
chemrefine gui
```

The `gui` and `desktop` extras both include pywebview. Use WebView2 on Windows, the WebKit
renderer on macOS, or a compatible GTK or Qt renderer on Linux. Linux
distributions may package GTK separately. On Ubuntu 24.04 the GTK bindings
include `python3-gi`, `python3-gi-cairo` and `gir1.2-webkit2-4.1`. The chosen
interpreter must be able to import these bindings. See the
[pywebview installation notes](https://pywebview.flowrl.com/guide/installation.html).
If a native window cannot start, the launcher tries a graphical browser.
Use `chemrefine gui --no-browser` on a headless host. This source-install route requires Python. The standalone packages include it.

### Run from Windows

Install ChemRefine and the desired engines inside an existing WSL2
distribution. See [Microsoft's installation guide](https://learn.microsoft.com/en-us/windows/wsl/install).
The bridge never installs a distribution, translates YAML or copies data
without your knowledge. Use Linux paths for arguments passed to the
distribution. For example, after copying a study to `/home/me/study` inside
Ubuntu, check it in PowerShell before submitting any jobs.

```powershell
chemrefine wsl --distribution Ubuntu --directory /home/me/study validate input.yaml
chemrefine wsl --distribution Ubuntu --directory /home/me/study run input.yaml --dry-run
```

Place bridge options before the action. Add `--python /home/me/venv/bin/python`
to select a particular Linux Python with ChemRefine installed. Otherwise
`chemrefine` must be on the distribution's noninteractive PATH. The child
receives its arguments without a shell and its exit code is returned to the
caller. Use `chemrefine wsl gui --no-browser` to run the whole builder in WSL.
For reliable locks and permissions, keep live run directories and private
catalogs on the worker's own local filesystem. Use reviewed SSH transfers
or project bundles to move results. The native and WSL applications have
separate user homes and separate engine installations.

### Storage and updates

| Data | Linux default | macOS default | Native Windows default |
| --- | --- | --- | --- |
| Profiles | `~/.config/chemrefine` | `~/Library/Application Support/ChemRefine/Config` | `%LOCALAPPDATA%\ChemRefine\Config` |
| Results and projects | `~/.local/share/chemrefine` | `~/Library/Application Support/ChemRefine/Data` | `%LOCALAPPDATA%\ChemRefine\Data` |
| Execution receipts | `~/.local/state/chemrefine` | `~/Library/Application Support/ChemRefine/State` | `%LOCALAPPDATA%\ChemRefine\State` |

Absolute `XDG_CONFIG_HOME`, `XDG_DATA_HOME` and `XDG_STATE_HOME` overrides take
precedence for their respective stores and use a `chemrefine` child. Without
overrides, existing Linux-style ChemRefine folders remain in use on other
systems. There is no automatic data migration. The execution journal for
a calculation stays with that run's outputs.

For desktop packaging, set `CHEMREFINE_PYTHON` to the trusted absolute path
of a Python interpreter with this ChemRefine version installed. A frozen
launcher without a usable worker interpreter refuses to start a calculation.
Use `CHEMREFINE_HOME` for an explicit private backend base. The per-user
fallback keeps an interpreter-specific subdirectory. New desktop backend
environments are kept outside the application installation. Existing Linux
CLI environments retain their normal writable-prefix behavior. Preserve
the user stores and run directories during upgrades.

Windows private files use native access controls and shared or exclusive
file locks. Keep them on a filesystem that supports these operations.
The application refuses untrusted permissions or redirected paths. It
never changes permissions on an existing shared folder to take it over.

## If something goes wrong

| Symptom | Likely cause |
|---------|--------------|
| `chemrefine: command not found` | Activate the env where you installed ChemRefine (`pip show chemrefine` to confirm). |
| `PackageNotFoundError: ChemRefine` at runtime | `pip install -e .` again — the editable install was removed. |
| `ORCA not accessible` | Set `executables: { orca: ... }` in the YAML to an absolute path, or put ORCA on `$PATH`. |

Anything that goes wrong once a run has started is in [When a run
fails](../running/when-a-run-fails.md).

## License

ChemRefine is released under
[AGPL v3](https://github.com/sterling-group/ChemRefine/blob/main/LICENSE).
