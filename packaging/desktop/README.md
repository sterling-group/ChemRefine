# Install ChemRefine Desktop

Open [the fork's releases](https://github.com/quac88/ChemRefine/releases) and choose a **QUAC Desktop** preview with the desired Sterling revision. Expand **Assets** and download one file for your computer. The automatic source archives correspond to the fork's build instructions. The release notes link to the application source.

The [manual workflow on the fork](https://github.com/quac88/ChemRefine/actions/workflows/quac-desktop.yml)
builds Sterling's `feat/quac-desktop` branch. Its default is a build with downloadable
artifacts. Enable publication only for a prerelease. See the
[release guide](https://github.com/quac88/ChemRefine/blob/main/.github/quac/README.md)
for the branch and revision controls. QUAC builds use the main edition and numbered
refreshes starting at r1001. An older installer may require a manual first upgrade.

Choose **main** for most installations. **python** is the edition from the integrated Python branch. It omits ChemRefine's Rust planner and toolchain. Only the main Linux x64 installer includes the compiled planner. Both editions bundle their own Python 3.12 runtime, desktop libraries and example workflows. Neither requires a separate Python installation, pip, Docker or a cloud account.

| System | Filename ending | Installation |
| --- | --- | --- |
| Windows x64 | `windows-x86_64.exe` | Run the installer. Choose whether to add a desktop shortcut. Open ChemRefine from Start. |
| macOS 14+ on Apple silicon | `macos-arm64.dmg` | Open the image, drag ChemRefine to Applications, eject the image and open the installed app. |
| macOS 14+ on Intel | `macos-x86_64.dmg` | Follow the same steps. About This Mac identifies the processor. |
| Ubuntu 24.04 x64 | `linux-x86_64.deb` | Open with the system package installer and allow it to install required OS libraries. Launch from Applications. |
| Linux x64, per-user | `linux-x86_64.tar.gz` | Extract into a new directory. Open `ChemRefine` there, or run `./install.sh` from that directory to add a menu entry. |

**Preview trust and compatibility.** The automated preview builds lack Windows publisher signatures and Apple notarization. macOS uses local ad hoc signatures. Device security policies may block these builds. Follow your organization's software approval process. Do not disable system protections. Compare the download to the release's `SHA256SUMS` to check for corruption.

Desktop sessions use a private local webview. Windows uses WebView2 and macOS uses WebKit. The Linux archive targets Ubuntu 24.04 with glibc, GTK 3 and WebKitGTK 4.1. Use the DEB for automatic OS dependency handling. The app tries your graphical browser when a renderer is unavailable. The first launch does not download Python packages. You can prepare workflows and inspect local projects offline. Calculations need a suitable engine or a configured worker. [Windows job options](../../docs/get-started/install.md#run-from-windows) include SSH and an explicitly configured WSL2 environment.

## Try it

Desktop **2.0.0.dev4-r9** opens on **Home**. Choose **Single-point energy →
Prepare molecule → Load water**. Use the coordinates table to select the two
hydrogens and the oxygen for a measurement. Choose an unused study folder,
then **Create and open in Builder → Workflow map**. Inspect the roles and
shared records. This creates a private copy and starts no jobs. See the
[desktop study guide](../../docs/running/studies.md).


Open **Workflow library**, select the water single-point example, choose a new working folder and click **Copy and open in builder**. Inspect the geometry and validate the configuration. **Host details** shows the capabilities of the computer running the interface. Opening a study never starts a paid or local job.

## Connections and workflow design

Open **Compute → IBM Quantum** to paste an IBM Cloud API key, find accessible instances,
select one and connect. Allow access to your operating system’s credential store.
Use **Cloud** for provider access and worker limits. For an existing remote machine
choose **SSH workstation** and test your verified OpenSSH alias. The
[connection guide](../../docs/running/compute.md) explains credentials and job approvals.

**Builder** now asks what you want to calculate before presenting compatible software.
**Plan** shows the sequence of tasks, inputs and results. Use **input.yaml** to inspect
the configuration directly.

## Scientific roles and Remote Slurm

The builder exposes all 61 scientific roles, their record ports and typed
connections. Local record actions and worker calculations use distinct
controls. See the [role guide](../../plans/scientific-data-types/implementation.md).

For Ganymede 2, choose **Compute → Set up Ganymede 2** and enter your existing
OpenSSH alias with the same capitalization. Save the target and check the
cluster. Select **Set up worker → pyscf → Download here, install offline**
for CPU water calculations on Linux x86-64 with CPython 3.11 or 3.12 and
glibc 2.28+. The default remote installation limit is 60 minutes after upload.
Watch the stages and review **Installation log**. Check the worker and the
reported partitions again before preparing any work.
For the bundled CPU test choose **Compute → Remote Slurm → Water
reference → Check & review job**. Review checks storage, files, software
and prior jobs. Only **Submit one job to Slurm** and its confirmation can
start the calculation. Monitor and retrieve results in **Jobs & results**.
View the energy table or save the report and CSV. See the [desktop Slurm
guide](../../docs/running/remote.md#desktop-slurm-runs) for prerequisites,
duplicate protection, recovery and optional transfer to a saved workstation.

## Desktop refreshes

Refresh 9 adds 150 Sterling Lab calculations under **Workflow library →
Paper examples**. Choose one of six papers and preprints, then select a
scientific case and a calculation. Read the method, citation and verification
notes before opening a new study. The three original tutorials remain
available through the publication selector.

Refresh 8 uses scientific names in the task lists and keeps Projects local.
Molecules displays imported atoms and uses connectivity from MOL, SDF and
SMILES. XYZ previews show atoms only. The coordinates table is read-only.
The pool form retains budgets and limits without a speed or cost selector.

Refresh 7 links each Mac engine to the installed application’s bundled
Python and verifies the destination before setting up pip. In Projects,
Search reads the submitted fields directly. **Clear filters** resets them.
A stalled project read can be stopped without interrupting a write.

Refresh 6 keeps the empty-state message in sync after a project restore
or refresh. In **Tools → Validation**, choose **Set up and run all checks**
to review required downloads and check the local CPU engines together.
The new app keeps earlier environments available for rollback.

Desktop refresh 4 introduced **Jobs** and **Tools**. Open Jobs to
inspect local evidence and reconnect to existing receipts. Open Tools to
install or repair local engines, run CPU reference checks and configure
updates. The [desktop guide](../../docs/running/desktop-tools.md) covers
recovery, environment selection and rollback.
The build is displayed in Compute and Host details. Keep the existing 2.0.0.dev4 worker. The Mac may still display
2.0.0 in Finder. In the installation manifest, `desktop_build` identifies the
desktop revision and `version` identifies the compatible package version.
The worker import check now allows 120 seconds and the enclosing SSH check
allows 180 seconds. Worker setup and submission are separate actions.

## Project recovery and cloud safety

Use **Projects → Restore points** to manage local snapshots. Check a manual backup in a new project before relying on it.
See [Projects](../../docs/running/team-gui.md). Use **Cloud → Review limits**
before enabling any paid work. Read the [provider qualification guide](../../docs/running/cloud.md)
for launch-host prerequisites, billing limits and recovery.

**Tools → Diagnostics** previews an offline support report. Save it only if
you want a private copy. See [security and support](../../SECURITY.md) for
the known Pillow advisory and reporting process. Check the release archive
inventory in `desktop-dependencies.json` and build provenance using
[the publisher guide](SIGNED-RELEASES.md).

## Upgrade and uninstall

Close the app and finish or safely detach local jobs first. Keep project folders outside the installation directory. Download a newer copy of the same edition. Run the new Windows installer, replace the macOS application, or install the newer DEB. For a per-user Linux upgrade, run `./install.sh` from a fresh extraction. It checks the staged copy before switching versions. Keep the prior installer for rollback. Windows keeps older runtime generations until uninstall.

- Windows users can remove the app through **Settings → Apps → Installed apps**.
- Mac users can move the app to Trash.
- Remove the DEB through your package manager. The package is `chemrefine-desktop` or `chemrefine-desktop-python`.
- For the per-user Linux installation, run `~/.local/opt/chemrefine-desktop/install.sh --uninstall`. The Python edition uses `chemrefine-desktop-python`. For an unregistered directory, remove that extracted directory.

Both editions can coexist. They use the same [per-user settings and scientific stores](../../docs/get-started/install.md#storage-and-updates). Uninstalling preserves those stores. Save a backup before trying a new version.

## For maintainers

[Standalone desktop](../../.github/workflows/standalone.yml) runs on native builders. It verifies interpreter and dependency digests, installs from the local inputs, checks the app in a disposable workspace, creates each platform package and tests a relocated installation. The Linux job also opens a WebKit window on a virtual display. All four jobs must succeed before publication. Download the build artifacts from Actions for private testing. For a new prerelease on this fork, run the workflow on either integrated branch with **preview** selected. An intentional packaging push with `[desktop-preview]` in its final commit message also opts in. Each prerelease has a unique revision tag and leaves the stable release unchanged.

`bundle.py` stages the matching wheel and a private [standalone CPython](https://docs.astral.sh/python-build-standalone/) selected by `python.json`. Refresh dependency links deliberately by running `python -I packaging/desktop/lock.py` under Python 3.12 with uv 0.14.0 and packaging 26.4. Review all hash and version changes. The only source-only dependency is proxy_tools, built in isolation from the network with pinned setuptools. The installed manifest records the exact runtime, wheel, source revision and dependencies. The Ubuntu builder adds distribution-provided Python bindings for GTK and Cairo together with their copyright files.

For production signing on a controlled builder, the Windows script accepts `-SigningThumbprint` for a certificate in the build account with SignTool on PATH. On macOS configure `CHEMREFINE_MAC_SIGN_IDENTITY` and `CHEMREFINE_MAC_NOTARY_PROFILE` for a Developer ID identity and existing notarytool keychain profile. The hosted preview workflow uses neither credential. Verify signatures on the final files before distributing a signed release.

The installed application includes a diagnostic mode. On Linux run the launcher with `--self-test`, or run the executable in the macOS app's `Contents/MacOS` directory with the same flag. The Windows setup checks the installed launcher directly. The CLI is available as `ChemRefine-CLI.exe` on Windows or via the launcher with `--cli` on Linux and macOS.


### Updating the offline worker catalog

Keep the portable worker wheel separate from the desktop platform lock.
Resolve a clean Core run and a `[pyscf]` run with pip on Linux x86-64 for
each supported CPython minor. Use `--isolated install --dry-run
--ignore-installed --only-binary=:all: --report FILE` with the local
portable wheel and save the four reports as `core-311.json`, `pyscf-311.json`,
`core-312.json` and `pyscf-312.json`. Run
`python packaging/desktop/lock_worker.py REPORT_DIRECTORY` to rebuild the core
catalog and the engine-specific manifests in each plugin’s `worker-wheels/` directory. Review file origins, versions,
platform requirements, byte counts and hashes. Update size estimates if
necessary and test a disconnected installation before publication.

### Reproducing a controller-only release

For a desktop refresh that leaves worker code unchanged, record the original
source revision and SHA-256 of each edition's published portable wheel in
`worker-releases.json`. This file is keyed by package version. Use a full
checkout, the same pinned wheel builder as the workflow and
`python -I packaging/desktop/portable_worker.py --edition main --output worker-wheels`
(or the python edition). Pass `--worker-wheels worker-wheels` to the bundler.
Both build steps reject a hash mismatch. The manifest records the controller
and worker revisions separately. Bump the package version for a new worker
or a protocol change.


## Signed distribution

The [publisher runbook](SIGNED-RELEASES.md) describes the protected signing
environments, channel keys, five-asset signature and numerical checks.
The fork’s QUAC preview workflow signs the update record separately from
platform code signing. The installed application checks its own bundled
verification key before trusting a preview update. The signing key is
available only to the fork’s protected publisher job. See the
[fork guide](https://github.com/quac88/ChemRefine/blob/main/.github/quac/README.md).
Older builds require a one-time manual upgrade. New installations default
to daily notifications. [Tools → Updates](../../docs/running/desktop-tools.md#updates-and-rollback)
explains downloads, the Mac install-on-quit option, and rollback.
