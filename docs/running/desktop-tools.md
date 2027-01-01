# Desktop jobs and tools

The standalone application includes two views for operations that cross workflows.
**Jobs** brings together records on this computer. **Tools** manages the desktop
installation and runs local reference calculations. Both use the desktop's
authenticated local session.

For engine installation and update checks, open a standalone **QUAC Desktop**
package. See the [desktop installation guide](../get-started/install.md#install-the-desktop-preview).
A source or wheel installation provides diagnostics in Tools. It lacks the
bundled application and worker checksums needed to install or switch engines.
Install the desired Python extras in that environment directly if using a wheel.

## Find work after a restart

Open **Jobs** and search by profile, run ID, destination, or job number. Filter by
**Active**, **Needs attention** or **Complete**. Refreshing the list reads saved
records. A saved state can lag the scheduler. No refresh executes a workflow or
contacts a provider.

| Record | What to do |
| --- | --- |
| Workflow | Open the saved configuration in Builder. Check its execution history, attempts and output folder. |
| Remote Slurm | Choose **View Slurm job** to inspect the saved receipt. Use **Check and collect** to reconnect to the original job. Only request cancellation in the Slurm panel after reviewing the job ID. |
| SSH | **Reconnect** checks for a complete response and verifies the transfer. |
| Cloud | **Reconnect** checks existing workers. **Release workers** can discard uncollected data. Check provider billing and resources independently. |
| Pool | **Reconnect** inspects issued work. **Stop new work** drains pending requests. Active work may still finish and incur costs. |
| IBM Quantum | **Link IBM journal** reads the selected `provider_jobs` folder. Check the provider directly for ambiguous intents or a request without a result. |

Desktop runs link their workflow automatically. Choose **Link workflow** for
runs from earlier versions or another client. The link pins the original output
directory, even if the YAML changes. Jobs shows the newest 100 local runs per
linked workflow and also surfaces older unresolved submissions. **Unlink**
removes only the local shortcut.

A disconnected request may have reached the scheduler. Never launch a second
job to retrieve the first. Keep the local run directory and the original SSH
profile. If a receipt is unreadable, preserve it before attempting a repair.

## Manage engines

1. Save each remote computer in **Compute**. Use an SSH profile for QUAC and a
   **Remote Slurm** profile for Ganymede 2. On your Mac, **This computer** is local.
2. Open **Tools → Engines** and check the engine packages you want. Under
   **Install on**, select one or more computers. Check the package source
   shown for each. **Automatic** uses the offline catalog for supported
   individual selections on recognized G2 hosts. A combined set of multiple
   packages needs a host with package index access. Choosing offline explicitly
   stops setup if the selection is unsupported.
3. Choose **Separate environments** for one isolated environment per package on
   each machine. Choose **Combined environment** to share dependencies on each
   machine. For instance, PySCF and Qiskit on three machines create six
   separate environments or three combined ones.
4. Choose **Check compatibility**. Each selected computer checks the requested
   dependencies in a temporary environment. This can download large wheels,
   take time and use temporary disk space. A combined conflict blocks installation.
   Try separate environments or reduce the selection and check again.
5. Review the results and choose **Install selected** within 30 minutes. Keep
   the app open. Setup proceeds one environment at a time. A failure stops
   remaining installs, and earlier verified environments remain available.
   Changing a destination, package, source or layout requires a matching check.
6. For local packages, **Verify** retests the imports. **Repair** builds a new
   copy. Under **Previous copies**, verify and switch back to a saved copy.
   For SSH and Slurm, the last verified environment on each profile becomes
   its default. Switch under **Compute → Set up worker → Environment for new jobs**
   and test the connection before use. For the pinned Slurm water check, use a
   separate offline CPU PySCF worker.

Compatibility checks cover Python, wheel availability and dependency resolution.
Installation checks the resulting packages and imports. Confirm the actual
workflow's license, model weights, hardware and data requirements separately.

### ORCA and Q-Chem

In **Tools → Engines → External programs**, choose **This computer**, a
saved SSH server or a **Remote Slurm** profile. Select **Set up ORCA** or
**Set up Q-Chem**. ChemRefine looks for a local installation automatically.
For a server, choose **Find installation** and confirm the connection.

**Already installed?** Review the discovered paths. On your Mac you can
also choose the installation folder. On a server, enter an absolute folder
or executable path on that host and choose **Check paths**. If multiple
versions are detected, select the one you want.

- ORCA needs `orca` and `orca_2json` together.
- For Q-Chem, choose the folder containing `bin/qchem` and `qcaux`.
  You can specify the launcher, installation root (`qc`) and auxiliary
  folder (`qcaux`) individually for a nonstandard layout.

**Install on this computer** from the native Mac or Linux desktop.
Choose **This computer** and follow the appropriate flow.

- **ORCA** — sign in or register at [FACCTs](https://www.faccts.de/customer)
  or the [academic ORCA portal](https://orcaforum.kofo.mpg.de/filebase/).
  Download the correct `.run` installer for your processor. Select
  **Choose installer** and pick that file. Use only a trusted original
  download. ChemRefine checks its format, platform and permissions and
  binds the selection to its checksum. It cannot verify the publisher.
- **Q-Chem** — select **Get installer**. ChemRefine downloads the
  [official installer](https://www.q-chem.com/install/) and checks its
  SHA-256 against this build. If it has changed, setup stops. Have your
  registration email and order number ready or use the trial link.

Review the new location and select **Install and link**. Your approval
applies once to the displayed file. The installer runs with your user
permissions and may download more files or update your account settings.
ChemRefine supplies a fresh installation folder under `~/ChemRefine-Programs`
and checks it before linking. Answer the vendor’s questions in Tools. You
decide whether to accept the terms. Sign in only on the vendor’s site and
never enter a password into an installer question. The desktop keeps the
current question in memory. The vendor may create logs or transmit registration
information as explained in its [guide](https://www.q-chem.com/install/linux-macos/).

Keep the app open. **Stop setup** can leave partial files. Refreshing Tools
reads the current installer state without launching another copy. If you
chose another location, use **Choose folder** to link it. If the vendor
emails a node-locked Q-Chem license, open **Manage → Add license file**
for the new installation and select `qchem.license.dat`. The existing
file, if any, stays in place. A linked installation still needs valid
license access.

For SSH and Remote Slurm, find and link an installation already provided
on that computer. This control never deploys installers or licenses to servers.

**Link** saves verified paths on your desktop for the selected computer.
**Use in Builder** rechecks a saved link and shows what will change in your
draft. Select the corresponding execution target before running. **Manage →
Unlink** removes the shortcut while leaving existing workflows and installed
files alone. The lookup checks files only. On Slurm it sees the login
environment, so compute nodes may need different modules or license access.

### Local installation

For the CPU water example, choose `pyscf`. The supported Linux x86-64
desktop reuses the verified wheel catalog. Other local installs use the
bundled ChemRefine wheel and compatible binary packages from PyPI.
Availability depends on the platform and package. Native Windows supports
the core checks. Use a POSIX worker or an explicitly configured
[WSL environment](../get-started/install.md#run-from-windows) for calculations.

Local environments live outside the app, keyed by the installed wheel and
location. Moving the app or switching builds can require another local setup.
Existing folders stay intact.

### Engine setup on macOS

Refresh 7 uses Python's [linked environment support](https://docs.python.org/3.12/library/venv.html)
for local desktop engines. Each folder gets its own packages and links to
the interpreter shipped inside the app. ChemRefine rejects copied or
mismatched interpreters and checks the private package location before
initializing pip. Existing engine folders remain separate. Install the app
in a stable location and keep its bundle intact.

If a security prompt blocks Python, stop setup. Record which stage the app
reported and check the release source and system policy with the owner.
Avoid approving a series of newly generated executables. A signal number
alone does not identify the cause. Preview builds lack Apple notarization.
See [Apple's application security guidance](https://support.apple.com/en-us/102445).

## Remote environments

For one target, **Compute → Set up worker** also offers individual installation. A new installation
uses the package version, exact worker checksum and engine extra to select
a folder. **Repair in a new folder** uses an additional unique ID. Only a
verified setup changes the selection. Keep the original worker while a
calculation or transfer may still need it. The original location remains
selectable for existing installations.

The client saves the original interpreter or worker identity, ticket and
protocol for each job. A compatible desktop uses that information for
collection even if the selected worker changes later. A missing worker,
unrecognized protocol or different saved profile requires investigation.
The desktop never repairs or retries a remote job as part of an update.
See [Remote Slurm](remote.md#desktop-slurm-runs).

## Check scientific results

In refresh 6, **Set up and run all checks** lists the missing CPU packages
and their download sources. Review the list and available disk space before
confirming. Existing installations remain untouched. The desktop installs
only the missing base packages in private folders, then runs the three
local suites. If all packages are ready, the button reads **Run all local
checks**. Select any completed suite to inspect the results and saved report.
No cloud or hardware account is needed. Windows users can run the core
contracts independently.

After a desktop upgrade the previous app’s environments stay separate.
This prevents running an older ChemRefine library with new inputs. If the
package list changes, refresh Tools before confirming again. A failed
check stops the sequence. Inspect completed reports and the installation
status before trying again. Reopening Tools checks progress without
repeating the request.


Open **Tools → Validation**. Start with **Scientific contracts**. Additional
suites require the indicated local engine. A calculation runs in temporary
storage on the local CPU. The tests use fixed inputs, never a selected
research project, remote scheduler or IBM device.

| Suite | Checks | Reference |
| --- | ---: | --- |
| Scientific contracts | 8 | Unit conversion, two Boltzmann tests, saddle assessment, path ranking, replay of 24 local actions and a four-role water workflow |
| PySCF | 16 | Hydrogen atom, molecular hydrogen curve, gradient balance, minimum, vibrational stretch, optimized water geometry, energy, modes and the full water driver |
| Qiskit Nature | 3 | Exact H₂ in the one-alpha, one-beta sector with three mappings against an independent full configuration interaction energy |

The report shows the observed value, units, reference, absolute deviation and
acceptance tolerance for each case. Check the full JSON under the desktop
data directory's `validation` folder for the build and reference identity.
A missing or nonfinite result cannot pass. These values test a specified
model and software path. They are not experimental reference data.

The hydrogen dimer references use RHF/STO-3G. Compare the energy minimum
and finite-difference stretch with a gradient root and analytic Hessian.
The symmetric water minimum uses RHF/STO-3G with a 1.00782503223 u
hydrogen mass and a 15.99491461957 u oxygen mass. The three harmonic
references came from nuclear gradients differenced at ±0.0003 bohr.
The separate water workflow uses PBE/def2-SVP at fixed geometry and
an absolute tolerance of 10⁻⁶ Hartree. The exact H₂ benchmark uses the
stored integrals at 0.735 Å. Its FCI reference includes nuclear repulsion.

## Updates and rollback

**Tools → Updates** starts in manual mode. Choose **Check and notify** or
**Check and download in the background** and save the preference to check
on startup when the last successful check was at least 24 hours ago.
Choose **Check for updates** for an immediate check. Only the matching
edition, OS, architecture and installer format are considered.

An upgrade keeps an installer for the current revision before staging a
new one. If the original is unavailable, keep a verified copy from the
release page. The automatic path stops without a rollback copy. Personal
projects, databases and workers are separate from the installation.
[Back up your data](team.md#storage-and-recovery) before replacing a build.

- Preview releases use GitHub asset checksums. **Show verified download**
  rechecks the bytes and reveals the folder. The user installs the file.
- Signed channels check the publisher's update signature as well. Choose
  **Open signed installer** after saving work. Honor any operating-system
  prompts. Portable Linux archives open in their folder for manual installation.
- To return to an older version, review the **Rollback** entry and use the
  same installation process. Check the relevant worker, engine environments
  and existing receipts after changing versions.

The desktop does not silently replace a running application. Restoring an
installer does not reverse changes to scientific data or independently
administered databases.

## Prepare a support report

Choose **Tools → Diagnostics → Preview report**. Review the entire JSON, then
choose an existing destination and **Save private JSON**. A preview is good for
one export within 15 minutes. The desktop writes a new file with restricted
permissions and displays its location. No support request or upload occurs.

The report uses a fixed set of build identifiers, runtime and library versions,
capability flags, CPU count, a free-space range and aggregate counts for
connections, engines, local job states and worker setup stages. It excludes
raw command output, paths, machine and user names, connection labels, tokens,
journal text, structures and results. A damaged inventory is marked unavailable.
The GPU utility flag means a command was found. It does not test a device.

Tell the distributor which view and controls you used and the first safe error.
Only share fields you have reviewed. Keep private data and security reports
out of public issues. Never rerun a paid job solely to generate a report.
