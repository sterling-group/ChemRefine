# Run on an SSH workstation or existing VM

Choose **SSH workstation** or **Cloud VM** in [Compute](compute.md) and save an
OpenSSH host alias with CPU and GPU limits. The same commands work for a
departmental desktop and a machine you have already provisioned in the cloud.
The remote runner never creates or shuts down a VM. A rented VM can continue
to accrue charges after the workflow finishes.

## Connect from the desktop

1. In **Compute → Add a connection**, choose **SSH workstation**, or **Cloud VM via SSH**
   for an existing VM. Use a friendly profile name, for example `desk`.
2. Select a trusted OpenSSH alias or enter a hostname. The menu suggests literal
   names from `~/.ssh/config` on this computer. Aliases defined in included files
   can still be typed. Keep your private key in OpenSSH or the local agent.
3. Set CPU and GPU limits, click **Save target**, then **Test connection**.
   The check signs in noninteractively and imports the remote worker to verify
   compatibility. It sends no workflow and starts no calculation.
4. In **SSH runs**, select a saved target and a clean study directory, then
   **Review transfer**. Only **Transfer and run** starts the jobs.

An example entry for an existing account in `~/.ssh/config` follows.
Use the address, login name and port supplied by your administrator.

```sshconfig
Host lab-box
    HostName workstation.example.edu
    User your-login
    Port 22
```

## Prepare both machines

For multiple engine packages or computers, use
[Tools → Engines](desktop-tools.md#manage-engines). You can check dependencies
and choose a combined environment or separate environments per computer.
[External programs](desktop-tools.md#orca-and-q-chem) use existing installations.

For a single worker, install the same ChemRefine release on both hosts.
In **Execution targets**
expand **Set up worker**. Select the optional engine dependencies for this
installation, or choose **Core only** if the site already supplies the
programs. Confirm **Install private worker** only on a host where you are
allowed to install software. The desktop transfers its verified Python
wheel and the host installs binary dependencies in its own environment.
The environment is under `~/.local/share/chemrefine/workers/VERSION`.
See [worker setup](#worker-setup-progress-and-recovery) for package sources,
progress and troubleshooting.

**Test connection** verifies a noninteractive login. On macOS, GUI SSH
connections search both common Homebrew directories so that a
`ProxyCommand` can find `cloudflared` even when started from Finder.
If a terminal login works but the app still fails, check that the same
alias, user, identity file and proxy are in your OpenSSH configuration.
Complete any required Cloudflare Access sign-in and unlock the SSH key
in the agent. Verify unknown or changed fingerprints independently.
A profile name labels the connection. The alias determines the login.

Without the private worker, the destination needs
`python3 -I -m chemrefine` available in its noninteractive SSH environment,
along with the selected engines, licenses, and any required device drivers.
Use a system environment or a virtual environment on the SSH command path.
Isolated Python ignores `PYTHONPATH` and the per-user site directory.

The machine launching the run needs an OpenSSH client and a trusted SSH
configuration. Verify the destination host key independently, then configure
key-based authentication that can run without a prompt. For an alias called
`lab-box`, check the connection and release from the launching machine.

```bash
ssh -T -o BatchMode=yes -o StrictHostKeyChecking=yes lab-box python3 -I -m chemrefine --version
chemrefine --version
```

The runner enforces [OpenSSH's strict host-key checks](https://man.openbsd.org/ssh_config#StrictHostKeyChecking)
and disables agent, port and X11 forwarding. SSH must return clean standard
output, so send login messages to standard error. Keep the alias pointing at
the same machine and user. ChemRefine binds the saved profile to the review.
OpenSSH resolves that alias using your trusted configuration at connection time.

Only run [trusted workflows](../internals/security.md). Templates execute
under the remote account and can access its files. Never place keys in the
workflow. The worker needs a persistent, private home or state directory
and a host that permits detached jobs after logout. Use [Slurm](clusters.md)
on systems that require scheduler submission. This runner uses local
dispatch on the destination.

## Review and launch

In this example `desk` is the saved profile name. Create it in Compute or
run the following once after configuring the alias. Use `--kind cloud` for
an existing rented VM.

```bash
chemrefine compute add desk --kind ssh --host lab-box --cpus 4 --gpus 0
```

In **Compute → SSH runs**, choose the destination and a folder on the GUI host.
Click **Review transfer**, inspect the files and settings, then **Transfer and run**.
Return to **Show recent SSH runs** and **Check and collect** to retrieve results.

For the equivalent CLI commands, the source can be one
clean workflow containing `input.yaml`, its seed and `templates/`, or a
directory of independent workflow folders. Remove prior outputs and unrelated
files. The same input restrictions apply as for [cloud batches](cloud.md).

```bash
chemrefine remote plan ./study --profile desk
```

Review the files, byte count, normalizations and run ID. Planning stays
offline. Copy the returned single-use approval code into the launch command.

```bash
chemrefine remote launch ./study --profile desk --approve APPROVAL --wait
```

Omit `--wait` to return after submission. The remote supervisor runs numbered
folders sequentially and continues after an individual workflow fails.
The staged YAML requests local dispatch and narrows each workflow's CPU and
GPU ceilings. The destination applies its own process affinity and inherited
GPU allocation through `--compute here`. Existing source files remain unchanged.

## Inspect and recover

```bash
chemrefine remote status
chemrefine remote status RUN_ID
chemrefine remote recover RUN_ID
chemrefine remote wait RUN_ID --timeout 600
```

Both status commands read local records. Recovery contacts the original
profile once. Waiting repeats that check and collects completed results.
The timeout applies between checks. An SSH transfer already underway can
take longer. Stopping the wait leaves the remote job alone.

| State | What to do |
| --- | --- |
| `pending` or `running` | Use `wait` to follow the existing run and collect it. |
| `unknown` | Check host access, the remote installation and the original run directory. Use `recover` with the same ID. An absent acknowledgement cannot establish that the job never started. |
| `transfer_failed` | Check local disk space and the remote files. Retry `recover`. If you edited a previously collected copy, move it aside first. |
| `complete` or `failed` | Open the verified local tree under `results`. Review each numbered directory's `status`, `run.log` and `outputs/`. A `success` file records a zero process exit code. |

Both machines retain their copies under `$XDG_STATE_HOME/chemrefine/remote/`,
defaulting to `~/.local/state/chemrefine/remote/`. The client uses
`client/RUN_ID/` and the destination uses `worker/RUN_ID/work/`. The
`sources` list maps entries in order to `000000/`, `000001/` and so on.
Keep the remote copy until you have checked local results. Recovery never
resubmits. It verifies the original receipt, filenames, lengths and contents
before publishing a new results directory. The transfer accepts up to 100,000
regular files and 16 GiB per batch. Links and special files are refused.
Allow local space for both the transfer and the verified copy.

## Python

```python
from chemrefine import remote

review = remote.preview("desk", "./study")
print(review["files"], review["bytes"], review["normalizations"])
print(review["approval"])
```

After reviewing the plan, enter its code to approve submission.

```python
run = remote.launch("desk", "./study", input("Approval code: "))
report = remote.wait(run["run_id"], timeout=600)
print(report["state"], report["results"])
```

## Worker setup, progress and recovery

Choose the engine before installing. For the water example select **pyscf**
(CPU). **Core only** does not include PySCF. Setup verifies and reuses a matching
worker. A different engine selection may require a separate, site-managed
environment. The app never replaces a different installation or edits shell
startup files. The host needs Python 3.11–3.14, venv, ensurepip and enough free
space for the new files and temporary archives.

**Download here, install offline** lets a Mac, Windows or Linux desktop prepare
a Linux x86-64 worker with glibc 2.28 or later and CPython 3.11 or 3.12. The
desktop detects the remote interpreter and fetches the pinned wheels from
the PyPI file service. CPU PySCF needs 39 wheels (about 168 MiB) and Core
needs 28 (about 123 MiB). The desktop rechecks the SHA-256 digest of every
cached wheel, sends the files over SSH and checks the manifest and every
digest again on the host. This mode disables the package index, dependency
resolution and the pip cache on the host. An unsupported platform or a bad
digest stops setup. There is no automatic switch to an online installation.

**Download on host** runs the host's isolated pip with the bundled ChemRefine
wheel and the selected extra. It requires compatible binary packages on the
host's configured index. **Automatic** chooses offline for supported engine
selections on recognized Ganymede 2 aliases and online for other selections.
Read the source and host in the confirmation dialog.

The installation limit defaults to 60 minutes and accepts 1 to 180. It starts
after the upload is verified and covers environment creation, installation,
dependency checks and imports. The SSH transport allows another 15 minutes
for transfer and cleanup. The desktop download and platform probe happen
separately. Keep the desktop open. During longer operations the worker sends
a heartbeat every ten seconds. **Show latest worker setup** reconnects to the
current desktop session without restarting an installation.

**Installation log** shows the stages, elapsed time and status codes. The
desktop saves one private JSON file per attempt in its state directory under
`worker-setup/`. The worker saves the matching JSONL file in
`~/.local/share/chemrefine/worker-logs/`. These records exclude raw subprocess
output, hostnames, credentials, URLs and account names. They survive cleanup
of a newly created partial environment. If a response is lost, check the
original worker and logs before retrying. Never infer job submission from an
installer message. Worker setup does not submit work.

For example, on a Mac with the standalone application, a saved, trusted
cluster profile called `Ganymede2` and permission to install there:

```bash
app=/Applications/ChemRefine.app/Contents/MacOS/ChemRefine
"$app" --cli compute install-worker --profile Ganymede2 --extra pyscf \
    --offline --timeout-minutes 60 --confirm
"$app" --cli cluster check --profile Ganymede2
```

Review the returned version and partitions. The value in the partition
input may be a preset. **Reported by Slurm** shows the actual response.

## Desktop Slurm runs

With the desktop build **2.0.0.dev4-r3** or later, open **Compute → Remote
Slurm**. No Terminal window or external launcher is required. Use the build
number next to **Remote Slurm** to identify the desktop. A verified dev4
worker stays in place. An SSH client, a trusted host key, a noninteractive
login and any required VPN are still site prerequisites. The app uses the
existing SSH configuration and does not save passwords or private keys.

### Run the water reference

1. Select your saved **Remote Slurm** profile, or use **Set up Ganymede 2**
   to save the exact case-sensitive alias and resource limits. Choose
   **Check cluster & partitions**. The partition list comes from Slurm.
2. If the worker is missing, use **Set up worker** under **Execution
   targets**. Choose **pyscf** and **Download here, install offline** for the
   supported Linux CPU environment. Wait for worker verification.
3. Choose **Water reference**. You can also start from **Workflow library →
   Single-point energy → Open water test in Slurm**. The app prepares the
   verified geometry, energy calculation, selection and reporting stages
   in a private study folder. The reference uses the bundled CPU worker,
   four CPUs, no GPU, 8 GB and 15 minutes. Review the partition and account.
4. Select **Check & review job**. This action checks the normalized input
   files, partition, worker version and software, remote workspace and matching
   receipts. The water reference also checks the worker wheel and the versions
   of all the pinned dependencies. On G2 it checks the live queue and the
   preceding seven days of accounting for possible duplicate submissions.
   The available storage figure is a filesystem estimate. Check personal
   quotas separately when relevant. No calculation starts during review.
5. Inspect the review. A completed match is listed separately and requires
   acknowledgement for a new run. An active or unresolved match blocks
   submission. A reviewed allocation expires after 15 minutes and can be
   used only once. A host reservation also protects against a second desktop
   racing the first. If you intend to run the calculation, choose **Submit
   one job to Slurm** and confirm the allocation.

For your own study, select **Workflow folder → Browse…** or open the saved
workflow in Slurm from the Builder's Run panel. Choose a clean study or a
batch folder. Only saved files are considered. The reference energy comparison
applies exclusively to the matching normalized inputs.

### Monitor and retrieve

The desktop follows the submitted run while it remains open. **Pause
monitoring** stops checks and leaves the allocation alone. After a restart,
choose **Jobs & results**, select the existing receipt and choose **Check
and collect**. If an HTTP reply is lost, choose **Reconnect to last action**
in the same app session. Never start a second submission to recover results.
A missing scheduler row alone does not establish success.

On Ganymede 2 the app stages work under `~/scratch/.chemrefine-slurm`, using
the resolved scratch directory. It rejects inaccessible or unsafe storage
instead of falling back to home. It never changes the login environment.
Existing receipts from earlier versions keep their original locations and
can be inspected separately. A purged scratch directory may prevent remote
recovery, so keep a local copy.

Open a completed job to see its IDs, verified result location and hashes.
**Energy table & verification** displays up to 50 rows and the water tolerance
when applicable. For a batch choose a workflow by folder. Accounting is
matched to the original job number and unique name. If accounting is delayed,
choose **Refresh verification**.

- **Save report & CSV…** writes a new subfolder under a folder you choose.
- **Send two files** transfers just the JSON report and `steps.csv` to a
  separately selected, trusted SSH workstation with Python 3. The confirmation
  identifies the host and destination under `~/ChemRefine-reports/`. Both
  digests are checked before publication. Existing exports are preserved.
  The full verified output tree stays on the desktop. A sharing failure
  never requires resubmitting a calculation.

## A slow worker check

**Check cluster & partitions** is read-only. Remote Slurm allows 120 seconds
for the Python worker import inside a separate 180-second SSH request. These
limits are independent of the installation deadline. In the CLI response,
`worker_check_ms` measures only the import attempt and `worker_status` reports
`ok`, `missing`, `timeout`, `permission_denied`, `start_failed`, `import_failed` or
`version_mismatch`. A timeout does not establish that the worker is missing.
Verify the saved SSH alias and shared storage before considering a new setup.
The scheduler can report partitions even if the worker cannot start.
A run requires a matching worker and a visible partition.

## Remote Slurm over SSH

Use a **remote Slurm** profile for a scheduler-managed login host. The desktop
sends a verified input snapshot over OpenSSH. The login process submits a
single-node batch allocation to Slurm. Only the allocated process runs the
workflows. The ordinary SSH workstation route would run work directly on its host.

For [Ganymede 2 at UT Dallas](https://hpc.utdallas.edu/systems-resources/ganymede2/),
connect to the campus VPN when required and configure a trusted OpenSSH alias
such as `g2` for your NetID. Verify the fingerprint with the site and confirm
noninteractive key-based login. The [G2 user guide](https://utdallas-hpc-ganymede2-ug.readthedocs-hosted.com/en/latest/)
covers access, Slurm and shared storage.

1. Choose **Compute → Set up Ganymede 2** or **Remote Slurm via SSH**.
   Match the case of the SSH alias exactly. Check CPU/GPU limits, save the profile, then choose
   **Check cluster & partitions**. The check needs `python3`, `sinfo`,
   `sbatch`, `squeue` and `scancel` in the noninteractive login environment.
   It lists visible partitions. Visibility does not guarantee permission to submit.
2. Install a matching worker through the app, or supply a trusted absolute or
   home-relative Python path to a site-approved shared environment containing
   the same ChemRefine version and required engines. The default is
   `~/.local/share/chemrefine/workers/VERSION/bin/python`. Check the connection
   again. The login and compute nodes must share the worker environment and
   run storage. No environments are installed as part of review or submission.
3. Choose a clean workflow folder and a partition. Set the charge account
   only if required. A small CPU example uses `cpu-preempt`, four CPUs,
   zero GPUs, 8 GB and 15 minutes. Use `gpu-preempt` with a positive GPU count
   for GPU work, or use your group's own authorized partition. Preemptible
   jobs may stop early. This route requests `--no-requeue` to avoid automatic
   reruns of workflows that might have external effects.
4. Review the exact input files and allocation. Approve only trusted templates.
   One Slurm job covers the entire batch. Each numbered workflow uses local
   dispatch **inside** that allocation, with narrowed limits, and workflows run
   sequentially. Use `dispatch: auto` or `local` in the source. For a separate
   Slurm job per calculation, use [native cluster dispatch](clusters.md) instead.
5. Keep the ChemRefine run ID and Slurm job number. After reconnecting, poll
   the same run to collect the verified result tree. Cancellation checks the
   original profile, unique job name, ownership and live scheduler ID.
   `cancelling` is a request, not a confirmed stop. If `sacct` is unavailable
   or the job disappears without a receipt, inspect the scheduler history before
   considering any new submission. For a CLI job using default storage, the worker directory is
   `~/.local/state/chemrefine/remote/cluster-worker/RUN_ID`, including
   `scheduler-JOB_ID.log`. An absolute `XDG_STATE_HOME` replaces `~/.local/state`.

The equivalent CLI uses a separate approval and never requires pasting credentials.

```bash
chemrefine compute add lab-g2 --kind cluster --host g2 --cpus 4 --gpus 0
chemrefine cluster check --profile lab-g2
chemrefine cluster plan ./water --profile lab-g2 --partition cpu-preempt
chemrefine cluster launch ./water --profile lab-g2 --partition cpu-preempt --approve APPROVAL
chemrefine cluster status
chemrefine cluster recover RUN_ID
```

Use the same `--cpus`, `--gpus`, `--memory-gb`, `--minutes`, `--account` and
`--python` options on plan and launch if overriding defaults. To request a
stop, use `chemrefine cluster cancel RUN_ID --confirm`. Reconnecting or cancelling
never submits another job. If interrupted before a verified completion snapshot,
the remote work directory remains available for manual inspection.
