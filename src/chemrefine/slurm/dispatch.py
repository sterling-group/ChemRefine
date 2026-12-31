"""Run the scripts: sbatch, squeue, and the local-process fallback.

The other half of :mod:`chemrefine.slurm` — :mod:`chemrefine.slurm.script` writes the
bash, this runs it. Everything here shells out to a real binary or to the OS, which is
why the tests patch ``subprocess.run`` rather than standing up a cluster.

It also owns the **local dispatch** path, which is what lets the same pipeline run on a
laptop: with no ``sbatch``, scripts are launched as background processes under the same
core budget a SLURM run would get, and :data:`_LOCAL_PROCS` tracks them so none is
orphaned when the interpreter exits.
"""

from __future__ import annotations

import atexit
import contextlib
import functools
import getpass
import itertools
import json
import logging
import os
import re
import secrets
import shutil
import signal
import socket
import subprocess
import time
from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from chemrefine import ids, io, job_log
from chemrefine.errors import CacheError, ConfigError, JobSubmissionError
from chemrefine.hardware_access import worker_environment
from chemrefine.slurm.script import array_fallback_log, sbatch_literal
from chemrefine.throttle import GpuBudget, StallDeadline

logger = logging.getLogger(__name__)


@functools.lru_cache(maxsize=1)
def current_user() -> str:
    """This account's name, resolved once: for ``squeue -u``, and the GUI's personal port.

    Resolved lazily, not at import: ``getpass.getuser()`` raises in
    passwd-less environments (containers running under an arbitrary UID),
    and an import-time call would make the whole package unimportable
    there. The numeric UID is an equally valid ``squeue -u`` argument.
    """
    try:
        return getpass.getuser()
    except (KeyError, OSError):
        return str(os.getuid())


_PARSABLE_ID_RE = re.compile(r"^(\d+)(?:;.*)?$")
"""One line of ``sbatch --parsable`` output: the job id alone, or ``id;cluster`` on a
federation."""

_SUBMITTED_LINE_RE = re.compile(r"Submitted batch job (\d+)")
"""sbatch's human-facing line — the fallback for a site wrapper that swallows
``--parsable``."""


def _parse_job_id(stdout: str) -> str:
    """The job id in sbatch's output — anchored, never "the first integer anywhere".

    Both submitters pass ``--parsable``, so the id is normally a line of its own. The scan
    is per line rather than one search over the whole output because site wrappers prepend
    banners, and an unanchored search would take the first number in one: a "90% of quota
    used" warning would become job 90, the throttler would poll a job that does not exist,
    ``squeue`` would report it absent, and the whole batch would be ledgered
    ``MISSING_OUTPUT`` while the real jobs run. The human ``Submitted batch job N`` line
    stays as an explicit fallback for a wrapper that swallows the flag entirely.
    """
    for line in stdout.splitlines():
        if m := _PARSABLE_ID_RE.match(line.strip()):
            return m.group(1)
    if m := _SUBMITTED_LINE_RE.search(stdout):
        return m.group(1)
    raise JobSubmissionError(f"could not parse job ID from sbatch output: {stdout!r}")


_LOCAL_JOB_PREFIX = "local-"
"""Synthetic job-ID prefix used by :func:`_submit_local`.

:func:`poll_jobs` polls the matching background process for any ID
starting with this prefix.
"""
_LOCAL_JOB_COUNTER = itertools.count(1)

_LOCAL_TERMINATE_GRACE_SECONDS = 5.0
"""How long a local job gets to exit on SIGTERM before :func:`terminate_local_jobs`
escalates to SIGKILL."""

_LOCAL_PROCS: dict[str, tuple[subprocess.Popen[bytes], TextIO, TextIO]] = {}
"""Background local jobs, keyed by ``local-N`` id → ``(proc, out_fh, err_fh)``.

:func:`_submit_local` launches each script with :class:`subprocess.Popen` and
records it here; :func:`poll_jobs` polls the process, closes its log handles,
and drops the entry on completion. Running local jobs in the background (rather
than blocking) is what lets a laptop run the same throttled parallelism a SLURM
run gets — many scripts run at once under the PAL budget instead of one-at-a-time.

**Module-level on purpose, and this is where that decision is recorded.** Module-global
state should have an owner, and this module is it: the registry models a process-wide fact
(the child processes *this interpreter* started), and the :func:`atexit`-registered sweep
that stops them orphaning cores is a process-wide hook. Hanging it off
:class:`~chemrefine.throttle.Throttler` would not remove the global, only move it to a
registry of live throttlers for ``atexit`` to walk, while coupling a core-budget
abstraction to subprocess handle lifecycles. The scope of the state and the scope of its
owner already agree.
"""


def sbatch_available(*, sbatch_cmd: str = "sbatch") -> bool:
    """Return True when ``sbatch`` is on ``PATH``.

    The raw PATH probe that :func:`dispatch_locally` — the actual SLURM-vs-local
    decision — builds on.
    """
    return shutil.which(sbatch_cmd) is not None


def dispatch_locally(dispatch: str = "auto", *, sbatch_cmd: str = "sbatch") -> bool:
    """Resolve SLURM-vs-local for this run — the single source of truth.

    ``local`` always uses the background bash runner (even when an ``sbatch``
    binary is on PATH); ``slurm`` requires ``sbatch`` and raises
    :class:`~chemrefine.errors.ConfigError` when it is missing — never silently
    local; ``auto`` picks ``sbatch`` when available, the local runner when not.
    """
    if dispatch == "local":
        return True
    available = sbatch_available(sbatch_cmd=sbatch_cmd)
    if dispatch == "slurm" and not available:
        raise ConfigError(
            "`dispatch: slurm` is set but `sbatch` is not on PATH; "
            "use `dispatch: auto`/`local` or run on a SLURM host"
        )
    return not available


# ---------------------------------------------------------------------------
# GPU budget + device-aware header selection
# ---------------------------------------------------------------------------

_UNLIMITED_GPUS = 1_000_000
"""Effectively-unlimited GPU budget used under SLURM, where the scheduler — not
chemrefine — places GPUs (one ``--gres=gpu`` allocation per job)."""


CUDA_HEADER = "cuda.slurm.header"
"""The SLURM header a step that asks for a GPU takes unless it names its own: the one that
requests a GPU node (``--gres=gpu``)."""


def header_name_for_step(override: str | None, *, gpus: int, default: str) -> str:
    """The SLURM header one step's job uses — the one rule, for the run and the validator.

    A per-step ``slurm_template`` wins; otherwise a step that asks for a GPU takes
    :data:`CUDA_HEADER` so the job lands on a GPU node, and everything else takes the
    workflow's ``default``. Values rather than a context: the scheduler holds a
    :class:`~chemrefine.state.StepContext` and asks the engine for ``gpus``, the validator
    holds a config and reads the demand leniently, and the scaffold plans a header from
    the same answer — one rule for the three, so none can dispatch to a header another
    did not plan.
    """
    if override:
        return override
    if gpus > 0:
        return CUDA_HEADER
    return default


def _index_tokens(count: int) -> tuple[str, ...]:
    """``("0", "1", …)`` — the device tokens of a host addressed by plain index."""
    return tuple(str(i) for i in range(count))


def _inherited_devices() -> tuple[str, ...] | None:
    """The device tokens ``CUDA_VISIBLE_DEVICES`` grants this process, or ``None`` if unset.

    Deliberately **not** cached, unlike :func:`_detected_devices`: that probes the host,
    which cannot change under a running process, while this reads an allocation the caller
    controls and a test can vary.

    Tokens are kept verbatim — the variable takes indices, GPU UUIDs (``GPU-8a2f…``) and MIG
    handles interchangeably, and a MIG instance can be named no other way. An empty value is
    a real answer (no devices at all), which is why "unset" is ``None`` rather than an empty
    tuple.
    """
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None:
        return None
    return tuple(token for token in (part.strip() for part in raw.split(",")) if token)


@functools.lru_cache(maxsize=1)
def _detected_devices() -> tuple[str, ...]:
    """Best-effort device tokens for the local host, via ``nvidia-smi -L``.

    Counts MIG instances when the card is MIG-partitioned (each is its own CUDA
    device) and whole cards otherwise. Falls back to one device when ``nvidia-smi`` is
    absent or errors — a single-device budget serialises GPU jobs, and the
    engine's availability guard reports a genuinely missing GPU separately.

    The tokens are plain indices, which is what an unpartitioned host's
    ``CUDA_VISIBLE_DEVICES`` takes. A MIG instance can only be selected by its handle, so on
    a MIG host set ``CUDA_VISIBLE_DEVICES`` (SLURM does) and :func:`_inherited_devices`
    supplies the real names instead — extracting MIG UUIDs from ``nvidia-smi -L`` would be a
    genuine improvement and is deliberately out of scope here; this hands out indices.

    Cached for the life of the process, like :func:`current_user` above: the device set
    is a property of the host, and this is asked once per batch — per step *and* per retry
    batch — so an uncached probe forks ``nvidia-smi`` throughout a run to re-learn a
    constant. Tests that vary it call ``_detected_devices.cache_clear()``.
    """
    try:
        # Resolved via PATH on purpose: nvidia-smi lives in different places per driver
        # packaging, so a hardcoded path would be more brittle, not less.
        result = subprocess.run(
            ["nvidia-smi", "-L"],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return _index_tokens(1)
    lines = [ln.strip() for ln in result.stdout.splitlines() if ln.strip()]
    mig = [ln for ln in lines if ln.startswith("MIG")]
    gpus = [ln for ln in lines if ln.startswith("GPU")]
    return _index_tokens(max(1, len(mig) or len(gpus)))


def resolve_gpu_budget(configured: int | None, *, local: bool) -> GpuBudget:
    """Resolve the concurrent-GPU budget, and the devices it may hand out.

    **Unlimited under SLURM** and with no device list: the scheduler arbitrates GPUs via
    ``--gres`` and pins each job itself, so chemrefine must not second-guess it. An explicit
    ``Config.max_gpus`` still caps the count there, for a user who wants one.

    Locally the devices come from an inherited ``CUDA_VISIBLE_DEVICES`` when there is one,
    and from the ``nvidia-smi`` probe otherwise. The distinction is between an *allocation*
    and a *guess*, and it decides what ``max_gpus`` is allowed to do:

    * No inherited variable — the probe is a guess about the host, so an explicit
      ``max_gpus`` overrides it outright. That is what the knob is for where ``nvidia-smi``
      is absent or wrong.
    * An inherited variable — this run owns those devices and no others. ``max_gpus`` may
      narrow the allocation and must **not** widen it: the throttler pins one job per token
      and :func:`_submit_local` merges its value *over* the inherited one, so a token this
      run was never granted would reach the job with nothing downstream to catch it.

    Takes the resolved ``local`` rather than the raw ``dispatch`` mode: every caller has
    already asked :func:`dispatch_locally` — it is what decides the whole submission path —
    so re-deriving it here would be a second ``PATH`` probe for an answer already in hand,
    and one more place that could disagree with the path actually taken.
    """
    if not local:
        return GpuBudget(count=_UNLIMITED_GPUS if configured is None else configured)
    granted = _inherited_devices()
    if granted is None:
        devices = _detected_devices() if configured is None else _index_tokens(configured)
        return GpuBudget(count=len(devices), devices=devices)
    if configured is not None and configured > len(granted):
        logger.warning(
            "max_gpus=%d exceeds the %d device(s) in CUDA_VISIBLE_DEVICES (%s); using those",
            configured,
            len(granted),
            ",".join(granted),
        )
    devices = granted if configured is None else granted[:configured]
    return GpuBudget(count=len(devices), devices=devices)


# ---------------------------------------------------------------------------
# sbatch / squeue
# ---------------------------------------------------------------------------


def _submit_local(script_path: str | Path, *, env: dict[str, str] | None = None) -> str:
    """Launch a generated SLURM script via ``bash`` in the background; return a ``local-N`` id.

    The script's ``#SBATCH`` directives are no-ops to bash, so the
    ``--output`` / ``--error`` redirection SLURM normally provides
    doesn't fire. We redirect both streams to the same ``script.runlog``
    / ``script.err`` paths the SBATCH directives point at, so users see
    the same on-disk artifacts in local mode as they do under SLURM.

    Unlike a foreground run this returns immediately — the throttler
    polls :func:`finished_jobs` to reap it — so several local jobs run
    concurrently under the PAL budget. A non-zero exit is **not** raised
    here: a job that failed leaves an output that fails its parse (the same
    path SLURM failures take), which lands in the ``on_failure`` ledger, and
    the status itself is logged when the job is reaped. A job whose output
    arrived whole and whose status says only that another result did not
    come home (:data:`chemrefine.job_log.COPY_BACK_FAILED`) is reported by
    that log line alone.

    ``start_new_session=True`` gives the job a process group of its own, which is what
    makes it *stoppable*: the thing that has to die is the calculation, and that is a
    grandchild — ``bash`` runs it as a foreground child. Without a group of its own the
    job sits in the driver's, and :func:`terminate_local_jobs` can only reach the shell.
    See there for what that cost.
    """
    script_path = Path(script_path)
    # Both handles enter a stack that closes them if *anything* below fails — the second
    # open as much as the submission. Opened bare, a failure on the second one would leave
    # the first with no owner at all: CPython's refcount would close it on the way out, but
    # only after a ``ResourceWarning``.
    # ``pop_all`` hands them over on success, where ``_LOCAL_PROCS`` owns them until
    # :func:`_local_is_finished` or :func:`terminate_local_jobs` closes them.
    runlog, errlog = _logs(script_path)
    with contextlib.ExitStack() as stack:
        with io.tree_write(runlog):
            out_handle = stack.enter_context(runlog.open("w", encoding="utf-8"))
        with io.tree_write(errlog):
            err_handle = stack.enter_context(errlog.open("w", encoding="utf-8"))
        # `bash` from PATH is the point — this is the no-SLURM fallback — and
        # script_path is a script this process generated moments ago.
        proc = subprocess.Popen(  # noqa: S603
            ["bash", str(script_path)],  # noqa: S607
            stdout=out_handle,
            stderr=err_handle,
            env=worker_environment(env),
            start_new_session=True,
        )
        stack.pop_all()
    job_id = f"{_LOCAL_JOB_PREFIX}{next(_LOCAL_JOB_COUNTER)}"
    _LOCAL_PROCS[job_id] = (proc, out_handle, err_handle)
    logger.info("launched %s locally as job %s (pid %s)", script_path, job_id, proc.pid)
    return job_id


def _local_is_finished(job_id: str) -> bool:
    """Poll a background local job; close its log handles and reap it when done."""
    entry = _LOCAL_PROCS.get(job_id)
    if entry is None:
        return True  # never registered here, or already reaped
    proc, out_handle, err_handle = entry
    if proc.poll() is None:
        return False
    out_handle.close()
    err_handle.close()
    _LOCAL_PROCS.pop(job_id, None)
    if proc.returncode != 0:
        logger.warning("local job %s exited %d (see %s)", job_id, proc.returncode, out_handle.name)
    return True


def terminate_local_jobs(job_ids: Collection[str] | None = None) -> None:
    """Kill and reap background local jobs, closing their log handles.

    Called from the scheduler's unwind so an abnormal exit — a throttle timeout,
    a mid-batch submission failure, Ctrl-C — doesn't orphan the ``bash`` children this
    interpreter launched. Left running they keep burning the cores the user's next
    attempt needs, and their ``.runlog`` / ``.err`` handles stay open.

    ``job_ids`` limits the sweep to one batch; ``None`` — no argument at all — means *every*
    registered local job, which is what the interpreter-exit hook wants. Already-finished
    jobs are simply absent from the registry, so this is safe to call unconditionally.

    **An empty collection means empty, not "everything".** The scheduler's unwind passes its
    live job ids, and an unwind with nothing in flight passes an empty collection;
    overloading falsiness would make that unwind mean "kill every local job this process
    started", which is the opposite of the caller's intent and would reach another batch's
    jobs the moment anything ran two.

    **The signal goes to the process group, not to ``bash``.** What has to stop is the
    calculation, and that is a grandchild — the shell runs it as a foreground child and
    then waits. ``proc.terminate()`` reaches only the shell, which defers its ``TERM``
    trap until that child returns, so the grace period expires, the shell is SIGKILLed,
    and the calculation goes on running, reparented to init — silently, because the EXIT
    trap never fires either: no copy-back, no scratch teardown, no runlog footer, while an
    output redirected straight to ``$OUTPUT_DIR`` still parses. Signalling the
    group reaches both, which is why :func:`_submit_local` gives each job a session of its
    own.

    ``ProcessLookupError`` is suppressed because the group can drain between the poll and
    the signal; ``PermissionError`` because a job that re-execs under another uid is the
    scheduler's business, not ours, and neither is a reason to abandon the rest of the sweep.
    """
    targets = list(_LOCAL_PROCS) if job_ids is None else list(job_ids)
    for job_id in targets:
        entry = _LOCAL_PROCS.pop(job_id, None)
        if entry is None:
            continue
        proc, out_handle, err_handle = entry
        if proc.poll() is None:
            logger.warning("terminating local job %s (pgid %s)", job_id, proc.pid)
            _signal_group(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=_LOCAL_TERMINATE_GRACE_SECONDS)
            except subprocess.TimeoutExpired:
                _signal_group(proc.pid, signal.SIGKILL)
                proc.wait()
        out_handle.close()
        err_handle.close()


def _signal_group(pgid: int, sig: signal.Signals) -> None:
    """Signal a local job's whole process group, tolerating one that has already gone.

    ``pgid`` is the leader's pid: :func:`_submit_local` starts each job in a new session,
    so the two are the same number.
    """
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, sig)


atexit.register(terminate_local_jobs)


# ---------------------------------------------------------------------------
# Job leases — what a driver has in flight, persisted for the resume fence
# ---------------------------------------------------------------------------

ACTIVE_JOBS_NAME = "active_jobs.json"
"""Filename of the per-directory lease ledger, under a step's ``_cache/``.

The run lock proves at most one *driver* per tree, but a driver's release does not
outlive its jobs: a SIGTERM unwind deliberately leaves SLURM jobs running, and a SIGKILL
leaves the local ones too (they run in sessions of their own). A prompt ``resume`` then
passes the lock, sees a matching manifest, and archives directories the old jobs' exit
traps are still copying into — the very overlap the lock exists to prevent, reopened
through its own release. The lease is the record that closes it: a batch that will ask the
scheduler for jobs writes the tag their names carry before it asks for the first
(:func:`lease_batch`), each submission rewrites the ledger as that tag and the jobs then in
flight, a cleanly drained batch releases its own, and
:func:`chemrefine.pipeline.require_no_live_jobs` refuses a new driver while any recorded
job is still alive.

Written beside the manifest under ``_cache/`` but owned *here*, not by
:mod:`chemrefine.cache`: the engines' scheduler records leases at submission time, and
the engine subsystem must not import the cache (the boundary
:meth:`chemrefine.cache.StepKey.of` documents) — submission mechanics are this module's
domain, exactly as the local-process registry above is."""


_BATCH_TAG_PREFIX = "cr"
"""What a batch's tag starts with (:func:`lease_batch`).

A scheduler's job id is digits and a local one starts ``local-``, so a lease's ``id`` says
which of the three it is, and :func:`poll_jobs` asks the queue for a tag by job name."""


def pid_namespace() -> str | None:
    """The PID namespace this process runs in, as the kernel names it; ``None`` where it does not.

    ``pid:[4026531836]`` on Linux, the link ``/proc/self/ns/pid``. A pid names a process
    only inside its namespace: two containers on one host each have a pid 1, and a process
    of the one does not exist under its number in the other. A record that names a process
    by host and pid alone therefore cannot be probed from another namespace on that host,
    and this is what such a record carries to say where its pid was read — the run lock's,
    and a local job's lease. ``None`` on a system that does not expose it (no ``/proc``): a
    record made there carries no namespace and is read as one made before there was any.
    """
    try:
        return str(Path("/proc/self/ns/pid").readlink())
    except OSError:
        return None


@dataclass(frozen=True)
class JobLease:
    """One thing a driver had in flight when the lease was last written.

    A local job, by its ``local-N`` id and ``pid``, its session leader (probe-able with
    ``os.kill(pid, 0)`` on ``host``, from inside ``namespace``). A scheduler job, by the id
    the scheduler returned. Or a batch of scheduler jobs, by the tag every one of their
    names carries (:func:`lease_batch`), which names a job the scheduler holds whether or
    not its id ever reached the driver. ``pid`` is ``None`` for the last two, whose
    liveness is the queue's to answer.
    """

    id: str
    host: str
    pid: int | None = None
    namespace: str | None = None
    """The PID namespace ``pid`` was read in (:func:`pid_namespace`); ``None`` where the
    kernel names none, and for a record written before leases carried one."""

    @property
    def local(self) -> bool:
        """Whether this is a background local job rather than something the scheduler holds."""
        return self.id.startswith(_LOCAL_JOB_PREFIX)


def lease_path(step_dir: Path) -> Path:
    """Where ``step_dir``'s lease ledger lives."""
    return ids.cache_dir(step_dir) / ACTIVE_JOBS_NAME


def load_leases(step_dir: Path) -> list[JobLease]:
    """The leases recorded under ``step_dir`` (``[]`` when none were).

    A present-but-unreadable ledger is a :class:`~chemrefine.errors.CacheError` like
    every other corrupt ``_cache/`` file — the fence cannot prove such jobs dead, and
    silently reading "no leases" would wave a new driver into the overlap the record
    exists to prevent. The message names the deletion escape, like the lock's.

    "None were" is the read's own ``FileNotFoundError`` and nothing else: asked of
    ``Path.is_file`` first, a ``_cache/`` this account cannot search is a traceback on one
    Python and an empty ledger on the next. A pid is read back as the integer it was
    written as, the way the run lock's record is read, and one that will not be is the same
    corrupt file.
    """
    path = lease_path(step_dir)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return [
            JobLease(
                str(r["id"]),
                str(r["host"]),
                _recorded_pid(r.get("pid")),
                _recorded_namespace(r.get("pidns")),
            )
            for r in raw
        ]
    except FileNotFoundError:
        return []
    except OSError as e:
        # Present and not readable: a ledger another account's driver wrote, or one under a
        # directory this account cannot search. Nothing says it is damaged.
        raise CacheError(
            f"unreadable job lease at {path}: {e.strerror or e} — restore read access, or "
            f"delete it if the run that wrote it is known dead"
        ) from e
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        raise CacheError(
            f"corrupt job lease at {path}: {e!r} — delete it if the run that wrote it is known dead"
        ) from e


def _recorded_pid(value: object) -> int | None:
    """A lease's pid as it was written: an integer, or ``None`` for a scheduler's job.

    Anything else is a damaged record. Coerced, ``true`` and ``1.5`` would both be probed as
    pid 1, and a pid with a fraction as some other process's.
    """
    if value is None or type(value) is int:
        return value
    raise TypeError(f"pid {value!r} is no integer")


def _recorded_namespace(value: object) -> str | None:
    """A lease's PID namespace as it was written: the kernel's name for it, or ``None``."""
    if value is None or type(value) is str:
        return value
    raise TypeError(f"pidns {value!r} is no namespace name")


def _write_leases(path: Path, leases: list[JobLease]) -> None:
    """The ledger, replaced whole (:func:`chemrefine.io.write_tree_file`) in a plain file's mode.

    The resume fence reads it from whichever account next drives the tree, which the docs
    direct to inspect it, so it gets the mode a plain write would give, not a private one.
    """
    rows = [
        {"id": j.id, "host": j.host, "pid": j.pid}
        | ({} if j.namespace is None else {"pidns": j.namespace})
        for j in leases
    ]
    io.write_tree_file(path, json.dumps(rows), atomic=True)


def lease_batch(step_dir: Path) -> str:
    """Put a batch on record before it asks the scheduler for a job; return its tag.

    A scheduler job exists from the moment the scheduler accepts it, and its id reaches the
    ledger only if the answer reaches the driver and the driver lives to write it: a driver
    killed in between, a SIGTERM while ``sbatch`` waits, an ``sbatch`` that fails or times
    out after the scheduler took the job, or an answer that holds no id each leave a job no
    id names. So the record cannot wait for the answer. The tag is this driver's own name
    for the batch, written here before the first job is asked for and submitted as the tail
    of every job's name (:func:`submit`, :func:`submit_array`), so the queue answers for the
    batch's jobs by a name the ledger already holds (:func:`poll_jobs`).

    The queue answers for a job it lists. A submission still on its way — the ``sbatch`` a
    killed driver left waiting on a slow controller — has no job to list yet, and a run that
    asks in that moment reads the tag as drained.

    Forty random bits, so no two batches an account has in the queue share one: a job
    listed under a tag is a job of the batch whose ledger holds it.
    """
    batch = f"{_BATCH_TAG_PREFIX}{secrets.token_hex(5)}"
    record_leases(step_dir, (), batch=batch)
    return batch


def record_leases(step_dir: Path, job_ids: Iterable[str], *, batch: str | None) -> None:
    """Write ``step_dir``'s ledger as ``batch`` and exactly ``job_ids``, before anyone waits.

    Written at each submission, so the record survives the one thing it exists for — a
    driver that dies without unwinding — and holds what that driver had running, not every
    job its batch ever submitted: a job that finished has left the set the caller passes,
    so the ledger stays bounded by the batch's concurrency, and the fence probes only what
    could still be alive. A local job carries its session leader's pid (the process
    :func:`terminate_local_jobs` signals) and the PID namespace that number belongs to
    (:func:`pid_namespace`); a scheduler id carries neither.

    ``batch`` is the tag :func:`lease_batch` returned, ``None`` for a batch that asks the
    scheduler for nothing. It stays on every write: the ids beside it are what the driver
    knows by then, and the tag is what names a job it does not. So a write the output tree
    refuses once the scheduler has accepted a job leaves that job on record all the same,
    and the refusal goes on as it came; a local job is in the set the caller's unwind
    terminates.
    """
    host = socket.gethostname()
    namespace = pid_namespace()
    leases = [JobLease(batch, host)] if batch is not None else []
    leases += [
        JobLease(j, host, _LOCAL_PROCS[j][0].pid, namespace)
        if j in _LOCAL_PROCS
        else JobLease(j, host)
        for j in job_ids
    ]
    _write_leases(lease_path(step_dir), leases)


def release_leases(step_dir: Path, *, keep_slurm: bool = False) -> None:
    """Drop ``step_dir``'s leases — all of them, or everything but the scheduler's.

    A cleanly drained batch releases everything. Two callers keep the scheduler's entries,
    a batch's tag and the ids beside it: an unwinding batch — :func:`terminate_local_jobs`
    has just killed the local jobs, but the scheduler's jobs run on by design, and their
    leases are what the resume fence reads once the lock is gone — and that fence itself on
    a host with no ``squeue``, where the local leases are proven dead and the scheduler's
    cannot be asked.

    A release that keeps every lease writes nothing, so an unwind under SLURM dispatch,
    whose leases are all kept, touches no file on the full or read-only disk it may be
    stopping for.
    """
    path = lease_path(step_dir)
    if keep_slurm:
        leases = load_leases(step_dir)
        kept = [j for j in leases if not j.local]
        if len(kept) == len(leases):
            return
        if kept:
            _write_leases(path, kept)
            return
    io.remove_tree_file(path)


def scheduler_reachable() -> bool:
    """Whether this host can ask the queue about a SLURM id at all (``squeue`` on PATH).

    The fence's discriminator between "verify" and "cannot verify here": a laptop
    holding a copied tree has no scheduler, and refusing forever over ids only the
    cluster could answer would fence the copy harder than the original.
    """
    return shutil.which("squeue") is not None


def _name_tail(batch: str) -> str:
    """How the name of every job of ``batch`` ends: what :func:`_named` writes and
    :func:`poll_jobs` reads back from the queue."""
    return f".{batch}"


def _named(script_path: str | Path, batch: str | None) -> list[str]:
    """The ``sbatch`` option that names a job under its batch's tag: ``<script stem>.<tag>``.

    On the command line, which ``sbatch`` reads ahead of its environment and of the
    script's own ``#SBATCH --job-name``, so the name the scheduler holds is this one
    whatever either says. The script's stem comes first, so a listing that shows a name's
    head still shows which structure the job computes. ``None`` — a job outside any batch,
    which only the script's own directive names — adds nothing.
    """
    if batch is None:
        return []
    return [f"--job-name={Path(script_path).stem}{_name_tail(batch)}"]


def _logs(script_path: Path) -> tuple[Path, Path]:
    """The two files a job's output and error go to: its runlog and its ``.err``.

    Named by its script, the same stem beside it, for a local job and a scheduled one alike:
    :func:`_submit_local` opens them itself, and :func:`submit` names them to ``sbatch``.
    """
    return job_log.runlog_path(script_path.parent, script_path.stem), script_path.with_suffix(
        ".err"
    )


def _logged(output: str, error: str) -> list[str]:
    """The ``sbatch`` options that say where a job's output and its error go.

    On the command line for the reason the name is (:func:`_named`). ``sbatch`` reads
    ``SBATCH_OUTPUT`` and ``SBATCH_ERROR`` ahead of a script's own directives. With the
    first exported in the driver's shell and only a directive against it, the runlog is
    written wherever the environment says: the step finds no account of its jobs, and a job
    that finished is taken for one that did not. With the second, a failure's reason loses
    the job's stderr. The script keeps its directives, which are what a submission by hand
    reads. Both values are filename patterns here as they are there
    (:func:`~chemrefine.slurm.script.sbatch_literal`).
    """
    return [f"--output={output}", f"--error={error}"]


def submit(
    script_path: str | Path,
    *,
    batch: str | None = None,
    sbatch_cmd: str = "sbatch",
    env: dict[str, str] | None = None,
    dispatch: str = "auto",
) -> str:
    """Submit a SLURM script and return the assigned job ID.

    Falls back to running the generated script directly via ``bash``
    when :func:`dispatch_locally` says so (``dispatch: local``, or
    ``auto`` with no ``sbatch_cmd`` on ``PATH``), so a user can run
    ChemRefine on a laptop without SLURM the same way it runs on an
    HPC node. The local fallback launches the script in the background
    and returns a synthetic ``"local-N"`` job ID; :func:`poll_jobs`
    polls (and reaps) the process.

    Raises :class:`~chemrefine.errors.JobSubmissionError` if ``sbatch``
    exits non-zero or its output lacks a numeric job ID. The local
    fallback launches in the background and never raises on a non-zero
    exit — that surfaces through output parsing instead.

    ``env`` (e.g. ``{"CUDA_VISIBLE_DEVICES": "1"}``) is applied only on the
    local fallback; under SLURM the scheduler sets the per-job GPU environment.
    ``batch`` is the tag the job's batch is on record under (:func:`lease_batch`), and
    reaches ``sbatch`` only: a local job is leased by its pid. The job's two logs are named
    to ``sbatch`` on the command line as well (:func:`_logged`).
    """
    if dispatch_locally(dispatch, sbatch_cmd=sbatch_cmd):
        return _submit_local(script_path, env=env)
    runlog, errlog = _logs(Path(script_path))
    try:
        # No shell. `sbatch_cmd` is the scheduler binary the caller named (a config value
        # held to `reject_shell_unsafe`, defaulting to the literal below), and the script is
        # one this process generated moments ago — passed as argv, never interpolated.
        result = subprocess.run(  # noqa: S603
            [
                sbatch_cmd,
                "--parsable",
                *_named(script_path, batch),
                *_logged(sbatch_literal(runlog), sbatch_literal(errlog)),
                str(script_path),
            ],
            env=worker_environment(),
            capture_output=True,
            text=True,
            check=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        detail = (getattr(e, "stderr", None) or "").strip()  # FileNotFoundError has no stderr
        raise JobSubmissionError(
            f"sbatch failed for {script_path}: {e}"
            + (f"\nsbatch said: {detail}" if detail else "")
            + "\n(to run without SLURM set `dispatch: local` in the YAML)"
        ) from e
    job_id = _parse_job_id(result.stdout)
    logger.info("submitted %s as job %s", script_path, job_id)
    return job_id


@dataclass(frozen=True)
class QueueState:
    """One poll of the scheduler: which ids are gone, and what is still queued for the rest.

    Two facts from one query, because they come from one query — splitting them into
    ``finished_jobs`` plus a second "how much is left" call would double the ``squeue`` rate
    of every polling loop to learn two things about the same output.

    ``rows`` is what makes an *array's* progress visible. A parent id stays in
    :attr:`finished`'s complement until its very last task exits, so a caller watching ids
    alone sees a 1000-task array as one motionless job for hours; the rows underneath it
    (``12345_7`` running, ``12345_[9-999]`` pending) change every time a task starts or ends.
    A caller compares them between polls — *changed* means the scheduler is doing something.
    Deliberately not a count: tasks starting split a pending range into more rows and tasks
    finishing remove them, so the number moves in both directions while the set moves
    whenever anything happens.
    """

    finished: frozenset[str]
    """The polled ids with nothing left in the queue (local jobs: the process has exited)."""

    rows: frozenset[str] | None
    """Scheduler rows still queued for the polled ids — array tasks individually.

    ``None`` when the poll never reached the scheduler. That is a third state, not the same
    as an empty set: no rows says the queue drained, ``None`` says nothing was learned.
    Reporting the polled *ids* back as though they were rows would collapse the two, and the
    fabricated set differs from the real task rows every time — so a ``squeue`` alternating
    between working and failing would read as a queue moving on every single poll, and the
    stall bound behind :attr:`~chemrefine.config.Config.job_timeout_seconds` would never
    fire."""


def poll_jobs(
    job_ids: Collection[str], *, squeue_cmd: str = "squeue", every_account: bool = False
) -> QueueState:
    """Poll the whole batch's state in **one** ``squeue``.

    The whole set is answered by a single scheduler query. Asking per job means a step
    with N concurrent jobs runs N ``squeue`` subprocesses every poll interval: at
    ``max_cores: 512`` with ``pal: 1`` that is ~50 invocations a second against the
    controller, sustained for the length of the step. Sites rate-limit or ban for exactly
    that, and it is pure waste — one full job list fetched N times to answer N questions
    about it.

    ``"local-N"`` ids are polled via their background process
    (:func:`_local_is_finished`, which also reaps them, so each is polled exactly once
    per call); real SLURM ids are matched against the queue. An array's
    parent id matches its task rows by prefix — ``squeue`` prints running tasks as
    ``12345_0`` and pending ones as ``12345_[5-999]``, never the bare parent id.

    The queue asked is this account's, unless ``every_account``. A batch polls for the jobs
    it submitted, which are this account's, and the filter holds each answer to them on a
    queue of many thousands. The resume fence asks for what a ledger records, and the
    account that submitted those jobs need not be the one asking — a tree two people drive
    in turn — so it asks about every account's, as far as the site shows them.

    A batch's tag (:func:`lease_batch`) is answered from the same query, by name: its rows
    are the queue's jobs whose name ends in the tag, as :func:`submit` and
    :func:`submit_array` name them, so it is finished once no job carries it. Only the
    resume fence asks about one, and the names are requested only then; a poll of ids
    alone reads ids alone.

    ``--noheader`` is requested explicitly rather than slicing the first line off the
    output: a site that injects ``--noheader`` (via a ``squeue`` wrapper or
    ``SQUEUE_FORMAT``) would otherwise have its first *real* job id discarded as if it
    were the header, reporting a still-running job as finished and misclassifying it as
    a failure.

    A failing ``squeue`` (transient on busy clusters) yields no scheduler ids this
    tick — "not finished", to be retried — rather than falsely reporting the batch done.
    A **missing** ``squeue`` is treated the same way rather than raising: a host with
    ``sbatch`` but no ``squeue`` (a partially-installed client) would otherwise raise on
    every poll of a batch that is already running, which is the worst moment to fail.
    :func:`submit` handles both the same way. Neither case can be told from a genuinely
    idle queue, so neither adds to :attr:`~QueueState.finished` — and
    :attr:`~QueueState.rows` is ``None``, saying the poll learned nothing rather than
    inventing rows for it. Reporting the polled *ids* there instead would make an
    intermittent ``squeue`` restart the stall clock forever: ids made up from the parents
    differ from the real task rows on every alternation, so a caller watching for movement
    would see it on every tick.
    """
    ids = set(job_ids)
    local = {jid for jid in ids if jid.startswith(_LOCAL_JOB_PREFIX)}
    done = {jid for jid in local if _local_is_finished(jid)}
    scheduled = ids - local
    rows = local - done
    if not scheduled:
        return QueueState(frozenset(done), frozenset(rows))
    batches = {jid for jid in scheduled if jid.startswith(_BATCH_TAG_PREFIX)}
    account = [] if every_account else ["-u", current_user()]
    try:
        # No shell. Every element is either a literal or resolved here: `squeue_cmd` is the
        # scheduler binary the caller named, and the user comes from `getpass.getuser()`.
        # A name this locale cannot decode is some other job's: the names asked about are
        # ASCII, so it is read with a replacement character rather than refused.
        result = subprocess.run(  # noqa: S603
            [squeue_cmd, "--noheader", *account, "-o", "%i %j" if batches else "%i"],
            capture_output=True,
            text=True,
            errors="replace",
            check=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return QueueState(frozenset(done), None)
    # A row is the job's id and, when names were asked for, the rest of the line.
    queued = [row.split(maxsplit=1) for row in map(str.strip, result.stdout.splitlines()) if row]
    running = [row[0] for row in queued]
    for jid in scheduled:
        if jid in batches:
            mine = {row[0] for row in queued if row[-1].endswith(_name_tail(jid))}
        else:
            mine = {line for line in running if line == jid or line.startswith(f"{jid}_")}
        if mine:
            rows |= mine
        else:
            done.add(jid)
    return QueueState(frozenset(done), frozenset(rows))


def finished_jobs(job_ids: Collection[str], *, squeue_cmd: str = "squeue") -> set[str]:
    """Return the subset of ``job_ids`` that is no longer running — **one** ``squeue``.

    The :data:`~chemrefine.throttle.FinishedFn` half of :func:`poll_jobs`, for the caller
    that only needs to know what finished: :class:`chemrefine.throttle.Throttler` frees a
    budget per completion and has no use for what is still queued behind it.
    """
    return set(poll_jobs(job_ids, squeue_cmd=squeue_cmd).finished)


def wait_for_jobs(
    job_ids: Collection[str],
    *,
    poll_interval: float,
    poll: Callable[[Collection[str]], QueueState],
    max_wait_seconds: float | None = None,
) -> None:
    """Block until every id in ``job_ids`` reports finished, polling at ``poll_interval``.

    The single canonical "wait for these SLURM jobs to drain" loop — used by the job-array
    path in :mod:`chemrefine.engines._execution` (the per-structure path uses the
    budget-aware :class:`chemrefine.throttle.Throttler` instead, which reaps as it waits).
    ``poll`` is injected (the caller passes :func:`poll_jobs`) so it stays mockable,
    mirroring the throttler.

    ``max_wait_seconds`` mirrors :meth:`chemrefine.throttle.Throttler.wait_for_completion` so
    ``Config.job_timeout_seconds`` means the same thing on every path — otherwise setting it
    would silently do nothing for a ``slurm_array: true`` step. ``None`` waits indefinitely.
    Both share one :class:`~chemrefine.throttle.StallDeadline`, so "the same thing" is one
    implementation rather than two that agree today.

    It bounds each stretch **without progress**, not the whole drain, and *progress is
    measured in tasks* — the reason this takes a :class:`QueueState` rather than a set of
    finished ids. A ≤1000-structure step is a single array, so ``pending`` holds exactly one
    parent id that does not disappear until the last task exits: re-anchoring on ids alone
    would turn ``job_timeout_seconds`` into a total-runtime bound there, and a healthy long
    array would trip a timeout meant to catch a stuck one. The rows underneath the parent move
    whenever a task does, and that is what restarts the clock.
    """
    pending = set(job_ids)
    deadline = StallDeadline(max_wait_seconds)
    rows: frozenset[str] | None = None
    while pending:
        state = poll(pending)
        remaining = pending - state.finished
        if not remaining:
            return
        # A poll that never reached the scheduler carries the last known rows forward, so it
        # compares equal and cannot be mistaken for the queue moving.
        seen = rows if state.rows is None else state.rows
        if remaining != pending or seen != rows:
            deadline.progress()
        pending, rows = remaining, seen
        deadline.check(f"{len(pending)} job(s) to finish: {sorted(pending)}")
        time.sleep(poll_interval)


def submit_array(
    script_path: str | Path,
    *,
    n_tasks: int,
    max_concurrent: int,
    manifest: Path,
    batch: str,
    sbatch_cmd: str = "sbatch",
) -> str:
    """Submit one array chunk under its batch's tag; return the parent job ID.

    The chunk's manifest rides as the script's first argument — sbatch forwards
    everything after the script path to it — which the generated script captures
    into ``$CR_MANIFEST`` before anything else runs. Not through ``--export``:
    sbatch splits that on commas, so a comma in the output path would truncate the
    variable and every task would read a manifest that does not exist; the argument
    channel reserves no character. ``%max_concurrent`` is the scheduler-enforced concurrency cap
    (the caller computes this chunk's *share* of ``max_cores // PAL``, so all
    of a step's arrays together respect the same core budget the per-job
    throttler enforces — a per-array limit alone would grant it once per
    chunk). The log a task writes to before it has redirected itself is named on the
    command line, as a job's two logs are (:func:`_logged`). Raises
    :class:`~chemrefine.errors.JobSubmissionError` like :func:`submit`.
    There is no local fallback — the engine only takes this path under SLURM.
    """
    fallback = array_fallback_log(Path(script_path).parent)
    try:
        # remaining argv entries are paths we generated.
        result = subprocess.run(  # noqa: S603
            [
                sbatch_cmd,
                "--parsable",
                "--export=ALL",
                *_named(script_path, batch),
                *_logged(fallback, fallback),
                f"--array=0-{n_tasks - 1}%{max_concurrent}",
                str(script_path),
                str(manifest),
            ],
            env=worker_environment(),
            capture_output=True,
            text=True,
            check=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        detail = (getattr(e, "stderr", None) or "").strip()  # FileNotFoundError has no stderr
        raise JobSubmissionError(
            f"sbatch --array failed for {script_path}: {e}"
            + (f"\nsbatch said: {detail}" if detail else "")
            + "\n(to run without SLURM set `dispatch: local` in the YAML)"
        ) from e
    job_id = _parse_job_id(result.stdout)
    logger.info(
        "submitted %s as array job %s (%d tasks, max %d concurrent)",
        script_path,
        job_id,
        n_tasks,
        max_concurrent,
    )
    return job_id
