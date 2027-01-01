"""Review the bundled PySCF water pilot on this computer, a saved SSH target, or G2.

Run with --on here (default) or --on g2 to review. Add --submit to start or
reattach. Use --job ID to collect an existing run from its original client.
For standalone G2 review pass --worker-sha256 with the trusted worker wheel digest.
Only a previously completed scheduler match outside this pilot needs
--submit --acknowledge-previous. Standard output contains JSON lines.
"""

from __future__ import annotations

import argparse
import getpass
import json
import socket
import sys
from contextlib import redirect_stdout

from chemrefine import compute, paths, portable_files, remote, slurm_review, workflows
from chemrefine import portable as cr
from chemrefine.errors import ChemRefineError, ConfigError

_G2 = {"g2", "ganymede2", "ganymede2.utdallas.edu", "ganymede2.circ.utdallas.edu"}


def _emit(**values: object) -> None:
    print(json.dumps(values, allow_nan=False), flush=True)


def _g2_profile() -> str:
    """Discover a saved cluster before adding a verified alias without replacement."""
    matches = [
        item["name"]
        for item in compute.inventory()["targets"]
        if item["kind"] == "cluster" and item["host"].lower() in _G2
    ]
    if len(matches) > 1:
        raise ConfigError("Multiple G2 profiles. Select one by its saved name with --on.")
    if matches:
        return str(matches[0])
    aliases = [name for name in remote.aliases() if name.lower() in {"g2", "ganymede2"}]
    host = "g2" if "g2" in aliases else next(iter(aliases), "g2")
    slurm_review.verify_alias(host)
    compute.add({"name": "g2", "kind": "cluster", "host": host, "max_cores": 4, "max_gpus": 0})
    return "g2"


def _select(args: argparse.Namespace, evidence: dict[str, object]) -> cr.Job | None:
    if args.job:
        job = cr.job(args.job)
        if not job.water:
            raise ConfigError("This receipt is not for the water pilot.")
        return job

    name = _g2_profile() if args.on == "g2" else args.on or "here"
    target = compute.get_target(name)
    evidence.update(target=name)
    prior = [job for job in cr.jobs() if job.water and job.profile == name]
    if len(prior) > 1:
        raise ConfigError("Multiple water receipts. Select an existing run with --job ID.")
    if prior:
        return prior[0]

    evidence["host"] = target.host or socket.gethostname()
    cluster = target.kind == "cluster"
    if cluster and target.host and target.host.lower() in _G2:
        slurm_review.verify_alias(target.host)
    elif target.kind not in {"local", "ssh"}:
        raise ConfigError("Choose a local machine, saved SSH workstation, or G2 cluster.")
    source = cr.water_reference()
    plan = cr.plan(
        source,
        on=name,
        min_cpus=4,
        partition="cpu-preempt" if cluster else None,
        worker_sha256=args.worker_sha256,
    )
    if plan.payload_sha256 != workflows.slurm_reference()["payload"]:
        raise ConfigError("The staged inputs do not match the bundled water reference.")
    with redirect_stdout(sys.stderr):
        plan.show()
    _emit(**evidence, state="reviewed", repeat=plan.repeat, plan_id=plan.id)
    if not args.submit:
        return None
    if plan.repeat:
        if not args.acknowledge_previous:
            raise ConfigError("Review the previous match before using --acknowledge-previous.")
        return plan.submit(acknowledge_previous=True)
    return plan.submit()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--on", help="here, g2, or a saved profile name")
    selection.add_argument("--job", help="recover a previously submitted water job")
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--worker-sha256", help="trusted standalone Slurm worker wheel digest")
    parser.add_argument("--acknowledge-previous", action="store_true")
    args = parser.parse_args(argv)
    if args.acknowledge_previous and not args.submit:
        parser.error("--acknowledge-previous requires --submit")
    if args.job and args.submit:
        parser.error("--job cannot submit work")

    evidence: dict[str, object] = {
        "hostname": socket.gethostname(),
        "local_user": getpass.getuser(),
        "target": args.on or "here",
    }
    try:
        if args.submit:
            # Serialize the receipt check and launch, never the wait for results.
            guard = paths.state_home() / "portable-water"
            portable_files.mkdir_private(guard, parents=True, exist_ok=True)
            with portable_files.directory_lock(guard, exclusive=True):
                job = _select(args, evidence)
        else:
            job = _select(args, evidence)
        if job is None:
            return 0

        evidence.update(target=job.profile, route=job.route, job_id=job.id)
        status = job.status()
        _emit(**evidence, state=status["state"], slurm_job_id=status.get("job_id"))
        if not (args.submit or args.job):
            return 0
        if job.route == "cluster":
            slurm_review.verify_alias(str(compute.get_target(job.profile).host))
        result = job.result(timeout=900, poll_interval=10)
        _emit(
            **evidence,
            state="complete",
            slurm_job_id=job.status().get("job_id"),
            energy_hartree=result.energy_hartree,
            absolute_difference_hartree=result.absolute_difference_hartree,
            agrees=result.agrees,
            converged=result.converged,
            payload_sha256=job.payload_sha256,
            tolerance_hartree=result.tolerance_hartree,
            reference_hartree=result.reference_hartree,
            folder=str(result.folder),
        )
        return 0 if result.agrees else 1
    except (ChemRefineError, OSError, ValueError) as exc:
        _emit(**evidence, state="error", error=str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
