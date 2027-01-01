"""Qualify a collected provider run without contacting its execution service."""

from __future__ import annotations

from pydantic import ConfigDict

from chemrefine import io, portable, provider_plugins, workflows
from chemrefine import remote_wire as wire
from chemrefine._portable_result import read_result
from chemrefine.errors import ChemRefineError, ConfigError
from chemrefine.provider_evidence import Qualification
from chemrefine.provider_plugins import provider_identity
from chemrefine.providers import ProviderCapabilities, QualificationSuite
from chemrefine.resources import ResourceName


class _Binding(wire.Record):
    """Read only the binding fields after Job.status validates the complete record."""

    model_config = ConfigDict(extra="ignore")
    identity: ResourceName
    environment_sha256: wire.Digest | None = None


def external_qualification(name: str, row: ProviderCapabilities, run_id: str) -> Qualification:
    """Compare a registered deployment's observation with a sealed, locally retained run."""
    try:
        job = portable.job(run_id)
        observed = row.observed
        if (
            job.route != "provider"
            or job.profile != name
            or not job.water
            or observed is None
            or row.controller is not None
        ):
            raise ValueError
        status = job.status()
        if status["state"] != "complete" or not status.get("provider_job_id"):
            raise ValueError
        suite = QualificationSuite.water()
        version = suite.engine_version(observed)
        fingerprint = suite.fingerprint(row.resource, observed)
        root = wire.directory("portable", job.id)
        binding = wire.load(root / "provider.json", _Binding)
        if (
            not version
            or binding.identity != provider_identity(provider_plugins.plugins.get(name))
            or binding.environment_sha256 != fingerprint
        ):
            raise ValueError
        inputs = root / "inputs"
        results = root / "results"
        folder = results / "000000"
        if (
            wire.pack(inputs) != job.payload_sha256
            or wire.pack(results) != status["result_sha256"]
            or io.tree_entries(results) != [(folder, True)]
            or not io.file_there(folder / "success")
            or (folder / "status").stat().st_size > 16
            or (folder / "status").read_bytes().strip() != b"0"
        ):
            raise ValueError
        for path in workflows.water_inputs():
            original = inputs / "000000" / path
            returned = folder / path
            if (
                returned.stat().st_size != original.stat().st_size
                or returned.read_bytes() != original.read_bytes()
            ):
                raise ValueError
        result = read_result(folder, water=True)
        energy = result.energy_hartree
        if not result.agrees or not result.converged or energy is None:
            raise ValueError
        ref = workflows.slurm_reference()
        return Qualification(
            scope=suite.scope,
            workflow_version=suite.version,
            engine=suite.engine,
            engine_version=version,
            method=ref["title"].split(" · ")[-1],
            environment_sha256=fingerprint,
            environment_at_run="worker_wheel" if observed.worker_sha256 else "unrecorded",
            run_id=job.id,
            created_ns=job.created,
            route=job.route,
            worker_sha256=observed.worker_sha256,
            payload_sha256=job.payload_sha256,
            result_sha256=status["result_sha256"],
            energy_hartree=energy,
            reference_hartree=ref["energy_hartree"],
            tolerance_hartree=ref["tolerance_hartree"],
            absolute_difference_hartree=abs(energy - ref["energy_hartree"]),
            scheduler_job_id=None,
        )
    except (ChemRefineError, OSError, ValueError):
        raise ConfigError("Provider reference evidence is missing or inconsistent.") from None
