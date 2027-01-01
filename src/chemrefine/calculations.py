"""Scientific operations built on one reusable request, portable plan and job receipt."""

from __future__ import annotations

from pathlib import Path

from chemrefine import cluster, portable
from chemrefine.broker import Offer
from chemrefine.calculation_request import Calculation, Molecule, calculation
from chemrefine.calculation_result import CalculationResult
from chemrefine.errors import ChemRefineError, ConfigError


def submit(request: Calculation, *, provider: str | Offer = "here", cpus: int = 4) -> portable.Job:
    """Submit a calculation once without blocking for its result."""
    return request.submit(provider=provider, cpus=cpus)


def calculate(
    request: Calculation,
    *,
    provider: str | Offer = "here",
    cpus: int = 4,
    timeout: float | None = None,
) -> CalculationResult:
    """Submit once and wait for a typed result. A timeout leaves the original job alone."""
    portable.validate_wait(timeout)
    job = submit(request, provider=provider, cpus=cpus)
    try:
        result = job.result(timeout=timeout)
        if not isinstance(result, CalculationResult):
            raise ConfigError("Missing scientific result metadata.")
        return result
    except ChemRefineError as exc:
        raise ConfigError(f"Check the original run with cr.job({job.id!r}). {exc}") from exc


def energy(
    molecule: str | Path | Molecule,
    *,
    engine: str,
    method: str,
    basis: str,
    charge: int | None = None,
    multiplicity: int | None = None,
    provider: str | Offer = "here",
    cpus: int = 4,
    timeout: float | None = None,
) -> CalculationResult:
    """Calculate one electronic energy in hartree at a fixed geometry."""
    request = calculation(
        "energy",
        molecule,
        engine=engine,
        method=method,
        basis=basis,
        charge=charge,
        multiplicity=multiplicity,
    )
    return calculate(request, provider=provider, cpus=cpus, timeout=timeout)


def gradient(
    molecule: str | Path | Molecule,
    *,
    engine: str,
    method: str,
    basis: str,
    charge: int | None = None,
    multiplicity: int | None = None,
    provider: str | Offer = "here",
    cpus: int = 4,
    timeout: float | None = None,
) -> CalculationResult:
    """Return the electronic energy and its Cartesian gradient in hartree per bohr."""
    request = calculation(
        "gradient",
        molecule,
        engine=engine,
        method=method,
        basis=basis,
        charge=charge,
        multiplicity=multiplicity,
    )
    return calculate(request, provider=provider, cpus=cpus, timeout=timeout)


def optimize(
    molecule: str | Path | Molecule,
    *,
    engine: str,
    method: str,
    basis: str,
    charge: int | None = None,
    multiplicity: int | None = None,
    provider: str | Offer = "here",
    cpus: int = 4,
    timeout: float | None = None,
    max_steps: int = 100,
    gradient_tolerance: float = 0.0003,
) -> CalculationResult:
    """Optimize the geometry and verify the maximum per-atom gradient norm in hartree per bohr."""
    request = calculation(
        "optimize",
        molecule,
        engine=engine,
        method=method,
        basis=basis,
        charge=charge,
        multiplicity=multiplicity,
        max_steps=max_steps,
        gradient_tolerance=gradient_tolerance,
    )
    return calculate(request, provider=provider, cpus=cpus, timeout=timeout)


def frequencies(
    molecule: str | Path | Molecule,
    *,
    engine: str,
    method: str,
    basis: str,
    charge: int | None = None,
    multiplicity: int | None = None,
    provider: str | Offer = "here",
    cpus: int = 4,
    timeout: float | None = None,
) -> CalculationResult:
    """Harmonic wavenumbers and normal modes at the given geometry, without optimization."""
    request = calculation(
        "frequencies",
        molecule,
        engine=engine,
        method=method,
        basis=basis,
        charge=charge,
        multiplicity=multiplicity,
    )
    return calculate(request, provider=provider, cpus=cpus, timeout=timeout)


def plan_energy(
    molecule: str | Path | Molecule,
    *,
    engine: str,
    method: str,
    basis: str,
    charge: int | None = None,
    multiplicity: int | None = None,
    provider: str | Offer = "here",
    cpus: int = 4,
    partition: str | None = None,
    allocation: cluster.Allocation | None = None,
    worker_sha256: str | None = None,
) -> portable.Plan:
    """Review a single-point energy without submitting it. Any calculation also has .plan()."""
    request = calculation(
        "energy",
        molecule,
        engine=engine,
        method=method,
        basis=basis,
        charge=charge,
        multiplicity=multiplicity,
    )
    return request.plan(
        provider=provider,
        cpus=cpus,
        partition=partition,
        allocation=allocation,
        worker_sha256=worker_sha256,
    )
