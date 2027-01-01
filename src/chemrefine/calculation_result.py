"""Typed, checked results shared by blocking calls and reopened portable jobs."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

from chemrefine import remote_wire as wire
from chemrefine._portable_result import Result, single_point_convergence
from chemrefine.calculation_data import CalculationData, load_data
from chemrefine.calculation_request import Calculation, Molecule, Operation, Vector
from chemrefine.calculation_sdk import verify_study
from chemrefine.errors import ConfigError

if TYPE_CHECKING:
    from chemrefine.portable import Job


@dataclass(frozen=True, kw_only=True)
class CalculationResult(Result):
    """A molecular energy and the checked outputs specific to the requested operation."""

    energy_hartree: float
    request: Calculation
    job: Job
    molecule: Molecule
    result_sha256: str
    data: CalculationData | None

    @property
    def operation(self) -> Operation:
        """Return the operation recorded in the request."""
        return self.request.operation

    @property
    def provider(self) -> str:
        """Return the resolved execution profile."""
        return self.job.profile

    @property
    def run_id(self) -> str:
        """Identify the original portable job for recovery."""
        return self.job.id

    @property
    def source_sha256(self) -> str | None:
        """Identify the source file, when supplied."""
        return self.request.molecule.source_sha256

    @property
    def engine(self) -> str:
        """Return the normalized engine identifier."""
        return self.request.engine.lower()

    @property
    def engine_version(self) -> str | None:
        """Return the reported engine version when available."""
        return self.data.engine_version if self.data else None

    @property
    def method(self) -> str:
        """Return the requested electronic structure method."""
        return self.request.method

    @property
    def basis(self) -> str:
        """Return the requested orbital basis."""
        return self.request.basis

    @property
    def charge(self) -> int:
        """Return the molecular charge in elementary charge units."""
        return self.molecule.charge

    @property
    def multiplicity(self) -> int:
        """Return the spin multiplicity of the molecule."""
        return self.molecule.multiplicity

    @property
    def positions_angstrom(self) -> tuple[Vector, ...]:
        """Return final coordinates in the original atom order."""
        return self.molecule.positions_angstrom

    @property
    def gradient_hartree_per_bohr(self) -> tuple[Vector, ...] | None:
        """Return Cartesian energy derivatives when available."""
        return self.data.gradient_hartree_per_bohr if self.data else None

    @property
    def max_gradient_hartree_per_bohr(self) -> float | None:
        """Return the largest atomic gradient norm when available."""
        return (
            max(math.hypot(*row) for row in self.data.gradient_hartree_per_bohr)
            if self.data
            else None
        )

    @property
    def steps(self) -> int | None:
        """Return the reported number of optimization steps."""
        return self.data.steps if self.data else None

    @property
    def frequencies_cm1(self) -> tuple[float, ...] | None:
        """Signed harmonic wavenumbers. Imaginary modes are negative."""
        return self.data.frequencies_cm1 if self.data else None

    @property
    def normal_modes(self) -> tuple[tuple[Vector, ...], ...] | None:
        """Return the atom-ordered vibrational displacement vectors."""
        return self.data.normal_modes if self.data else None

    def to_dict(self) -> dict[str, Any]:
        """Export a JSON-ready scientific record, excluding local paths and raw logs."""
        return {
            "request": self.request.model_dump(mode="json"),
            "fingerprint": self.request.fingerprint,
            "molecule": self.molecule.model_dump(mode="json"),
            "run_id": self.run_id,
            "provider": self.provider,
            "route": self.job.route,
            "payload_sha256": self.job.payload_sha256,
            "result_sha256": self.result_sha256,
            "energy_hartree": self.energy_hartree,
            "converged": self.converged,
            "reference_hartree": self.reference_hartree,
            "agrees": self.agrees,
            "absolute_difference_hartree": self.absolute_difference_hartree,
            "tolerance_hartree": self.tolerance_hartree,
            "data": self.data.model_dump(mode="json") if self.data else None,
        }


def scientific_result(
    job: Job, request: Calculation, result: Result, digest: str
) -> CalculationResult:
    """Require the reviewed science, typed numerical data and unchanged output snapshot."""
    if result.rows != 1 or result.energy_hartree is None:
        raise ConfigError("Expected one electronic energy.")
    verify_study(
        result.folder, request.operation, request=request, payload_sha256=job.payload_sha256
    )
    molecule = request.molecule
    data = None
    if request.operation == "energy":
        converged = single_point_convergence(
            result, water=job.water, provider=job.route == "provider"
        )
    else:
        data = load_data(
            result.folder,
            operation=request.operation,
            symbols=molecule.symbols,
            positions_angstrom=molecule.positions_angstrom,
            energy_hartree=result.energy_hartree,
            max_steps=request.max_steps or 100,
            gradient_tolerance=request.gradient_tolerance or 0.0003,
        )
        converged = data.converged
        if request.operation == "optimize":
            molecule = Molecule(
                symbols=data.symbols,
                positions_angstrom=data.positions_angstrom,
                charge=molecule.charge,
                multiplicity=molecule.multiplicity,
            )
    if wire.pack(result.folder.parent) != digest:
        raise ConfigError("Calculation changed during verification.")
    return CalculationResult(
        **{**asdict(result), "converged": converged},
        request=request,
        job=job,
        molecule=molecule,
        result_sha256=digest,
        data=data,
    )
