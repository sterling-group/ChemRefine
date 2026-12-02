"""Molecular-orbital integral data, portable storage, and fermionic provider conversions."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from numbers import Real
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Self, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray
from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt, model_validator

from chemrefine.engines.qiskit.artifacts.bundles import DEFAULT_MAX_BYTES, read_bundle, write_bundle
from chemrefine.errors import ConfigError, OutputParseError

if TYPE_CHECKING:
    from chemrefine.engines.qiskit.problem import PreparedProblem


def _array(
    value: ArrayLike, shape: tuple[int, ...], name: str, *, complex_allowed: bool = False
) -> NDArray[Any]:
    """Copy finite input into a read-only array with a prescribed shape and domain."""
    try:
        if np.iscomplexobj(value) and not complex_allowed:
            raise ValueError("complex-valued integrals are not supported")
        array = np.array(value, dtype=complex if np.iscomplexobj(value) else float, copy=True)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"qiskit {name} must contain valid numbers: {exc}") from exc
    if array.shape != shape or not np.all(np.isfinite(array)):
        raise ConfigError(f"qiskit {name} must be finite with shape {shape}")
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class MolecularMetadata:
    """Optional molecular geometry; coordinates are in angstroms."""

    symbols: tuple[str, ...]
    coordinates: tuple[tuple[float, float, float], ...]
    charge: int = 0

    def __post_init__(self) -> None:
        """Validate geometry without importing a quantum-chemistry driver."""
        from ase.data import atomic_numbers

        if not self.symbols or any(atomic_numbers.get(symbol, 0) == 0 for symbol in self.symbols):
            raise ConfigError("qiskit molecular symbols must contain valid element symbols")
        if isinstance(self.charge, bool) or not isinstance(self.charge, int):
            raise ConfigError("qiskit molecular charge must be an integer")
        coordinates = _array(self.coordinates, (len(self.symbols), 3), "coordinates")
        object.__setattr__(self, "symbols", tuple(self.symbols))
        object.__setattr__(self, "coordinates", tuple(map(tuple, coordinates.tolist())))


@dataclass(frozen=True)
class ElectronicStructureData:
    """Real or complex integrals in orthonormal molecular orbitals, in atomic units.

    ``two_body_order`` explicitly declares chemist ``(pq|rs)`` or Qiskit
    physicist ordering; the engine never guesses from tensor symmetries.
    Omitted beta blocks mean restricted/shared spatial orbitals. Unrestricted
    inputs supply all three beta blocks and the alpha-beta orbital overlap
    required for the spin observable. Spin orbitals are alpha then beta.
    Default occupations fill the lowest orbitals independently for each spin.
    ``energy_offsets`` names electronic scalar constants excluded from the supplied
    integral tensors. Nuclear repulsion remains its own separate field. Preparation
    namespaces these constants as ``input:<name>`` to preserve transformation offsets.
    """

    num_alpha: int
    num_beta: int
    num_spatial_orbitals: int
    one_body_integrals: ArrayLike
    two_body_integrals: ArrayLike
    two_body_order: Literal["chemist", "physicist"] = "chemist"
    nuclear_repulsion_energy: float | None = None
    one_body_integrals_beta: ArrayLike | None = None
    two_body_integrals_beta_beta: ArrayLike | None = None
    two_body_integrals_beta_alpha: ArrayLike | None = None
    overlap_alpha_beta: ArrayLike | None = None
    orbital_energies: ArrayLike | None = None
    orbital_energies_beta: ArrayLike | None = None
    orbital_occupations: ArrayLike | None = None
    orbital_occupations_beta: ArrayLike | None = None
    multiplicity: int | None = None
    molecular_metadata: MolecularMetadata | None = None
    provenance: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    energy_offsets: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Reject inconsistent sizes, populations, spin blocks, and integral tensors."""
        n = self.num_spatial_orbitals
        if (
            any(
                isinstance(value, bool) or not isinstance(value, int)
                for value in (n, self.num_alpha, self.num_beta)
            )
            or n < 1
        ):
            raise ConfigError("qiskit orbital and electron counts must be integers; orbitals >= 1")
        if any(count < 0 or count > n for count in self.num_particles):
            raise ConfigError("qiskit alpha/beta electrons must lie between zero and orbital count")
        if self.two_body_order not in {"chemist", "physicist"}:
            raise ConfigError("qiskit two_body_order must be 'chemist' or 'physicist'")
        multiplicity = self.multiplicity
        if multiplicity is None:
            multiplicity = abs(self.num_alpha - self.num_beta) + 1
        electron_count = sum(self.num_particles)
        max_twice_spin = min(electron_count, 2 * n - electron_count)
        if (
            isinstance(multiplicity, bool)
            or not isinstance(multiplicity, int)
            or multiplicity < 1
            or multiplicity - 1 < abs(self.num_alpha - self.num_beta)
            or multiplicity - 1 > max_twice_spin
            or (electron_count - multiplicity + 1) % 2
        ):
            raise ConfigError("qiskit multiplicity is incompatible with the electron populations")
        object.__setattr__(self, "multiplicity", multiplicity)
        for name in ("one_body_integrals", "two_body_integrals"):
            if getattr(self, name) is None:
                raise ConfigError(f"qiskit {name} is required")
        beta_names = (
            "one_body_integrals_beta",
            "two_body_integrals_beta_beta",
            "two_body_integrals_beta_alpha",
        )
        beta_present = [getattr(self, name) is not None for name in beta_names]
        if any(beta_present) and not all(beta_present):
            raise ConfigError("qiskit unrestricted input requires all three beta integral blocks")
        if all(beta_present) and self.overlap_alpha_beta is None:
            raise ConfigError("qiskit unrestricted input requires overlap_alpha_beta for spin")
        for name in ("one_body_integrals", "two_body_integrals", *beta_names):
            value = getattr(self, name)
            if value is None:
                continue
            rank = 2 if name.startswith("one_body") else 4
            array = _array(value, (n,) * rank, name, complex_allowed=True)
            if rank == 2:
                symmetric = np.allclose(array, array.T.conj(), atol=1e-10, rtol=1e-10)
            else:
                chemist = array if self.two_body_order == "chemist" else array.transpose(0, 3, 1, 2)
                symmetric = np.allclose(
                    chemist, chemist.transpose(1, 0, 3, 2).conj(), atol=1e-10, rtol=1e-10
                )
                if not np.iscomplexobj(array):
                    symmetric &= np.allclose(
                        chemist, chemist.swapaxes(0, 1), atol=1e-10, rtol=1e-10
                    )
                if name != "two_body_integrals_beta_alpha":
                    symmetric &= np.allclose(
                        chemist, chemist.transpose(2, 3, 0, 1), atol=1e-10, rtol=1e-10
                    )
            if not symmetric:
                raise ConfigError(f"qiskit {name} violates integral Hermitian symmetry")
            object.__setattr__(self, name, array)
        for name in ("orbital_energies", "orbital_energies_beta", "overlap_alpha_beta"):
            value = getattr(self, name)
            if value is not None:
                shape = (n, n) if name == "overlap_alpha_beta" else (n,)
                object.__setattr__(self, name, _array(value, shape, name))
        for name, count in zip(
            ("orbital_occupations", "orbital_occupations_beta"), self.num_particles, strict=True
        ):
            value = getattr(self, name)
            if value is None:
                value = [1.0] * count + [0.0] * (n - count)
            occupation = _array(value, (n,), name)
            if not np.all((occupation == 0) | (occupation == 1)) or sum(occupation) != count:
                raise ConfigError(f"qiskit {name} must contain 0/1 occupations summing to {count}")
            object.__setattr__(self, name, occupation)
        if self.nuclear_repulsion_energy is not None and (
            isinstance(self.nuclear_repulsion_energy, bool)
            or not isinstance(self.nuclear_repulsion_energy, Real)
            or not np.isfinite(self.nuclear_repulsion_energy)
            or self.nuclear_repulsion_energy < 0
        ):
            raise ConfigError("qiskit nuclear repulsion energy must be finite and non-negative")
        for name in ("provenance", "metadata"):
            try:
                value = json.loads(json.dumps(getattr(self, name), allow_nan=False))
            except (TypeError, ValueError) as exc:
                raise ConfigError(
                    f"qiskit {name} must contain finite JSON-compatible data"
                ) from exc
            if not isinstance(value, dict):
                raise ConfigError(f"qiskit {name} must be a mapping")
            object.__setattr__(self, name, value)
        if not isinstance(self.energy_offsets, Mapping) or any(
            not isinstance(name, str)
            or not name.strip()
            or name == "nuclear_repulsion_energy"
            or isinstance(value, bool)
            or not isinstance(value, Real)
            or not np.isfinite(value)
            for name, value in self.energy_offsets.items()
        ):
            raise ConfigError("qiskit energy_offsets require named finite non-nuclear constants")
        object.__setattr__(
            self,
            "energy_offsets",
            {name: float(value) for name, value in self.energy_offsets.items()},
        )

    @property
    def num_particles(self) -> tuple[int, int]:
        """Return alpha and beta electron counts in Qiskit ordering."""
        return self.num_alpha, self.num_beta


INTEGRAL_ARRAY_FIELDS = frozenset(
    {
        "one_body_integrals",
        "two_body_integrals",
        "one_body_integrals_beta",
        "two_body_integrals_beta_beta",
        "two_body_integrals_beta_alpha",
        "overlap_alpha_beta",
        "orbital_energies",
        "orbital_energies_beta",
        "orbital_occupations",
        "orbital_occupations_beta",
    }
)


class IntegralDescription(BaseModel):
    """Physical parameters, array references and tensor conventions for one input."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    version: Literal[1] = 1
    units: Literal["hartree"] = "hartree"
    orbital_order: Literal["alpha_then_beta"] = "alpha_then_beta"
    num_alpha: StrictInt = Field(ge=0)
    num_beta: StrictInt = Field(ge=0)
    num_spatial_orbitals: StrictInt = Field(ge=1)
    two_body_order: Literal["chemist", "physicist"]
    nuclear_repulsion_energy: float | None = Field(None, ge=0)
    energy_offsets: dict[str, StrictFloat] = Field(default_factory=dict)
    multiplicity: StrictInt = Field(ge=1)
    molecular_metadata: dict[str, Any] | None = None
    provenance: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    arrays: dict[str, str]

    @model_validator(mode="after")
    def _array_names(self) -> Self:
        """Require owned integral tensors and reject undeclared data fields or aliases."""
        if not {"one_body_integrals", "two_body_integrals"} <= self.arrays.keys():
            raise ValueError("integral bundle requires one-body and two-body tensors")
        if self.arrays.keys() - INTEGRAL_ARRAY_FIELDS or len(set(self.arrays.values())) != len(
            self.arrays
        ):
            raise ValueError("integral bundle has unknown or aliased array fields")
        return self


def save_integrals(
    path: Path, data: ElectronicStructureData, *, max_bytes: int = DEFAULT_MAX_BYTES
) -> Path:
    """Write owned complex or unrestricted integral data as a native output bundle."""
    arrays = {
        name: np.asarray(getattr(data, name))
        for name in INTEGRAL_ARRAY_FIELDS
        if getattr(data, name) is not None
    }
    description = IntegralDescription(
        num_alpha=data.num_alpha,
        num_beta=data.num_beta,
        num_spatial_orbitals=data.num_spatial_orbitals,
        two_body_order=data.two_body_order,
        nuclear_repulsion_energy=data.nuclear_repulsion_energy,
        energy_offsets=data.energy_offsets,
        multiplicity=cast("int", data.multiplicity),
        molecular_metadata=None
        if data.molecular_metadata is None
        else asdict(data.molecular_metadata),
        provenance=data.provenance,
        metadata=data.metadata,
        arrays={name: name for name in arrays},
    )
    return write_bundle(
        path,
        kind="electronic_structure",
        arrays=arrays,
        metadata=description.model_dump(mode="json"),
        max_bytes=max_bytes,
    )


def load_integrals(path: Path, *, max_bytes: int = DEFAULT_MAX_BYTES) -> ElectronicStructureData:
    """Read verified arrays and revalidate physical dimensions and tensor symmetries."""
    bundle = read_bundle(path, max_bytes=max_bytes)
    try:
        if bundle.description.kind != "electronic_structure":
            raise ValueError("unsupported electronic structure bundle")
        description = IntegralDescription.model_validate(bundle.metadata)
        if set(description.arrays.values()) != bundle.arrays.keys():
            raise ValueError("integral arrays differ from their declared fields")
        values = description.model_dump(exclude={"arrays", "version", "units", "orbital_order"})
        if description.molecular_metadata is not None:
            values["molecular_metadata"] = MolecularMetadata(**description.molecular_metadata)
        values.update({name: bundle.arrays[key] for name, key in description.arrays.items()})
        return ElectronicStructureData(**values)
    except (KeyError, TypeError, ValueError, ConfigError) as exc:
        raise OutputParseError(f"invalid electronic structure integrals in {path}: {exc}") from exc


@dataclass(frozen=True)
class FermionicIntegrals:
    """Real, shared-spatial-orbital active integrals in chemist ordering.

    ``occupations`` contains actual occupied orbital indices, including any
    reordering requested during active-space preparation. No constant is stored.
    """

    h1: NDArray[np.float64]
    h2: NDArray[np.float64]
    norb: int
    nelec: tuple[int, int]
    occupations: tuple[tuple[int, ...], tuple[int, ...]]
    multiplicity: int

    @property
    def target_spin_squared(self) -> float:
        """Return the requested total-spin eigenvalue S(S+1)."""
        spin = (self.multiplicity - 1) / 2
        return spin * (spin + 1)


def _real_dense(tensor: Any, *, name: str) -> NDArray[np.float64]:
    """Copy finite real tensor data without silently dropping imaginary parts."""
    array = np.asarray(tensor.to_dense() if hasattr(tensor, "to_dense") else tensor)
    if np.iscomplexobj(array) and np.any(array.imag != 0):
        raise ConfigError(f"qiskit fermionic adapter requires real {name} integrals")
    array = np.array(array.real, dtype=float, copy=True)
    if not np.isfinite(array).all():
        raise ConfigError(f"qiskit fermionic adapter requires finite {name} integrals")
    return array


def _chemist_tensor(tensor: Any) -> NDArray[np.float64]:
    """Respect Nature's explicit symmetric-integral type instead of guessing order."""
    from qiskit_nature.second_q.operators.symmetric_two_body import (
        SymmetricTwoBodyIntegrals,
        unfold,
    )

    if isinstance(tensor, SymmetricTwoBodyIntegrals):
        return _real_dense(unfold(tensor), name="two-body")
    # Ordinary Nature tensors use physicist ordering. SymmetricTwoBodyIntegrals
    # retain chemist ordering internally and carry a different label template.
    return _real_dense(tensor, name="two-body").transpose(0, 3, 1, 2).copy()


def fermionic_integrals(prepared: PreparedProblem) -> FermionicIntegrals:
    """Extract a supported spin-independent active Hamiltonian and reference.

    Nature may materialize equal beta blocks during active-space transformation;
    these are accepted. Distinct unrestricted blocks or spatial orbitals are
    rejected because the released ffsim ``MolecularHamiltonian`` shares both
    spin species' integrals.
    """
    problem = prepared.problem
    integrals = problem.hamiltonian.electronic_integrals
    norb = prepared.num_spatial_orbitals
    h1 = _real_dense(integrals.alpha["+-"], name="one-body")
    h2 = (
        _chemist_tensor(integrals.alpha["++--"])
        if "++--" in integrals.alpha
        else np.zeros((norb,) * 4)
    )
    if h1.shape != (norb, norb) or h2.shape != (norb,) * 4:
        raise ConfigError("qiskit fermionic integral dimensions do not match active orbitals")
    for block, key, expected in (
        (integrals.beta, "+-", h1),
        (integrals.beta, "++--", h2),
        (integrals.beta_alpha, "++--", h2),
    ):
        if key not in block:
            continue
        actual = (
            _chemist_tensor(block[key])
            if key == "++--"
            else _real_dense(block[key], name="beta one-body")
        )
        if actual.shape != expected.shape or not np.allclose(
            actual, expected, atol=1e-10, rtol=1e-10
        ):
            raise ConfigError(
                "qiskit fermionic algorithms currently require shared spatial orbitals "
                "and spin-independent integrals; unrestricted alpha/beta blocks differ"
            )
    angular_momentum = problem.properties.angular_momentum
    overlap = None if angular_momentum is None else angular_momentum.overlap
    if overlap is not None and not np.allclose(overlap, np.eye(norb), atol=1e-10, rtol=1e-10):
        raise ConfigError("qiskit fermionic algorithms do not support unrestricted orbital overlap")
    if not (
        np.allclose(h1, h1.T, atol=1e-10, rtol=1e-10)
        and np.allclose(h2, h2.swapaxes(0, 1), atol=1e-10, rtol=1e-10)
        and np.allclose(h2, h2.swapaxes(2, 3), atol=1e-10, rtol=1e-10)
        and np.allclose(h2, h2.transpose(2, 3, 0, 1), atol=1e-10, rtol=1e-10)
    ):
        raise ConfigError("qiskit fermionic integrals violate real chemist-order symmetry")
    occupied = []
    for values, count in zip(
        (problem.orbital_occupations, problem.orbital_occupations_b),
        prepared.num_particles,
        strict=True,
    ):
        array = np.asarray(values)
        if (
            array.shape != (norb,)
            or not np.all((array == 0) | (array == 1))
            or np.sum(array) != count
        ):
            raise ConfigError("qiskit fermionic algorithms require actual 0/1 active occupations")
        occupied.append(tuple(int(index) for index in np.flatnonzero(array)))
    h1.setflags(write=False)
    h2.setflags(write=False)
    return FermionicIntegrals(
        h1=h1,
        h2=h2,
        norb=norb,
        nelec=prepared.num_particles,
        occupations=(occupied[0], occupied[1]),
        multiplicity=prepared.multiplicity,
    )


def to_ffsim_hamiltonian(data: FermionicIntegrals) -> Any:
    """Build the released ffsim Hamiltonian with active electronic energy only."""
    import ffsim

    return ffsim.MolecularHamiltonian(
        one_body_tensor=data.h1.copy(), two_body_tensor=data.h2.copy(), constant=0.0
    )


def to_fermion_operator(data: FermionicIntegrals) -> Any:
    """Pack chemist integrals for Qiskit Fermions 0.1's spin-symmetric constructors."""
    from qiskit_fermions.operators import FermionOperator

    rows, columns = np.tril_indices(data.norb)
    pairs = data.h2[rows[:, None], columns[:, None], rows[None, :], columns[None, :]]
    packed_two_body = pairs[np.tril_indices(len(rows))]
    return FermionOperator.from_1body_tril_spin_sym(
        np.ascontiguousarray(data.h1[rows, columns]), data.norb
    ) + FermionOperator.from_2body_tril_spin_sym(np.ascontiguousarray(packed_two_body), data.norb)
