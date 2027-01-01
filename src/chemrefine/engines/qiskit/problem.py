"""Prepare molecular problems from a geometry or integral bundle and select the active space."""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from chemrefine.engines.qiskit.integrals import ElectronicStructureData, load_integrals
from chemrefine.engines.qiskit.options import ActiveSpaceOptions, QiskitOptions
from chemrefine.engines.qiskit.provenance import ScientificInput
from chemrefine.errors import ConfigError
from chemrefine.io import read_xyz_frames

logger = logging.getLogger(__name__)


def _reduce(problem: Any, indices: list[int], particles: tuple[int, int], label: str) -> Any:
    """Transform selected orbitals while retaining every previous energy offset."""
    from qiskit_nature.second_q.transformers import ActiveSpaceTransformer

    if not indices or len(set(indices)) != len(indices):
        raise ConfigError("qiskit active space must contain distinct orbitals and cannot be empty")
    if any(index < 0 or index >= problem.num_spatial_orbitals for index in indices):
        raise ConfigError("qiskit active orbital index exceeds the available orbital count")
    occupations = (problem.orbital_occupations, problem.orbital_occupations_b)
    actual = tuple(round(float(np.asarray(occ)[indices].sum())) for occ in occupations)
    if actual != particles:
        raise ConfigError(
            f"qiskit selected orbital occupations contain {actual} electrons; requested {particles}"
        )
    inactive = [i for i in range(problem.num_spatial_orbitals) if i not in indices]
    alpha, beta = (np.asarray(occ)[inactive] for occ in occupations)
    if not np.array_equal(alpha, beta):
        raise ConfigError("qiskit inactive occupied orbitals must be doubly occupied")
    old_constants = dict(problem.hamiltonian.constants)
    reduced: Any = ActiveSpaceTransformer(
        particles, len(indices), active_orbitals=indices
    ).transform(problem)
    offset = reduced.hamiltonian.constants.pop("ActiveSpaceTransformer")
    reduced.hamiltonian.constants.update(old_constants)
    offset_key = label
    counter = 2
    while offset_key in old_constants:
        offset_key = f"{label}_{counter}"
        counter += 1
    reduced.hamiltonian.constants[offset_key] = offset
    if tuple(reduced.num_particles) != particles:
        raise ConfigError("qiskit active-space transformer returned inconsistent electron counts")
    return reduced


def apply_active_space(
    problem: Any,
    *,
    active_space: ActiveSpaceOptions | None = None,
    freeze_core: bool = False,
) -> tuple[Any, list[int], list[dict[str, Any]]]:
    """Apply freeze-core then supplied selection; explicit indices use the original MO basis.

    The core count follows Qiskit Nature's element-based convention. We apply
    its ActiveSpaceTransformer using the input occupations, avoiding implicit
    reconstruction of open-shell occupations by FreezeCoreTransformer.
    """
    original_indices = list(range(problem.num_spatial_orbitals))
    transformations: list[dict[str, Any]] = []
    if freeze_core:
        from qiskit_nature.second_q.transformers import FreezeCoreTransformer

        molecule = problem.molecule
        if molecule is None:
            raise ConfigError("qiskit freeze_core requires molecular symbols and charge metadata")
        counter = FreezeCoreTransformer()
        expected = sum(counter.Z(symbol) for symbol in molecule.symbols) - molecule.charge
        if expected != sum(problem.num_particles):
            raise ConfigError(
                "qiskit freeze_core requires all-electron molecular data; charge/electrons disagree"
            )
        core = counter.count_core_orbitals(molecule.symbols)
        if core >= problem.num_spatial_orbitals or core > min(problem.num_particles):
            raise ConfigError("qiskit freeze_core would remove unavailable orbitals or electrons")
        indices = original_indices[core:]
        frozen_particles = tuple(count - core for count in problem.num_particles)
        if core:
            problem = _reduce(
                problem,
                indices,
                (frozen_particles[0], frozen_particles[1]),
                "FreezeCoreTransformer",
            )
        original_indices = indices
        transformations.append({"kind": "freeze_core", "frozen_orbitals": list(range(core))})
    if active_space is not None:
        particles = active_space.electrons
        if isinstance(particles, int):
            if particles % 2:
                raise ConfigError("qiskit odd active electron counts require an [alpha, beta] pair")
            requested = (particles // 2, particles // 2)
        else:
            requested = particles
        if active_space.active_orbitals is None:
            inactive_electrons = sum(problem.num_particles) - sum(requested)
            if inactive_electrons < 0 or inactive_electrons % 2:
                raise ConfigError(
                    "qiskit active space must leave a non-negative even inactive count"
                )
            start = inactive_electrons // 2
            indices = list(range(start, start + active_space.orbitals))
        else:
            positions = {original: index for index, original in enumerate(original_indices)}
            if any(index not in positions for index in active_space.active_orbitals):
                raise ConfigError(
                    "qiskit active orbital indices are unavailable or frozen core orbitals"
                )
            indices = [positions[index] for index in active_space.active_orbitals]
        problem = _reduce(problem, indices, requested, "ActiveSpaceTransformer")
        original_indices = [original_indices[index] for index in indices]
        transformations.append(
            {
                "kind": "active_space",
                "active_orbitals": original_indices,
                "num_particles": list(requested),
            }
        )
    if transformations:
        logger.info(
            "Qiskit active space applied: orbitals=%s particles=%s",
            original_indices,
            problem.num_particles,
        )
    return problem, original_indices, transformations


def _atom_spec(xyz_path: Path) -> str:
    """Read one XYZ frame into the semicolon format expected by PySCFDriver."""
    try:
        lines = xyz_path.read_text(encoding="utf-8").splitlines()
        atom_count = int(lines[0])
    except (OSError, IndexError, ValueError) as exc:
        raise ConfigError(f"cannot read Qiskit XYZ input {xyz_path}: {exc}") from exc
    rows = lines[2 : 2 + atom_count]
    if len(rows) != atom_count:
        raise ConfigError(
            f"Qiskit XYZ input {xyz_path} declares {atom_count} atoms but contains {len(rows)}"
        )
    atoms: list[str] = []
    for index, line in enumerate(rows, start=1):
        fields = line.split()
        if len(fields) < 4:
            raise ConfigError(f"Qiskit XYZ input {xyz_path} has malformed atom row {index}")
        symbol, x, y, z = fields[:4]
        atoms.append(f"{symbol} {x} {y} {z}")
    return "; ".join(atoms)


@dataclass(frozen=True)
class PreparedProblem:
    """Prepared chemistry boundary, including Hamiltonian and original orbital indices.

    ``problem`` and ``fermionic_hamiltonian`` are Qiskit implementation artifacts;
    scientific provenance and result models remain owned by ChemRefine.
    """

    problem: Any
    fermionic_hamiltonian: Any
    original_num_spatial_orbitals: int
    active_orbitals: list[int]
    multiplicity: int
    provenance: dict[str, Any]
    metadata: dict[str, Any]

    @property
    def num_particles(self) -> tuple[int, int]:
        """Return the transformed alpha and beta electron populations."""
        alpha, beta = self.problem.num_particles
        return int(alpha), int(beta)

    @property
    def num_spatial_orbitals(self) -> int:
        """Return the transformed spatial-orbital count."""
        return int(self.problem.num_spatial_orbitals)

    @property
    def num_spin_orbitals(self) -> int:
        """Return the transformed spin-orbital count before mapping."""
        return 2 * self.num_spatial_orbitals

    @property
    def energy_offsets(self) -> dict[str, float]:
        """Return constants excluded from the fermionic and mapped Hamiltonians."""
        return {name: float(value) for name, value in self.problem.hamiltonian.constants.items()}


def _finish_preparation(
    problem: Any,
    *,
    multiplicity: int,
    active_space: ActiveSpaceOptions | None,
    freeze_core: bool,
    provenance: dict[str, Any],
    metadata: dict[str, Any],
) -> PreparedProblem:
    """Share transformations and provenance across independent upstream providers."""
    original_count = int(problem.num_spatial_orbitals)
    problem, indices, transformations = apply_active_space(
        problem, active_space=active_space, freeze_core=freeze_core
    )
    logger.info(
        "Qiskit electronic problem created: %s spatial orbitals", problem.num_spatial_orbitals
    )
    return PreparedProblem(
        problem=problem,
        fermionic_hamiltonian=problem.hamiltonian.second_q_op(),
        original_num_spatial_orbitals=original_count,
        active_orbitals=indices,
        multiplicity=multiplicity,
        provenance=dict(provenance),
        metadata={**metadata, "transformations": transformations},
    )


def prepare_problem(
    electronic_structure: ElectronicStructureData,
    *,
    active_space: ActiveSpaceOptions | None = None,
    freeze_core: bool = False,
) -> PreparedProblem:
    """Build an electronic Hamiltonian from MO integrals without importing PySCF."""
    from qiskit_nature.second_q.formats.molecule_info import MoleculeInfo
    from qiskit_nature.second_q.hamiltonians import ElectronicEnergy
    from qiskit_nature.second_q.problems import ElectronicBasis, ElectronicStructureProblem
    from qiskit_nature.second_q.properties import AngularMomentum, Magnetization, ParticleNumber

    data = electronic_structure

    def physicist(value: Any) -> Any:
        """Convert the declared real two-body convention without symmetry inference."""
        if value is None:
            return None
        array = np.asarray(value)
        return array.transpose(0, 2, 3, 1) if data.two_body_order == "chemist" else array

    energy = ElectronicEnergy.from_raw_integrals(
        np.asarray(data.one_body_integrals),
        physicist(data.two_body_integrals),
        None if data.one_body_integrals_beta is None else np.asarray(data.one_body_integrals_beta),
        physicist(data.two_body_integrals_beta_beta),
        physicist(data.two_body_integrals_beta_alpha),
        auto_index_order=False,
    )
    if data.nuclear_repulsion_energy is not None:
        energy.nuclear_repulsion_energy = data.nuclear_repulsion_energy
    energy.constants.update({f"input:{name}": value for name, value in data.energy_offsets.items()})
    problem = ElectronicStructureProblem(energy)
    problem.basis = ElectronicBasis.MO
    problem.num_particles = data.num_particles
    problem.num_spatial_orbitals = data.num_spatial_orbitals
    problem.orbital_occupations = np.asarray(data.orbital_occupations)
    problem.orbital_occupations_b = np.asarray(data.orbital_occupations_beta)
    problem.orbital_energies = (
        None if data.orbital_energies is None else np.asarray(data.orbital_energies)
    )
    problem.orbital_energies_b = (
        None if data.orbital_energies_beta is None else np.asarray(data.orbital_energies_beta)
    )
    overlap = None if data.overlap_alpha_beta is None else np.asarray(data.overlap_alpha_beta)
    problem.properties.add(AngularMomentum(data.num_spatial_orbitals, overlap))
    problem.properties.add(Magnetization(data.num_spatial_orbitals))
    problem.properties.add(ParticleNumber(data.num_spatial_orbitals))
    multiplicity = int(data.multiplicity or 1)
    if data.molecular_metadata is not None:
        molecule = data.molecular_metadata
        problem.molecule = MoleculeInfo(
            symbols=molecule.symbols,
            coords=molecule.coordinates,
            charge=molecule.charge,
            multiplicity=multiplicity,
        )
    return _finish_preparation(
        problem,
        multiplicity=multiplicity,
        active_space=active_space,
        freeze_core=freeze_core,
        provenance={"source": "integrals", **data.provenance},
        metadata={"integral_order": data.two_body_order, **data.metadata},
    )


def prepare_pyscf_problem(
    xyz_path: str | Path,
    *,
    charge: int,
    multiplicity: int,
    options: QiskitOptions,
) -> PreparedProblem:
    """Adapt an XYZ/PySCF calculation to the same preparation boundary as integral inputs."""
    from qiskit_nature.second_q.drivers import PySCFDriver
    from qiskit_nature.units import DistanceUnit

    if multiplicity < 1:
        raise ConfigError("multiplicity must be at least 1")
    driver = PySCFDriver(
        atom=_atom_spec(Path(xyz_path)),
        unit=DistanceUnit.ANGSTROM,
        charge=charge,
        spin=multiplicity - 1,
        basis=options.basis,
    )
    try:
        problem = driver.run()
    finally:
        # Nature 0.8 retains the SCF object after extracting the integrals.
        # Close PySCF's temporary handle, leaving user checkpoint paths alone.
        calculation = getattr(driver, "_calc", None)
        close = getattr(getattr(calculation, "_chkfile", None), "close", None)
        if callable(close):
            close()
    return _finish_preparation(
        problem,
        multiplicity=multiplicity,
        active_space=options.active_space,
        freeze_core=options.freeze_core,
        provenance={
            "source": "pyscf",
            "basis": options.basis,
            "charge": charge,
            "multiplicity": multiplicity,
        },
        metadata={},
    )


def prepare_integral_job(
    xyz_path: Path, *, charge: int, multiplicity: int, options: QiskitOptions
) -> PreparedProblem:
    """Validate geometry/state identity before using supplied MO integrals as an energy.

    Standalone integral APIs may describe models without nuclei. A molecular pipeline
    input must supply its molecular metadata and nuclear constant so its canonical
    energy cannot silently become an electronic-only or different-geometry value.
    """
    source = options.integral_source
    if source is None:
        raise ConfigError("integral preparation requires integral_source")
    bundle = ScientificInput.capture(Path(source.bundle_path), "quantum_bundle")
    data = load_integrals(bundle.path, max_bytes=source.max_input_bytes)
    molecule = data.molecular_metadata
    if molecule is None or data.nuclear_repulsion_energy is None:
        raise ConfigError("molecular integral input requires molecular_metadata and nuclear energy")
    frames = read_xyz_frames(xyz_path)
    if len(frames) != 1:
        raise ConfigError("molecular integral input requires exactly one XYZ geometry")
    atoms = frames[0]
    if (
        tuple(atoms.get_chemical_symbols()) != molecule.symbols
        or not np.allclose(
            atoms.positions,
            molecule.coordinates,
            atol=source.geometry_tolerance_angstrom,
            rtol=0,
        )
        or molecule.charge != charge
        or data.multiplicity != multiplicity
    ):
        raise ConfigError("integral bundle geometry, charge or multiplicity differs from the job")
    prepared = prepare_problem(
        data, active_space=options.active_space, freeze_core=options.freeze_core
    )
    return replace(
        prepared,
        provenance={
            **prepared.provenance,
            "integral_bundle": bundle.identity(),
        },
    )
