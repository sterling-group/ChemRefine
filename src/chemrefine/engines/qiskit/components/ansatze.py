"""Built-in fixed-circuit and adaptive operator-pool ansatz factories."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator

from chemrefine.engines.qiskit.components.initial_states import reference_occupations
from chemrefine.engines.qiskit.context import AnsatzArtifacts, ElectronicStructureContext
from chemrefine.engines.qiskit.operators import Excitation, ucc_pool_metadata
from chemrefine.engines.qiskit.registry import ANSATZE, SelectionCheck
from chemrefine.errors import ConfigError

if TYPE_CHECKING:
    from qiskit import QuantumCircuit

    from chemrefine.engines.qiskit.options import QiskitOptions


class UCCSDOptions(BaseModel):
    """Configuration exposed by Qiskit Nature's UCCSD circuit."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    reps: int = Field(1, ge=1)
    generalized: bool = False
    preserve_spin: bool = True
    include_imaginary: bool = False


class UCCOptions(UCCSDOptions):
    """Generic UCC using a caller-supplied list of spin-orbital excitations."""

    excitations: tuple[Excitation, ...] = Field(min_length=1)

    @field_validator("excitations")
    @classmethod
    def _validate_excitations(cls, value: tuple[Excitation, ...]) -> tuple[Excitation, ...]:
        """Require distinct, non-negative occupied/unoccupied indices of equal rank."""
        for occupied, unoccupied in value:
            if not occupied or len(occupied) != len(unoccupied):
                raise ValueError(
                    "each excitation must have equal non-empty occupied/unoccupied lists"
                )
            indices = occupied + unoccupied
            if any(index < 0 for index in indices) or len(set(indices)) != len(indices):
                raise ValueError(
                    "excitation spin-orbital indices must be distinct and non-negative"
                )
        if len(set(value)) != len(value):
            raise ValueError("excitations must not contain duplicates")
        return value


class EfficientSU2Options(BaseModel):
    """Configuration for the hardware-efficient EfficientSU2 circuit."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    reps: int = Field(2, ge=1)
    entanglement: str = "reverse_linear"
    su2_gates: list[str] = Field(default_factory=lambda: ["ry", "rz"])
    skip_final_rotation_layer: bool = False
    flatten: bool = True


def reference_excitation_permutation(
    context: ElectronicStructureContext, initial_state: object | None = None
) -> tuple[int, ...]:
    """Map occupied/virtual blocks for both ansatz pools and excited-state operators."""
    permutation: list[int] = []
    for spin, occupations in enumerate(reference_occupations(context, initial_state)):
        offset = spin * context.num_spatial_orbitals
        permutation.extend(offset + index for index, occupied in enumerate(occupations) if occupied)
        permutation.extend(
            offset + index for index, occupied in enumerate(occupations) if not occupied
        )
    return tuple(permutation)


def reference_excitations(
    num_spatial_orbitals: int,
    num_particles: tuple[int, int],
    *,
    ranks: tuple[int, ...],
    permutation: tuple[int, ...],
    generalized: bool,
    preserve_spin: bool,
) -> list[Excitation]:
    """Generate reference-aware ranks with a picklable parallel-compilation callable."""
    from qiskit_nature.second_q.circuit.library.ansatzes.utils import (
        generate_fermionic_excitations,
    )

    excitations = [
        excitation
        for rank in ranks
        for excitation in generate_fermionic_excitations(
            rank,
            num_spatial_orbitals,
            num_particles,
            generalized=generalized,
            preserve_spin=preserve_spin,
        )
    ]
    if generalized:
        return excitations
    return [
        (
            tuple(permutation[index] for index in occupied),
            tuple(permutation[index] for index in unoccupied),
        )
        for occupied, unoccupied in excitations
    ]


def supplied_excitations(
    num_spatial_orbitals: int,
    num_particles: tuple[int, int],
    *,
    excitations: tuple[Excitation, ...],
) -> list[Excitation]:
    """Adapt explicit excitations without retaining an unpicklable local closure."""
    del num_spatial_orbitals, num_particles
    return list(excitations)


@ANSATZE.register(
    "uccsd",
    UCCSDOptions,
    capabilities=frozenset({"circuit", "operator_pool"}),
)
def build_uccsd(
    *,
    options: UCCSDOptions,
    context: ElectronicStructureContext,
    initial_state: object,
) -> AnsatzArtifacts:
    """Build UCCSD both as a fixed VQE circuit and as an ADAPT operator pool."""
    from qiskit_nature.second_q.circuit.library import UCCSD

    circuit = UCCSD(
        context.num_spatial_orbitals,
        context.num_particles,
        context.mapper,
        reps=options.reps,
        initial_state=initial_state,
        generalized=options.generalized,
        preserve_spin=options.preserve_spin,
        include_imaginary=options.include_imaginary,
    )
    permutation = reference_excitation_permutation(context, initial_state)
    if not options.generalized and permutation != tuple(range(2 * context.num_spatial_orbitals)):
        # Nature normally assumes prefix occupations. Its public setter clears
        # cached operators before rebuilding against this explicit determinant.
        circuit.excitations = partial(
            reference_excitations,
            ranks=(1, 2),
            permutation=permutation,
            generalized=False,
            preserve_spin=options.preserve_spin,
        )
    # UCCSD already maps and stores its excitation generators. Re-generating the
    # fermionic excitations here mutates Nature 0.8's internal excitation list when
    # ``include_imaginary`` is enabled, leaving its list and parameter counts unequal.
    operator_pool = tuple(circuit.operators)
    return AnsatzArtifacts(
        circuit=circuit,
        operator_pool=operator_pool,
        pool_metadata=ucc_pool_metadata(circuit, include_imaginary=options.include_imaginary),
    )


@ANSATZE.register("ucc", UCCOptions, capabilities=frozenset({"circuit", "operator_pool"}))
def build_ucc(
    *,
    options: UCCOptions,
    context: ElectronicStructureContext,
    initial_state: object,
) -> AnsatzArtifacts:
    """Build a chemistry circuit and pool using only the supplied excitations.

    Spin orbitals follow Nature's block ordering: all alpha spatial orbitals,
    followed by all beta spatial orbitals. No excitation selection is performed.
    """
    from qiskit_nature.second_q.circuit.library import UCC

    orbitals = context.num_spatial_orbitals
    for occupied, unoccupied in options.excitations:
        if any(index >= 2 * orbitals for index in occupied + unoccupied):
            raise ConfigError(f"qiskit UCC excitation indices must be below {2 * orbitals}")
        if options.preserve_spin and sum(index < orbitals for index in occupied) != sum(
            index < orbitals for index in unoccupied
        ):
            raise ConfigError(
                "qiskit UCC excitations must preserve spin when preserve_spin is true"
            )

    circuit = UCC(
        num_spatial_orbitals=orbitals,
        num_particles=context.num_particles,
        excitations=partial(supplied_excitations, excitations=options.excitations),
        qubit_mapper=context.mapper,
        reps=options.reps,
        initial_state=initial_state,
        generalized=options.generalized,
        preserve_spin=options.preserve_spin,
        include_imaginary=options.include_imaginary,
    )
    return AnsatzArtifacts(
        circuit=circuit,
        operator_pool=tuple(circuit.operators),
        pool_metadata=ucc_pool_metadata(circuit, include_imaginary=options.include_imaginary),
    )


@ANSATZE.register(
    "efficient_su2",
    EfficientSU2Options,
    capabilities=frozenset({"circuit"}),
)
def build_efficient_su2(
    *,
    options: EfficientSU2Options,
    context: ElectronicStructureContext,
    initial_state: object,
) -> AnsatzArtifacts:
    """Build EfficientSU2 with the functional API, retaining flat or nested representation."""
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import efficient_su2

    layers = efficient_su2(
        context.num_qubits,
        su2_gates=options.su2_gates,
        entanglement=options.entanglement,
        reps=options.reps,
        skip_final_rotation_layer=options.skip_final_rotation_layer,
    )
    flat = QuantumCircuit(context.num_qubits, name="EfficientSU2")
    if initial_state is not None:
        flat.compose(initial_state, inplace=True)
    flat.compose(layers, inplace=True)
    if options.flatten:
        return AnsatzArtifacts(circuit=flat)
    nested = QuantumCircuit(context.num_qubits)
    nested.append(flat.to_gate(), range(context.num_qubits))
    return AnsatzArtifacts(circuit=nested)


class UCCRanksOptions(UCCSDOptions):
    """Choose excitation ranks explicitly, such as singles, doubles or triples."""

    ranks: tuple[StrictInt, ...] = Field(default=(1, 2), min_length=1)

    @field_validator("ranks")
    @classmethod
    def _distinct_positive_ranks(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        """Keep rank ordering explicit and reject duplicates or nonpositive ranks."""
        if any(rank < 1 for rank in value) or len(set(value)) != len(value):
            raise ValueError("excitation ranks must be distinct positive integers")
        return value


@ANSATZE.register(
    "ucc_ranks", UCCRanksOptions, capabilities=frozenset({"circuit", "operator_pool"})
)
def build_ucc_ranks(
    *, options: UCCRanksOptions, context: ElectronicStructureContext, initial_state: object
) -> AnsatzArtifacts:
    """Build Nature UCC from requested ranks around the actual reference determinant."""
    if any(rank > context.num_spatial_orbitals for rank in options.ranks):
        raise ConfigError("qiskit excitation rank cannot exceed the spatial-orbital count")
    from qiskit_nature.second_q.circuit.library import UCC

    circuit = UCC(
        num_spatial_orbitals=context.num_spatial_orbitals,
        num_particles=context.num_particles,
        excitations=partial(
            reference_excitations,
            ranks=options.ranks,
            permutation=reference_excitation_permutation(context, initial_state),
            generalized=options.generalized,
            preserve_spin=options.preserve_spin,
        ),
        qubit_mapper=context.mapper,
        reps=options.reps,
        initial_state=initial_state,
        generalized=options.generalized,
        preserve_spin=options.preserve_spin,
        include_imaginary=options.include_imaginary,
    )
    pool = tuple(circuit.operators)
    if not pool:
        raise ConfigError("qiskit requested UCC ranks produce an empty excitation pool")
    return AnsatzArtifacts(
        circuit=circuit,
        operator_pool=pool,
        pool_metadata=ucc_pool_metadata(circuit, include_imaginary=options.include_imaginary),
    )


class FixedCircuitAnsatz(BaseModel, ABC):
    """A fixed-circuit ansatz declares its options and builds its parameterized layers.

    Register a subclass once under its YAML name. The worker composes the selected
    reference before the layers, and preflight reads the same class's option schema.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    @abstractmethod
    def layers(self, context: ElectronicStructureContext) -> QuantumCircuit:
        """Construct layers on the mapped register without preparing the reference."""

    @classmethod
    def register(
        cls, name: str, *, check_selection: SelectionCheck | None = None
    ) -> Callable[..., AnsatzArtifacts]:
        """Publish a circuit to VQE, option validation and engine discovery."""

        build = partial(_build_fixed_circuit, name)
        ANSATZE.register(
            name, cls, capabilities=frozenset({"circuit"}), check_selection=check_selection
        )(build)
        return build


def _build_fixed_circuit(
    name: str,
    *,
    options: FixedCircuitAnsatz,
    context: ElectronicStructureContext,
    initial_state: QuantumCircuit | None,
) -> AnsatzArtifacts:
    """Prepend the selected reference to this ansatz's layers."""
    from qiskit import QuantumCircuit

    layers = options.layers(context)
    if layers.num_qubits != context.num_qubits:
        raise ConfigError(
            f"qiskit ansatz {name!r} built {layers.num_qubits} qubits "
            f"for a {context.num_qubits}-qubit mapped Hamiltonian"
        )
    circuit = QuantumCircuit(context.num_qubits)
    if initial_state is not None:
        circuit.compose(initial_state, inplace=True)
    circuit.compose(layers, inplace=True)
    return AnsatzArtifacts(circuit=circuit)


Entanglement = Literal["full", "linear", "reverse_linear", "circular"]


class RealAmplitudesOptions(FixedCircuitAnsatz):
    """RY/CX layers; these generally conserve neither electron number nor spin."""

    reps: int = Field(2, ge=1, strict=True)
    entanglement: Entanglement = "reverse_linear"
    skip_final_rotation_layer: bool = False

    def layers(self, context: ElectronicStructureContext) -> QuantumCircuit:
        """Build the parameterized RY/CX layers on the mapped register."""
        from qiskit.circuit.library import real_amplitudes

        return real_amplitudes(context.num_qubits, **self.model_dump())


build_real_amplitudes = RealAmplitudesOptions.register("real_amplitudes")


class ExcitationPreservingOptions(FixedCircuitAnsatz):
    """Number-conserving layers for Jordan-Wigner occupation qubits.

    Separate spin blocks preserve alpha/beta populations by default, with one
    controlled phase between matching alpha/beta orbitals after each layer to
    correlate the spins. Disabling ``preserve_spin`` uses a single block, allowing
    spin transfer while preserving electron number. Neither mode guarantees S².
    """

    reps: int = Field(2, ge=1, strict=True)
    mode: Literal["iswap", "fsim"] = "iswap"
    entanglement: Entanglement = "linear"
    preserve_spin: bool = True
    skip_final_rotation_layer: bool = False

    @staticmethod
    def check_mapping(selection: QiskitOptions) -> None:
        """Only occupation qubits preserve electron counts under exchange layers."""
        if selection.mapper.name != "jordan_wigner":
            raise ConfigError(
                "qiskit excitation_preserving requires unreduced Jordan-Wigner mapping"
            )

    def layers(self, context: ElectronicStructureContext) -> QuantumCircuit:
        """Build spin-resolved or total-number-conserving layers on occupation qubits."""
        from qiskit import QuantumCircuit
        from qiskit.circuit import Parameter
        from qiskit.circuit.library import excitation_preserving
        from qiskit_nature.second_q.mappers import JordanWignerMapper

        if not isinstance(context.mapper, JordanWignerMapper) or context.num_qubits != (
            2 * context.num_spatial_orbitals
        ):
            raise ConfigError(
                "qiskit excitation_preserving requires unreduced Jordan-Wigner mapping"
            )
        circuit = QuantumCircuit(context.num_qubits)
        width = context.num_spatial_orbitals if self.preserve_spin else context.num_qubits
        for repetition in range(self.reps):
            for offset in range(0, context.num_qubits, width):
                layer = excitation_preserving(
                    width,
                    mode=self.mode,
                    entanglement=self.entanglement,
                    reps=1,
                    skip_final_rotation_layer=self.skip_final_rotation_layer,
                    parameter_prefix=f"theta_{repetition}_{offset}",
                )
                circuit.compose(layer, qubits=range(offset, offset + width), inplace=True)
            if self.preserve_spin:
                for orbital in range(width):
                    circuit.cp(Parameter(f"phi_{repetition}_{orbital}"), orbital, orbital + width)
        return circuit


build_excitation_preserving = ExcitationPreservingOptions.register(
    "excitation_preserving", check_selection=ExcitationPreservingOptions.check_mapping
)
