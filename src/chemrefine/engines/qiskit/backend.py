"""Select the worker environment and track scientific inputs for Qiskit operations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from chemrefine.engines._input_files import TypedInputReference
from chemrefine.engines.api import BackendRequirement
from chemrefine.errors import ConfigError


@dataclass(frozen=True)
class BackendProfile:
    """One installable environment and the provider extras it includes."""

    requirement: BackendRequirement
    includes: frozenset[str] = frozenset()


class BackendProfileRegistry:
    """Resolve required providers to the smallest declared compatible environment."""

    def __init__(self) -> None:
        self._profiles: dict[str, BackendProfile] = {}

    def register(
        self, requirement: BackendRequirement, *, includes: frozenset[str] = frozenset()
    ) -> None:
        """Declare a profile; referenced profiles may register before or after it."""
        if requirement.extra in self._profiles:
            raise ValueError(f"quantum backend profile {requirement.extra!r} is already registered")
        self._profiles[requirement.extra] = BackendProfile(requirement, includes)

    def probes(self) -> dict[str, tuple[str, ...]]:
        """Check each included component when verifying a combined desktop environment."""
        return {
            name: tuple(
                sorted(
                    {
                        self._profiles[p].requirement.import_name
                        for p in self.provided_extras(name)
                        if p in self._profiles
                    }
                )
            )
            for name in self.names()
        }

    def names(self) -> frozenset[str]:
        """Return the installable profile extras, including combined environments."""
        return frozenset(self._profiles)

    def provided_extras(self, extra: str) -> frozenset[str]:
        """Expand included profiles transitively, rejecting cyclic declarations."""

        def visit(name: str, ancestors: frozenset[str]) -> set[str]:
            """Collect one declaration, treating an unregistered extra as a leaf."""
            if name in ancestors:
                raise ConfigError(f"cyclic quantum backend profile includes {name!r}")
            profile = self._profiles.get(name)
            result = {name}
            if profile is not None:
                for included in sorted(profile.includes):
                    result.update(visit(included, ancestors | {name}))
            return result

        return frozenset(visit(extra, frozenset()))

    def resolve(self, requirements: Iterable[BackendRequirement]) -> BackendRequirement:
        """Choose one profile; an independent custom provider can supply its own base.

        Existing third-party components may declare only a ``BackendRequirement``.
        A sole such provider remains usable and is expected to include core Qiskit;
        combining it with another provider requires an explicit shared profile.
        """
        requested = {requirement.extra: requirement for requirement in requirements}
        required = set(requested) | {"qiskit"}
        candidates: list[tuple[int, str, BackendRequirement]] = []
        for extra in sorted(self.names() | requested.keys()):
            if extra in self._profiles:
                supplied = self.provided_extras(extra)
                requirement = self._profiles[extra].requirement
            else:
                supplied = frozenset({extra, "qiskit"})
                requirement = requested[extra]
            if required <= supplied:
                candidates.append((len(supplied), extra, requirement))
        if not candidates:
            raise ConfigError(
                "qiskit selected components require incompatible managed environments: "
                f"{sorted(required)}; register a shared provider environment"
            )
        return min(candidates, key=lambda candidate: candidate[:2])[2]


BACKEND_PROFILES = BackendProfileRegistry()
BACKEND_PROFILES.register(BackendRequirement(extra="qiskit", import_name="qiskit_nature"))
BACKEND_PROFILES.register(
    BackendRequirement(extra="qiskit-aer", import_name="qiskit_aer"),
    includes=frozenset({"qiskit"}),
)
BACKEND_PROFILES.register(
    BackendRequirement(extra="qiskit-fermionic", import_name="ffsim"),
    includes=frozenset({"qiskit-aer"}),
)
BACKEND_PROFILES.register(
    BackendRequirement(extra="qiskit-resources", import_name="openfermion"),
    includes=frozenset({"qiskit"}),
)
BACKEND_PROFILES.register(
    BackendRequirement(extra="qiskit-runtime", import_name="qiskit_ibm_runtime"),
    includes=frozenset({"qiskit-aer"}),
)
BACKEND_PROFILES.register(
    BackendRequirement(extra="qiskit-cutting", import_name="qiskit_addon_cutting"),
    includes=frozenset({"qiskit-aer"}),
)
BACKEND_PROFILES.register(
    BackendRequirement(extra="qiskit-rdm", import_name="cvxpy"),
    includes=frozenset({"qiskit"}),
)
BACKEND_PROFILES.register(
    BackendRequirement(extra="qiskit-toolkit", import_name="qiskit_ibm_runtime"),
    includes=frozenset({"qiskit-fermionic", "qiskit-runtime", "qiskit-cutting", "qiskit-rdm"}),
)


def input_payloads(path: Path, file_format: str | None) -> dict[str, Path]:
    """Resolve the files bound by a native descriptor; a raw circuit has none."""
    if file_format == "quantum_bundle":
        from chemrefine.engines.qiskit.artifacts.bundles import bundle_dependencies

        return bundle_dependencies(path)
    if file_format == "quantum_circuit":
        from chemrefine.engines.qiskit.artifacts.circuit_io import circuit_input_dependencies

        return circuit_input_dependencies(path)
    return {}


class QiskitInputs(ABC):
    """Apply ChemRefine's file capabilities to the selected Qiskit input model."""

    @abstractmethod
    def input_references(self, options: Mapping[str, Any]) -> tuple[TypedInputReference, ...]:
        """Locate file-valued options and identify the format of each file."""

    def input_file_options(self, options: Mapping[str, Any]) -> tuple[tuple[str | int, ...], ...]:
        """Expose the option locations ChemRefine resolves relative to the workflow."""
        return tuple(reference.location for reference in self.input_references(options))

    def input_file_dependencies(
        self, options: Mapping[str, Any], files: Mapping[str, Path]
    ) -> Mapping[str, Path]:
        """Fingerprint bundle and circuit payloads alongside their descriptors."""
        from chemrefine.input_files import option_pointer

        dependencies = {}
        for reference in self.input_references(options):
            pointer = option_pointer(reference.location)
            if pointer in files:
                for key, payload in input_payloads(files[pointer], reference.file_format).items():
                    dependencies[f"{pointer.lstrip('/')}/{key}"] = payload
        return dependencies


class QiskitBackend:
    """Expose all installable providers and resolve molecular worker requirements."""

    def backend_requirement(self, options: Mapping[str, Any] | None) -> BackendRequirement:
        """Select one worker environment containing every consumed optional component."""
        from chemrefine.engines.qiskit.options import QiskitOptions
        from chemrefine.engines.qiskit.registry import REGISTRIES, consumed_component_categories
        from chemrefine.engines.qiskit.workflow import validate_options

        resolved = QiskitOptions.from_raw(options)
        validate_options(resolved)
        categories = consumed_component_categories(resolved)
        selections = resolved.component_selections()
        requirements = [
            requirement
            for category in categories
            if (
                requirement := REGISTRIES[category]
                .spec(selections[category].name)
                .backend_requirement
            )
            is not None
        ]
        return BACKEND_PROFILES.resolve(requirements)

    @staticmethod
    def backend_probes() -> dict[str, tuple[str, ...]]:
        """Provide the desktop with provider-owned import checks."""
        return BACKEND_PROFILES.probes()

    def backend_extras(self) -> frozenset[str]:
        """Return core Qiskit plus provider extras declared by all component registries."""
        from chemrefine.engines.qiskit.experiment import EXPERIMENTS
        from chemrefine.engines.qiskit.registry import REGISTRIES

        extras = set(BACKEND_PROFILES.names())
        extras.update(
            requirement.extra
            for registry in (*REGISTRIES.values(), EXPERIMENTS)
            for name in registry.names()
            if (requirement := registry.spec(name).backend_requirement) is not None
        )
        return frozenset(extras)
