"""Qiskit worker environments and the native inputs shared by both engine kinds."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from chemrefine.engines._input_files import TypedInputReference
from chemrefine.engines.api import BackendRequirement
from chemrefine.engines.qiskit.profiles import BACKEND_PROFILES


def input_payloads(path: Path, file_format: str | None) -> dict[str, Path]:
    """Resolve the files bound by a native descriptor; a raw circuit has none."""
    if file_format == "quantum_bundle":
        from chemrefine.engines.qiskit.bundles import bundle_dependencies

        return bundle_dependencies(path)
    if file_format == "quantum_circuit":
        from chemrefine.engines.qiskit.circuit_io import circuit_input_dependencies

        return circuit_input_dependencies(path)
    return {}


class QiskitInputs(ABC):
    """Apply ChemRefine's file capabilities to either engine's selected input model."""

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
    """Mixin declaring the managed environment required by Qiskit engines."""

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

    def backend_extras(self) -> frozenset[str]:
        """Return core Qiskit plus provider extras declared by all component registries."""
        from chemrefine.engines.qiskit.registry import REGISTRIES

        extras = set(BACKEND_PROFILES.names())
        extras.update(
            requirement.extra
            for registry in REGISTRIES.values()
            for name in registry.names()
            if (requirement := registry.spec(name).backend_requirement) is not None
        )
        return frozenset(extras)
