"""Qiskit component input declarations and the files referenced by quantum artifacts.

Molecular calculations and report jobs share this SDK-free inspection. The engine
declares paths and payload formats here. ChemRefine resolves and fingerprints them
using the same file hooks available to every engine.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from chemrefine.errors import ConfigError


@dataclass(frozen=True)
class TypedInputReference:
    """A logical option location and its explicitly declared optional file format."""

    location: tuple[str | int, ...]
    file_format: str | None = None


def typed_input_references(
    model: BaseModel, *, prefix: tuple[str | int, ...] = ()
) -> tuple[TypedInputReference, ...]:
    """Discover nested models, selected union branches and declared filename containers.

    Mark a string field, or a list/tuple/dictionary of strings, with
    ``json_schema_extra={"input_file": True}``. An optional ``file_format`` describes
    its parser. Unmarked strings are never interpreted as paths. ``None`` disables
    an optional reference. File-bearing fields and their model ancestors must be
    explicitly supplied and unaliased so locations match the original option mapping.
    """
    references: list[TypedInputReference] = []
    active: set[int] = set()

    def walk(
        value: Any,
        location: tuple[str | int, ...],
        *,
        declared: bool = False,
        file_format: str | None = None,
    ) -> None:
        """Visit actual validated values, preserving dictionary keys and list indices."""
        if value is None:
            return
        if declared and isinstance(value, (str, Path)):
            if not str(value).strip():
                raise ConfigError("declared input filenames must be nonempty")
            references.append(TypedInputReference(location, file_format))
            return
        structured = isinstance(value, (BaseModel, Mapping, Sequence)) and not isinstance(
            value, (str, bytes, bytearray)
        )
        if not structured:
            if declared:
                raise ConfigError("declared input files require filenames or filename containers")
            return
        if id(value) in active:
            raise ConfigError("typed input references cannot contain cyclic option values")
        if len(location) > 64:
            raise ConfigError("typed input reference nesting exceeds 64 option levels")
        active.add(id(value))
        if isinstance(value, BaseModel):
            if declared:
                raise ConfigError("mark file fields inside nested models, not the model itself")
            for name, field in type(value).model_fields.items():
                extra = field.json_schema_extra
                marked = isinstance(extra, dict) and extra.get("input_file") is True
                format_name = (
                    extra.get("file_format") if isinstance(extra, dict) and marked else None
                )
                if format_name is not None and (
                    not isinstance(format_name, str) or not format_name.strip()
                ):
                    raise ConfigError("input file formats must be nonempty names")
                before = len(references)
                walk(
                    getattr(value, name),
                    (*location, name),
                    declared=marked,
                    file_format=format_name,
                )
                if len(references) > before:
                    if name not in value.model_fields_set:
                        raise ConfigError(
                            "file-bearing option fields must be supplied explicitly; "
                            f"defaulted field {name!r} is missing from the input options"
                        )
                    aliases = (field.alias, field.validation_alias, field.serialization_alias)
                    if any(alias is not None and alias != name for alias in aliases):
                        raise ConfigError(
                            "file-bearing option fields require canonical names; "
                            f"aliased field {name!r} is not supported"
                        )
        elif isinstance(value, Mapping):
            for key, item in value.items():
                if not isinstance(key, str):
                    raise ConfigError("typed input option dictionaries require string keys")
                walk(item, (*location, key), declared=declared, file_format=file_format)
        else:
            for index, item in enumerate(value):
                walk(item, (*location, index), declared=declared, file_format=file_format)
        active.remove(id(value))

    walk(model, prefix)
    return tuple(references)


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
