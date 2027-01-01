"""Validate one derivative calculation against its ordered inputs and energy table."""

from __future__ import annotations

import json
import math
import os
import stat
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Literal, Self

import numpy as np
import yaml
from ase import Atoms
from ase.data import atomic_numbers
from pydantic import Field, FiniteFloat, TypeAdapter, model_validator

from chemrefine import compute, input_tree
from chemrefine import remote_wire as wire
from chemrefine.config import Config
from chemrefine.errors import ConfigError, WriteRefusedError
from chemrefine.scientific.inputs import iter_frames

_LIMIT = 1024**2
_Vector = tuple[FiniteFloat, FiniteFloat, FiniteFloat]
_Matrix = tuple[_Vector, ...]
_GEOMETRY = TypeAdapter(tuple[tuple[str, _Vector], ...])
_COORDS = TypeAdapter(_Matrix)
_FIELDS = {
    "gradient": set(),
    "optimize": {"steps"},
    "frequencies": {"frequencies_cm1", "normal_modes"},
}


def _mode_count(symbols: tuple[str, ...], positions: _Matrix) -> int:
    """Remove three translations and two or three rotations from Cartesian motion."""
    from scipy.constants import atomic_mass, h

    count = len(symbols)
    if count < 2:
        raise ValueError("Vibrations require at least two atoms.")
    # The principal moments are in u Å². A linear rotor has A > 1e8 GHz
    # and |B - C| < 1e-3 GHz, including a vanishing first moment.
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        a, b, c = Atoms(symbols, positions=positions).get_moments_of_inertia()
        factor = h / (8 * math.pi**2 * atomic_mass * 1e-20) * 1e-9
        linear = a < factor / 1e8 and abs(factor / b - factor / c) < 1e-3
    return 3 * count - (5 if linear else 6)


class CalculationData(wire.Record):
    """One converged result in atom order. Negative frequencies denote imaginary modes."""

    operation: Literal["gradient", "optimize", "frequencies"]
    symbols: tuple[str, ...]
    positions_angstrom: _Matrix
    energy_hartree: FiniteFloat
    converged: bool
    gradient_hartree_per_bohr: _Matrix
    engine_version: str = Field(pattern=r"^[0-9][a-zA-Z0-9.+_-]{0,79}$")
    steps: int | None = Field(default=None, ge=0, exclude_if=lambda value: value is None)
    frequencies_cm1: tuple[FiniteFloat, ...] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    normal_modes: tuple[_Matrix, ...] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def check_arrays(self) -> Self:
        """Require exactly the fields and atom-indexed shapes of this operation."""
        n = len(self.symbols)
        if (
            not self.converged
            or not n
            or any(not atomic_numbers.get(s) for s in self.symbols)
            or len(self.positions_angstrom) != n
            or len(set(self.positions_angstrom)) != n
            or len(self.gradient_hartree_per_bohr) != n
        ):
            raise ValueError("Expected converged, distinct atoms with one gradient per atom.")
        optional = {"steps", "frequencies_cm1", "normal_modes"}
        if self.model_fields_set & optional != _FIELDS[self.operation]:
            raise ValueError("Unexpected or missing operation-specific fields.")
        if self.operation == "optimize" and self.steps is None:
            raise ValueError("Missing optimization step count.")
        if self.operation == "frequencies":
            count = _mode_count(self.symbols, self.positions_angstrom)
            if (
                self.frequencies_cm1 is None
                or self.normal_modes is None
                or len(self.frequencies_cm1) != count
                or len(self.normal_modes) != count
                or any(
                    len(mode) != n or not any(any(row) for row in mode)
                    for mode in self.normal_modes
                )
            ):
                raise ValueError("Expected one nonzero displacement matrix per vibration.")
        return self


def _read(folder: Path, *parts: str, limit: int = _LIMIT) -> bytes:
    """Pin each path component and reject linked, oversized or changing files."""
    with ExitStack() as stack:
        parent = stack.enter_context(input_tree.directory(folder))
        for name in parts[:-1]:
            parent = stack.enter_context(input_tree.directory(Path(name), parent))
        with input_tree.file(parent, parts[-1]) as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > limit:
                raise ValueError
            raw = stream.read(info.st_size + 1)
            if len(raw) != info.st_size:
                raise ValueError
            return raw


def load_data(
    folder: Path,
    *,
    operation: str,
    symbols: tuple[str, ...],
    positions_angstrom: tuple[tuple[float, float, float], ...],
    energy_hartree: float,
    max_steps: int = 100,
    gradient_tolerance: float = 0.0003,
) -> CalculationData:
    """Check the report against independent inputs. Only optimization moves the atoms."""
    try:
        raw = _read(folder, "outputs", "step1", "0", "calculation.json")
        obj = compute.decode_object(raw)
        result = CalculationData.model_validate_json(json.dumps(obj, allow_nan=False))
        positions = _COORDS.validate_python(positions_angstrom, strict=True)
        if (
            result.operation != operation
            or result.symbols != symbols
            or len(positions) != len(symbols)
            or len(set(positions)) != len(symbols)
            or type(energy_hartree) not in (int, float)
            or not math.isclose(result.energy_hartree, energy_hartree, rel_tol=0, abs_tol=1e-11)
        ):
            raise ValueError
        if operation == "optimize":
            if (
                result.steps is None
                or type(max_steps) is not int
                or result.steps > max_steps
                or type(gradient_tolerance) not in (float, int)
                or not math.isfinite(gradient_tolerance)
                or gradient_tolerance <= 0
                or any(
                    math.hypot(*g) > gradient_tolerance for g in result.gradient_hartree_per_bohr
                )
            ):
                raise ValueError
        elif result.positions_angstrom != positions:
            raise ValueError
        return result
    except (
        OSError,
        ValueError,
        ArithmeticError,
        RecursionError,
        np.linalg.LinAlgError,
        WriteRefusedError,
        ConfigError,
    ):
        raise ConfigError(
            "Invalid calculation data or inconsistent geometry, energy or convergence."
        ) from None


class _StudyLoader(yaml.SafeLoader):
    """Reject repeated keys when reading the normalized study."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        """Reject repeated fields in normalized calculation input."""
        mapping = super().construct_mapping(node, deep)
        if len(mapping) != len(node.value):
            raise ValueError
        return mapping


def load_study_data(folder: Path, *, energy_hartree: float) -> CalculationData:
    """Bind a collected report to its normalized single-step configuration and XYZ."""
    try:
        raw = _read(folder, "input.yaml", limit=256 * 1024)
        if any(isinstance(token, yaml.tokens.AliasToken) for token in yaml.scan(raw)):
            raise ValueError
        loader = _StudyLoader(raw)
        try:
            cfg = Config.model_validate(loader.get_single_data())
        finally:
            loader.dispose()
        (step,) = cfg.steps
        if (
            cfg.input != Path("step1.xyz")
            or step.step != 1
            or step.operation not in _FIELDS
            or not step.options
        ):
            raise ValueError
        extra = step.options["extra"]
        geometry = _GEOMETRY.validate_json(
            json.dumps(extra["geometry_angstrom"], allow_nan=False), strict=True
        )
        (frame,) = iter_frames("step1.xyz", _read(folder, "step1.xyz"))
        if geometry != tuple(zip(frame.symbols, frame.positions_angstrom, strict=True)):
            raise ValueError
        frame.require_isolated(
            charge=cfg.charge if step.charge is None else step.charge,
            multiplicity=cfg.multiplicity if step.multiplicity is None else step.multiplicity,
        )
        optimize = step.operation == "optimize"
        return load_data(
            folder,
            operation=step.operation,
            symbols=frame.symbols,
            positions_angstrom=frame.positions_angstrom,
            energy_hartree=energy_hartree,
            max_steps=extra["max_steps"] if optimize else 100,
            gradient_tolerance=extra["gradient_tolerance"] if optimize else 0.0003,
        )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        ArithmeticError,
        RuntimeError,
        WriteRefusedError,
        yaml.YAMLError,
    ):
        raise ConfigError("Invalid normalized calculation study or XYZ geometry.") from None
