"""Build relative reaction profiles from immutable, explicitly selected observations."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from chemrefine.catalog_models import Digest, Observation, ResultManifest, Stage
from chemrefine.errors import ConfigError
from chemrefine.quantities import HARTREE_TO_KCALMOL, HARTREE_TO_KJMOL

Lookup = Callable[[str], ResultManifest]
Row = dict[str, Any]
FIELDS = {
    "energy_hartree": "ΔE",
    "gibbs_hartree": "ΔG",
    "enthalpy_hartree": "ΔH",
    "energy_zpe_hartree": "ΔE + ZPE",
}
UNITS = {
    "ha": ("Ha", 1.0),
    "kcal": ("kcal/mol", HARTREE_TO_KCALMOL),
    "kj": ("kJ/mol", HARTREE_TO_KJMOL),
}


class FigureInput(BaseModel):
    """Accept plain, bounded fields only, with no expressions or file paths."""

    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    @field_validator("name", "title", "label", check_fields=False)
    @classmethod
    def readable(cls, value: str) -> str:
        """Disallow invisible and multiline labels in figures and notes."""
        if not value.isprintable() or not value.strip():
            raise ValueError("Use a visible label.")
        return value.strip()


class Pick(FigureInput):
    """An occurrence is unique within a revision, step and zero-based row."""

    revision: Digest
    step: int = Field(ge=1)
    index: int = Field(ge=0)

    def read(self, lookup: Lookup) -> tuple[ResultManifest, Stage, Observation]:
        """Resolve a reference afresh without accepting client-supplied chemistry."""
        result = lookup(self.revision)
        try:
            stage = result.steps[self.step - 1]
            row = stage.observations[self.index]
        except IndexError:
            raise ConfigError("Select a step and observation present in this archive.") from None
        return result, stage, row


class Level(Pick):
    """A role and short annotation chosen by the researcher."""

    label: str = Field(min_length=1, max_length=18)
    role: Literal["reactant", "intermediate", "ts", "product"]


class Pathway(FigureInput):
    """Ordered states, independent of archive ordering."""

    name: str = Field(min_length=1, max_length=24)
    points: list[Level] = Field(min_length=1, max_length=12)


class Reaction(FigureInput):
    """Plot up to three related pathways with a shared or per-path zero."""

    kind: Literal["reaction"]
    title: str = Field(min_length=1, max_length=60)
    field: Literal["energy_hartree", "gibbs_hartree", "enthalpy_hartree", "energy_zpe_hartree"]
    unit: Literal["ha", "kcal", "kj"]
    reference: Literal["first", "each"]
    paths: list[Pathway] = Field(min_length=1, max_length=3)
    reviewed_steps: bool = False


def _composition(stage: Stage, row: Observation) -> tuple[Any, ...]:
    """Match isotopes even when the input order changes."""
    atoms = sorted(zip(row.symbols, row.isotopes or (0,) * len(row.symbols), strict=True))
    return (atoms, stage.charge, stage.multiplicity, row.pbc, row.cell_angstrom)


def _method(stage: Stage) -> tuple[Any, ...]:
    """Keep explicit method differences separate from step identity."""
    return stage.engine, stage.algorithm, stage.basis, stage.xc


def _energy(req: Reaction, level: Level, stage: Stage, row: Observation, label: str) -> float:
    """Never use carried, failed, nonfinite or uncomputed energies."""
    if stage.passthrough or (stage.evaluated is not None and level.index not in stage.evaluated):
        raise ConfigError(f"{label} was not evaluated in this step.")
    if row.converged is False or row.terminated_normally is False:
        raise ConfigError(f"{label} did not converge or terminate normally.")
    value = getattr(row, req.field)
    if value is None or not math.isfinite(value):
        raise ConfigError(
            f"{label} has no recorded value for this energy."
            " Choose another energy or remove this state."
        )
    return float(value)


def _notes(level: Level, row: Observation) -> list[str]:
    """Flag missing evidence without inferring a transition state from its label."""
    notes = []
    if row.converged is None or row.terminated_normally is None:
        notes.append("Convergence or normal termination is unconfirmed.")
    imaginary = row.imaginary_freqs
    if level.role == "ts":
        if imaginary is None or len(imaginary) != 1 or imaginary[0][1] >= 0:
            notes.append("Expected one recorded imaginary frequency for a transition state.")
        else:
            notes.append("Check that the imaginary mode follows the intended reaction coordinate.")
    elif imaginary:
        notes.append("Imaginary modes are recorded for a proposed minimum.")
    return notes


def profile(req: Reaction, lookup: Lookup) -> Row:
    """Calculate signed energy differences, always taking the zero from observed data."""
    unit, factor = UNITS[req.unit]
    warnings: list[str] = []
    if req.field != "energy_hartree":
        warnings.append(
            "Confirm matching corrections and thermodynamic conditions,"
            " including temperature and standard state."
        )
    if req.reference == "each" and len(req.paths) > 1:
        warnings.append("Paths have separate zeros. Compare changes within each path.")
    paths = []
    ref: tuple[Stage, Observation, float] | None = None
    for path in req.paths:
        if req.reference == "each":
            ref = None
        points: list[Row] = []
        if path.points[0].role != "reactant" or path.points[-1].role != "product":
            warnings.append(
                f"{path.name} is incomplete. Start with a reactant and end with a product."
            )
        for i, level in enumerate(path.points):
            label = f"{path.name} · {level.label}"
            manifest, stage, row = level.read(lookup)
            energy = _energy(req, level, stage, row, label)
            if ref is None:
                ref = stage, row, energy
            first, initial, zero = ref
            if _composition(stage, row) != _composition(first, initial):
                raise ConfigError(
                    f"{label} has a different composition, isotope, charge, spin or cell"
                    " from the reference."
                )
            if _method(stage) != _method(first):
                raise ConfigError(
                    f"{label} uses different software or method settings from the reference."
                )
            notes = _notes(level, row)
            if (stage.fingerprint, stage.operation) != (first.fingerprint, first.operation):
                if not req.reviewed_steps:
                    raise ConfigError(
                        f"{label} has a different step fingerprint or operation."
                        " Review the method, solvent and conditions before comparing steps."
                    )
                notes.append(
                    "Step settings differ from the reference. Comparison enabled by the user."
                )
            if not (stage.algorithm or stage.xc):
                notes.append("Method metadata is incomplete.")
            value = (energy - zero) * factor
            if not math.isfinite(value) or abs(value) > 1e12:
                raise ConfigError("Energy range is outside the figure limits.")
            previous = points[-1] if i else None
            barrier = None
            if level.role == "ts":
                if previous and previous["role"] in ("reactant", "intermediate"):
                    barrier = (energy - previous["raw_hartree"]) * factor
                    if barrier < 0:
                        notes.append(
                            "The proposed transition state lies below the preceding minimum."
                        )
                else:
                    notes.append("A forward barrier needs a preceding reactant or intermediate.")
            points.append(
                dict(
                    **level.model_dump(),
                    structure_id=row.structure_id,
                    run_id=manifest.run_id,
                    evidence=manifest.evidence,
                    engine=stage.engine,
                    operation=stage.operation,
                    fingerprint=stage.fingerprint,
                    basis=stage.basis,
                    xc=stage.xc,
                    algorithm=stage.algorithm,
                    charge=stage.charge,
                    multiplicity=stage.multiplicity,
                    converged=row.converged,
                    terminated_normally=row.terminated_normally,
                    imaginary_freqs=row.imaginary_freqs,
                    raw_hartree=energy,
                    value=value,
                    barrier=barrier,
                    notes=notes,
                )
            )
            warnings.extend(f"{label} · {w}" for w in notes)
        net = None
        if len(points) > 1 and points[0]["role"] == "reactant" and points[-1]["role"] == "product":
            net = (points[-1]["raw_hartree"] - points[0]["raw_hartree"]) * factor
        paths.append({"name": path.name, "points": points, "net": net})
    return {
        "title": req.title,
        "axis": f"{FIELDS[req.field]} ({unit})",
        "field": req.field,
        "unit": unit,
        "reference": req.reference,
        "paths": paths,
        "warnings": warnings,
    }
