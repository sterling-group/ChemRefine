"""Offline cross-study comparisons, conformer populations and supporting information."""

from __future__ import annotations

import csv
import io
import math
from functools import lru_cache
from typing import Annotated, Any, Literal

from pydantic import Field

from chemrefine import remote_wire as wire
from chemrefine.catalog import Catalog, default_root
from chemrefine.catalog_models import Observation, ResultManifest, Stage, canonical
from chemrefine.errors import ConfigError
from chemrefine.gui import alignment, reaction
from chemrefine.quantities import HARTREE_TO_KCALMOL, boltzmann_weights

Row = dict[str, Any]
Energy = Literal["energy_hartree", "gibbs_hartree", "enthalpy_hartree", "energy_zpe_hartree"]
Name = Annotated[str, Field(min_length=1, max_length=80, pattern=r"^[^\x00-\x1f]+$")]


class Selection(wire.Record):
    """One step in one immutable archive revision."""

    revision: wire.Digest
    step: int = Field(ge=1, le=1_000_000)

    def resolve(self, lookup: reaction.Lookup) -> tuple[ResultManifest, Stage]:
        """Reopen the archive on the server, without trusting browser energies."""
        run = lookup(self.revision)
        if self.step > len(run.steps):
            raise ConfigError("Select an existing step in this revision.")
        return run, run.steps[self.step - 1]


class Conformers(Selection):
    """The user explicitly verifies atom correspondence before any RMSD assignment."""

    field: Energy
    cutoff: float = Field(ge=0.001, le=10, allow_inf_nan=False)
    temperature: float = Field(ge=1, le=10000, allow_inf_nan=False)
    order_confirmed: bool


class Comparison(Selection):
    """The reference is always a signed energy difference in kcal/mol."""

    case: Name
    column: Name
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    reference: float = Field(allow_inf_nan=False, ge=-1e7, le=1e7)
    citation: str = Field(min_length=1, max_length=512, pattern=r"^[^\x00-\x1f]+$")


class Benchmark(wire.Record):
    """A sparse benchmark on one energy field, with traceable references."""

    field: Energy
    rows: list[Comparison] = Field(min_length=1, max_length=100)
    confirmed: bool


def _energy(stage: Stage, i: int, field: Energy) -> float | None:
    """Include only evaluated energies that have no failure flags."""
    row = stage.observations[i]
    if (
        stage.passthrough
        or (stage.evaluated is not None and i not in stage.evaluated)
        or row.converged is False
        or row.terminated_normally is False
    ):
        return None
    v = getattr(row, field)
    if v is None or not math.isfinite(v) or abs(v) > 1e10:
        return None
    return float(v)


def _unknown(row: Observation) -> bool:
    """Distinguish incomplete evidence from a successful calculation."""
    return row.converged is None or row.terminated_normally is None


def _pair(step: Stage, item: Comparison, field: Energy) -> tuple[float, tuple[Any, ...], bool]:
    """Require commensurate stationary records before calculating within-step differences."""
    if item.start == item.end or max(item.start, item.end) >= len(step.observations):
        raise ConfigError("Choose two different observations from one archived step.")
    a, b = step.observations[item.start], step.observations[item.end]

    def composition(row: Observation) -> tuple[Any, ...]:
        """Compare element and isotope multisets independently of row order."""
        return tuple(sorted(zip(row.symbols, row.isotopes or (0,) * len(row.symbols), strict=True)))

    first, last = _energy(step, item.start, field), _energy(step, item.end, field)
    if first is None or last is None:
        raise ConfigError(
            "Choose two evaluated energies in the selected field without failure flags."
        )
    if (
        composition(a) != composition(b)
        or any(a.pbc)
        or any(b.pbc)
        or a.cell_angstrom is not None
        or b.cell_angstrom is not None
    ):
        raise ConfigError("Each pair needs the same isolated elemental and isotope composition.")
    change = (last - first) * HARTREE_TO_KCALMOL
    return change, (composition(a), step.charge, step.multiplicity), _unknown(a) or _unknown(b)


def benchmark(spec: Benchmark) -> Row:
    """Return signed errors and column summaries over the actual reported cases."""
    if not spec.confirmed:
        raise ConfigError("Check the references, state assignments and matching conditions first.")
    lookup = lru_cache(maxsize=4)(Catalog(default_root()).get)
    cases: dict[str, tuple[Any, ...]] = {}
    columns: dict[str, tuple[Any, ...]] = {}
    errors: dict[str, list[float]] = {}
    rows: list[Row] = []
    seen: set[tuple[str, str]] = set()
    for item in spec.rows:
        case, column, citation = item.case.strip(), item.column.strip(), item.citation.strip()
        if not case or not column or not citation or (case, column) in seen:
            raise ConfigError("Use one row per case and method, with a reference source.")
        seen.add((case, column))
        run, stage = item.resolve(lookup)
        value, system, unknown = _pair(stage, item, spec.field)
        key = (*system, item.reference, citation)
        method = (stage.engine, stage.algorithm, stage.basis, stage.xc, stage.operation)
        if cases.setdefault(case, key) != key:
            raise ConfigError("A case needs one reference, citation, composition, charge and spin.")
        if columns.setdefault(column, method) != method:
            raise ConfigError("Use distinct columns for different methods or engines.")
        error = value - item.reference
        errors.setdefault(column, []).append(error)
        rows.append(
            {
                **item.model_dump(),
                "case": case,
                "column": column,
                "citation": citation,
                "label": run.label,
                "fingerprint": stage.fingerprint,
                "method": method,
                "change": value,
                "error": error,
                "unconfirmed": unknown,
            }
        )
    summaries = [
        {
            "column": name,
            "count": len(v),
            "mae": sum(map(abs, v)) / len(v),
            "rmse": math.sqrt(sum(e * e for e in v) / len(v)),
            "bias": sum(v) / len(v),
        }
        for name, v in errors.items()
    ]
    return {
        "field": spec.field,
        "rows": rows,
        "cases": list(cases),
        "summaries": summaries,
        "max_error": max(abs(r["error"]) for r in rows),
        "unit": "kcal/mol",
    }


def cluster(spec: Conformers) -> Row:
    """Group by nearest lower-energy representative and normalize over representatives."""
    if not spec.order_confirmed:
        raise ConfigError("Verify that these are conformers with corresponding rows first.")
    run, stage = spec.resolve(Catalog(default_root()).get)
    if len(stage.observations) > 128 or sum(len(row.symbols) for row in stage.observations) > 25000:
        raise ConfigError("Choose a step with up to 128 observations and 25,000 total atoms.")
    ranked = []
    for i, row in enumerate(stage.observations):
        value = _energy(stage, i, spec.field)
        if value is not None and not row.imaginary_freqs:
            ranked.append((value, i))
    if not ranked:
        raise ConfigError(
            "No evaluated energies remain after excluding failures and imaginary modes."
        )
    ranked.sort()
    first = stage.observations[ranked[0][1]]
    if any(first.pbc) or first.cell_angstrom is not None or len(first.symbols) > 1500:
        raise ConfigError("Compare isolated structures with up to 1,500 atoms.")
    mapping = list(range(1, len(first.symbols) + 1))
    reps: list[Row] = []
    members = []
    for energy, i in ranked:
        row = stage.observations[i]
        if row.symbols != first.symbols or (row.isotopes or (0,) * len(row.symbols)) != (
            first.isotopes or (0,) * len(first.symbols)
        ):
            raise ConfigError("Conformers need the same atom order, elements and isotope labels.")
        distances = [
            alignment.align(stage.observations[r["index"]], row, mapping=mapping)["rmsd"]
            for r in reps
        ]
        rmsd = min(distances, default=math.inf)
        relative = (energy - ranked[0][0]) * HARTREE_TO_KCALMOL
        if rmsd > spec.cutoff:
            rmsd = 0.0
            j = len(reps)
            reps.append({"index": i, "id": row.structure_id, "relative": relative, "count": 0})
        else:
            j = distances.index(rmsd)
        reps[j]["count"] += 1
        members.append(
            {
                "index": i,
                "id": row.structure_id,
                "cluster": j + 1,
                "rmsd": rmsd,
                "relative": relative,
                "energy": energy,
                "unconfirmed": _unknown(row) or row.imaginary_freqs is None,
            }
        )
    probabilities = boltzmann_weights([r["relative"] for r in reps], spec.temperature)
    for r, w in zip(reps, probabilities, strict=True):
        r["percent"] = float(w) * 100
    return {
        "settings": spec.model_dump(),
        "label": run.label,
        "clusters": reps,
        "members": members,
        "omitted": len(stage.observations) - len(members),
        "unit": "kcal/mol",
    }


def supporting(spec: Selection, notes: list[Row]) -> dict[str, bytes]:
    """Export archived values verbatim, never fabricate methods or literature citations."""
    run, step = spec.resolve(Catalog(default_root()).get)
    if len(step.observations) > 2000 or sum(len(r.symbols) for r in step.observations) > 100000:
        raise ConfigError("Reduce the step to 2,000 structures and 100,000 atoms for export.")
    text = [
        run.label,
        "Supporting information",
        f"Producer: {run.producer}",
        f"ChemRefine {run.chemrefine_version} · {run.evidence} evidence",
        f"Run {run.run_id} · step {step.number}",
        f"Revision {run.revision}",
        f"Step fingerprint {step.fingerprint}",
        "",
        "Recorded methods",
        f"Engine: {step.engine}",
        f"Operation: {step.operation or 'unrecorded'}",
        f"Algorithm: {step.algorithm or 'unrecorded'}",
        f"Functional: {step.xc or 'unrecorded'}",
        f"Basis: {step.basis or 'unrecorded'}",
        f"Charge: {step.charge}   Multiplicity: {step.multiplicity}",
        "Check all settings, solvent, temperature and references against the original records.",
        "Energy columns are absolute Hartree. Missing or failed values are blank.",
        "Coordinates are in angstrom. Check isotopes and atom IDs in evidence.json.",
        "",
        "Research notebook and user-supplied citations",
    ]
    for entry in notes:
        text.extend(["", entry["date"], entry["title"], entry["text"], entry["citation"]])
    if not notes:
        text.append("No notes or citations supplied.")
    xyz = []
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    fields: list[Energy] = [
        "energy_hartree",
        "gibbs_hartree",
        "enthalpy_hartree",
        "energy_zpe_hartree",
    ]
    writer.writerow(["frame", "evaluated", "converged", "terminated_normally", *fields])
    for i, row in enumerate(step.observations):
        if any(row.pbc) or row.cell_angstrom is not None:
            raise ConfigError("The supporting XYZ export accepts only isolated molecules.")
        xyz.extend(
            [
                str(len(row.symbols)),
                f"frame={i + 1} charge={step.charge} "
                f"multiplicity={step.multiplicity} units=angstrom",
            ]
        )
        xyz.extend(
            " ".join([s, *map(repr, p)])
            for s, p in zip(row.symbols, row.positions_angstrom, strict=True)
        )
        writer.writerow(
            [
                i + 1,
                not step.passthrough and (step.evaluated is None or i in step.evaluated),
                row.converged,
                row.terminated_normally,
                *[_energy(step, i, k) for k in fields],
            ]
        )
    evidence = {
        "version": "chemrefine.supporting/1",
        "source": spec.model_dump(),
        "summary": run.summary(),
        "step": step.model_dump(mode="json"),
        "notes": notes,
    }
    return {
        "methods.txt": ("\n".join(text) + "\n").encode(),
        "energies.csv": buf.getvalue().encode(),
        "structures.xyz": ("\n".join(xyz) + "\n").encode(),
        "evidence.json": canonical(evidence),
    }
