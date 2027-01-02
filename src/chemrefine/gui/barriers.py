"""Direct competing paths from verified Results plus explicit thermochemistry evidence.

The catalog stores Gibbs energies but no structured temperature, solvent or standard
state. Require a cited declaration for each occurrence and retain the distinction
between archived evidence and those declarations on every report.
"""

from __future__ import annotations

import hmac
import math
from functools import lru_cache
from typing import Annotated, Any, Literal, cast

from ase.data import atomic_numbers
from flask import Blueprint
from pydantic import Field, ValidationError, field_validator

from chemrefine import remote_wire as wire
from chemrefine.catalog import Catalog, default_root
from chemrefine.catalog_models import Observation, digest
from chemrefine.errors import ConfigError
from chemrefine.gui import discovery, reaction, sketch, visuals
from chemrefine.quantities import HARTREE_TO_KJMOL, MOLAR_GAS_CONSTANT

routes = Blueprint("barriers", __name__, url_prefix="/api/barriers")
Row = dict[str, Any]
Key = tuple[str, int, int]
Label = Annotated[str, Field(min_length=1, max_length=120)]


class Conditions(reaction.Pick):
    """Per-state attestations, with optional absolute uncertainty in kJ/mol."""

    temperature: float = Field(ge=1, le=5000)
    solvent: Label
    standard: Literal["1 M", "1 atm", "1 bar"]
    settings: Label
    citation: Label
    bound: float | None = Field(default=None, ge=0, le=500)

    @field_validator("solvent", "settings", "citation")
    @classmethod
    def required(cls, text: str) -> str:
        """A missing or unknown condition cannot be confirmed by a checkbox."""
        if not text.isprintable() or text.strip().casefold() in (
            "",
            "-",
            "?",
            "n/a",
            "na",
            "none",
            "unknown",
            "unspecified",
        ):
            raise ValueError("Supply the missing evidence.")
        return text.strip()


class Comparison(wire.Record):
    """No client energy, mode count, method or rate may override archive observations."""

    profile: reaction.Reaction
    conditions: list[Conditions] = Field(min_length=2, max_length=7)
    checked: bool


class _Candidate(wire.Record):
    """Use the same tuple identity as the Discovery design matrix."""

    id: str = Field(pattern=r"^v[0-9a-f]{16}$")
    metal: Label
    ligand: Label
    group: Label
    spin: str = Field(pattern=r"^(?:[1-9]|1\d|2[01])$")


class _Assignment(wire.Record):
    """A second, confirmed request rechecks every dependency before returning a CSV row."""

    spec: Comparison
    candidate: _Candidate
    selected: int = Field(ge=0, le=2)
    approval: wire.Digest
    confirm: bool


def _key(p: reaction.Pick) -> Key:
    """Identify the exact occurrence independently of its display label."""
    return p.revision, p.step, p.index


def _validate_paths(spec: Comparison) -> dict[Key, Conditions]:
    """Only parallel elementary steps with a shared zero have a first-event split."""
    p = spec.profile
    if p.field != "gibbs_hartree" or p.reference != "first":
        raise ConfigError("Use Gibbs energies and a common first-state zero in Results.")
    if not spec.checked:
        raise ConfigError("Verify the conditions, mode assignments and kinetic assumptions.")
    seen: set[Key] = set()
    reactant = _key(p.paths[0].points[0])
    for path in p.paths:
        roles = [x.role for x in path.points]
        if roles != ["reactant", "ts", "product"] and not (
            len(p.paths) == 1 and roles == ["reactant", "ts"]
        ):
            raise ConfigError("Use reactant → TS → product for each direct competing channel.")
        if _key(path.points[0]) != reactant:
            raise ConfigError("Each path must use the same archived reactant observation.")
        seen.add(reactant)
        for x in path.points[1:]:
            if _key(x) in seen:
                raise ConfigError("Use distinct saddle and product observations for each path.")
            seen.add(_key(x))
    evidence = {_key(c): c for c in spec.conditions}
    if len(evidence) != len(spec.conditions) or set(evidence) != seen:
        raise ConfigError("Record exactly one set of conditions per selected observation.")
    if len({(c.temperature, c.standard, c.solvent, c.settings) for c in spec.conditions}) != 1:
        raise ConfigError("Temperature, solvent, standard state or calculation settings differ.")
    return evidence


def _verify_modes(row: Observation, ts: bool, where: str) -> None:
    """Require compatible negative and full mode listings at converged stationary points."""
    if row.converged is not True or row.terminated_normally is not True:
        raise ConfigError(f"{where} needs confirmed convergence and normal termination.")
    if row.cell_angstrom is not None or any(row.pbc):
        raise ConfigError("Use isolated molecular stationary states.")
    # Complete molecular tables include either 3N-6 or 3N-5 physical
    # vibrations. Some exports also carry rigid-body zero placeholders.
    degrees = 3 * len(row.symbols)
    physical = sum(v != 0 for _, v in row.frequencies or ())
    if (
        not row.frequencies
        or not degrees - 6 <= physical <= degrees - 5
        or len(row.frequencies) > degrees
        or row.imaginary_freqs is None
        or len(row.imaginary_freqs) != int(ts)
        or {i: v for i, v in row.frequencies if v < 0} != dict(row.imaginary_freqs)
    ):
        raise ConfigError(
            f"{where} needs complete modes with one negative for TS or none for minima."
        )
    for proof in (row.path_point, row.sampling):
        if proof is not None and any(
            getattr(proof, k) is not None and getattr(proof, k) != getattr(row, k)
            for k in ("gibbs_hartree", "frequencies", "imaginary_freqs")
        ):
            raise ConfigError(f"{where} disagrees with its recorded vibration evidence.")


def _share(barriers: list[float], i: int, rt: float) -> float:
    """Normalize first-event rates after cancelling the common Eyring prefactor."""
    low = min(barriers)
    ratios = [math.exp((low - value) / rt) for value in barriers]
    return 100 * ratios[i] / math.fsum(ratios)


def _competition(rows: list[Row], temperature: float, reference_bound: float | None) -> list[str]:
    """Bound each branch by moving its saddle against the competing ones.

    The same reactant appears in all barriers, so its uncertainty cancels from
    the selectivity even when its bound is unknown.
    """
    rt = MOLAR_GAS_CONSTANT * temperature / 1000
    barriers = [r["barrier"] for r in rows]
    bounds = [r["ts_bound"] for r in rows]
    warnings = []
    if None in bounds or reference_bound is None:
        warnings.append("Missing absolute bounds leave some ranges undetermined.")
    for i, r in enumerate(rows):
        r.update(
            barrier_bound=None,
            selectivity=None,
            selectivity_range=None,
            delta=barriers[i] - min(barriers),
        )
        if reference_bound is not None and bounds[i] is not None:
            r["barrier_bound"] = reference_bound + bounds[i]
        if len(rows) > 1:
            r["selectivity"] = _share(barriers, i, rt)
            if None not in bounds:
                r["selectivity_range"] = [
                    _share(
                        [
                            v + direction * (1 if j == i else -1) * bounds[j]
                            for j, v in enumerate(barriers)
                        ],
                        i,
                        rt,
                    )
                    for direction in (1, -1)
                ]
        for j, other in enumerate(rows[:i]):
            delta = barriers[i] - barriers[j]
            if delta * (r["electronic"] - other["electronic"]) < 0:
                warnings.append(f"Paths {j + 1} and {i + 1} reverse electronic and Gibbs rankings.")
            if (
                bounds[i] is not None
                and bounds[j] is not None
                and abs(delta) <= bounds[i] + bounds[j]
            ):
                warnings.append(
                    f"Paths {j + 1} and {i + 1} cannot be ranked within the stated bounds."
                )
    return warnings


def analyze(spec: Comparison, lookup: reaction.Lookup) -> Row:
    """Verify a Results profile and produce a self-contained, portable evidence record."""
    evidence = _validate_paths(spec)
    p = spec.profile
    resolve = lru_cache(maxsize=7)(lookup)
    # Reuse Results validation for composition, isotopes, charge, multiplicity,
    # step evaluation, method labels, fingerprints and finite Gibbs differences.
    profile = reaction.profile(p, resolve)
    reference = spec.conditions[0]
    rows = []
    observations = []
    checked: set[Key] = set()
    ids: set[str | None] = set()
    warnings = [
        "Thermal conditions, solvent, settings and mode assignments are user attestations.",
        "Kinetic shares assume irreversible competing channels and equal effective prefactors.",
    ]
    elements: list[str] = []
    spin = 0
    for path in p.paths:
        selected = []
        for x in path.points:
            run, stage, row = x.read(resolve)
            selected.append(row)
            if _key(x) in checked:
                continue
            if run.evidence != "scientific" or run.revision != x.revision:
                raise ConfigError(
                    "Use verified scientific revisions from Results, without cache-only rows."
                )
            if row.evaluation_id in ids:
                raise ConfigError("The same evaluation cannot represent distinct states.")
            checked.add(_key(x))
            ids.add(row.evaluation_id)
            _verify_modes(row, x.role == "ts", x.label)
            if not elements:
                elements = sorted(set(row.symbols))
                spin = stage.multiplicity
            observations.append(
                {
                    **x.model_dump(),
                    "evaluation": row.evaluation_id,
                    "run": run.run_id,
                    "output": row.output_sha256,
                    "engine": stage.engine,
                    "method": stage.algorithm,
                    "basis": stage.basis,
                    "xc": stage.xc,
                    "fingerprint": stage.fingerprint,
                    "operation": stage.operation,
                    "charge": stage.charge,
                    "spin": stage.multiplicity,
                    "gibbs_ha": row.gibbs_hartree,
                    "electronic_ha": row.energy_hartree,
                    "modes": len(row.frequencies or ()),
                    "imaginary": row.imaginary_freqs,
                }
            )
        a, ts = selected[:2]
        # Scientific records require electronic energies, and profile checked Gibbs energies.
        barrier = (cast(float, ts.gibbs_hartree) - cast(float, a.gibbs_hartree)) * HARTREE_TO_KJMOL
        electronic = (
            cast(float, ts.energy_hartree) - cast(float, a.energy_hartree)
        ) * HARTREE_TO_KJMOL
        if not 0 < barrier <= 1000 or not math.isfinite(electronic):
            raise ConfigError("Check state assignments. Use a positive barrier up to 1,000 kJ/mol.")
        if len(selected) == 3 and cast(float, ts.gibbs_hartree) <= cast(
            float, selected[2].gibbs_hartree
        ):
            raise ConfigError("A saddle must also lie above its product for this model.")
        if electronic <= 0:
            warnings.append(
                f"{path.name} has a nonpositive electronic barrier. Recheck the assignments."
            )
        rows.append(
            {
                "name": path.name,
                "ts": path.points[1].label,
                "barrier": barrier,
                "electronic": electronic,
                "ts_bound": evidence[_key(path.points[1])].bound,
            }
        )
    if len({o["fingerprint"] for o in observations}) > 1:
        warnings.append(
            "Step fingerprints differ. Check the reviewed settings against the cited records."
        )
    if not all((o["method"] or o["xc"]) and o["basis"] for o in observations):
        warnings.append("Incomplete method labels. The comparison relies on the cited settings.")
    warnings.extend(
        _competition(rows, reference.temperature, evidence[_key(p.paths[0].points[0])].bound)
    )
    result = {
        "schema": "chemrefine.direct-barriers/1",
        "title": profile["title"],
        "unit": "kJ/mol",
        "temperature": reference.temperature,
        "elements": elements,
        "multiplicity": spin,
        "channels": rows,
        "warnings": warnings,
        "observations": observations,
        "spec": spec.model_dump(mode="json"),
        "example": False,
    }
    return {**result, "digest": digest(result)}


def _assignment(req: _Assignment, report: Row, approval: str) -> Row:
    """Return only the verified selected channel, with a portable evidence key."""
    case = req.candidate
    if not (req.confirm and hmac.compare_digest(req.approval, approval)):
        raise ConfigError("Review the current values and confirm this candidate assignment.")
    if (
        case.id != discovery.identifier(case.model_dump())
        or int(case.spin) != report["multiplicity"]
        or (case.metal in atomic_numbers and case.metal not in report["elements"])
        or req.selected >= len(report["channels"])
    ):
        raise ConfigError("Check the selected design ID, metal, spin and channel.")
    channel = report["channels"][req.selected]
    ref, ts = req.spec.profile.paths[req.selected].points[:2]
    source = (
        f"TS {ts.revision[:16]}.{ts.step}.{ts.index} R {ref.revision[:16]}.{ref.step}.{ref.index} "
        f"{report['temperature']:g}K {report['digest']}"
    )
    return {
        "id": case.id,
        "barrier": channel["barrier"],
        "selectivity": channel["selectivity"],
        "source": source,
    }


@routes.post("/example")
def example() -> Row:
    """Provide an isolated worked comparison, without a catalog claim or assignment token."""
    if visuals.desktop_body(128):
        raise ConfigError("Open the fixed two-path example without other inputs.")
    rows = [
        {"name": "Route A", "ts": "TS A", "barrier": 60.0, "electronic": 56.0, "ts_bound": 2.0},
        {"name": "Route B", "ts": "TS B", "barrier": 63.0, "electronic": 54.0, "ts_bound": 2.0},
    ]
    return {
        "report": {
            "title": "Illustrative two-path system",
            "example": True,
            "channels": rows,
            "temperature": 298.15,
            "warnings": _competition(rows, 298.15, 1.0),
        }
    }


@routes.post("/review", defaults={"assign": False})
@routes.post("/assign", defaults={"assign": True})
def review(assign: bool) -> Row:
    """Reread the signed revision closure at both preview and explicit assignment."""
    try:
        body = visuals.desktop_body(64 * 1024)
        if assign:
            assignment = _Assignment.model_validate(body)
            spec = assignment.spec
        else:
            spec = Comparison.model_validate(body)
        report = analyze(spec, Catalog(default_root()).get)
        approval = sketch.sign("direct-barriers/1", report)
        if assign:
            return _assignment(assignment, report, approval)
        return {"report": report, "approval": approval}
    except ValidationError:
        raise ConfigError(
            "Check the profile, absolute bounds and cited conditions for each state."
        ) from None
