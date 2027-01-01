"""Read orbital energies as evidence, keeping each spin channel and calculation separate."""

from __future__ import annotations

import csv
import hashlib
import math
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from chemrefine.errors import ConfigError
from chemrefine.gui.visual_fields import MIB, scalar
from chemrefine.quantities import HARTREE_TO_EV

Row = dict[str, Any]
_Sample = tuple[int, float, float, float]
_COLUMNS = {
    "energy": None,
    "energy_ha": "ha",
    "energy_eh": "ha",
    "energy_ev": "ev",
    "e(ev)": "ev",
    "e(eh)": "ha",
}
_SPINS = {"SPIN UP ORBITALS": "alpha", "SPIN DOWN ORBITALS": "beta"}
_TABLE = re.compile(r"NO\s+OCC\s+E\(EH\)\s+E\(EV\)", re.I)
_SCF = re.compile(r"\bSCF (?:NOT CONVERGED|FAILED TO CONVERGE|DID NOT CONVERGE|CONVERGED)\b", re.I)
_OPT = re.compile(
    r"\bTHE OPTIMIZATION (?:HAS (?:NOT (?:YET )?)?CONVERGED|DID NOT CONVERGE)\b", re.I
)
_NORMAL = re.compile(r"^\**(?:[a-z0-9_.-]+ )?TERMINATED NORMALLY\**$", re.I | re.M)
_FAILED = re.compile(
    r"error termination|terminated abnormally|aborting the run|not terminated normally"
    r"|(?:scf|optimization) convergence (?:failed|failure)",
    re.I,
)
_MAX = 10000
TABLE_WARNING = "Supplied table. Verify SCF convergence, electronic state and omitted levels."


class Frontier(BaseModel):
    """Source text only. No filenames, execution choices, or client-provided gap."""

    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)

    text: str = Field(min_length=1, max_length=8 * MIB)
    unit: Literal["ev", "ha"] = "ev"
    title: str = Field(
        default="Frontier orbitals", min_length=1, max_length=50, pattern=r"^[^\x00-\x1f]+$"
    )
    window: int = Field(ge=1, le=8, default=4)


def _sample(index: str, occupation: str, energy: str, unit: str) -> _Sample:
    """Keep the precision of the supplied column for conversion and ordering."""
    if not re.fullmatch("[0-9]{1,7}", index):
        raise ConfigError("Use nonnegative integer orbital indices.")
    n, e = scalar(occupation), scalar(energy)
    ha, ev = (e, e * HARTREE_TO_EV) if unit == "ha" else (e / HARTREE_TO_EV, e)
    if abs(ha) > 1e6:
        raise ConfigError("Check the energy scale and units.")
    return int(index), n, ha, ev


def _csv(lines: list[str], unit: str) -> tuple[dict[str, list[_Sample]], str]:
    """Accept a header or a fixed positional schema, never guessed occupations."""
    table: dict[str, list[_Sample]] = {}
    fields = ["index", "occupation", "energy"]
    count = 0
    header = False
    for line in lines:
        if not line or line.startswith("#"):
            continue
        if len(line) > 256:
            raise ValueError
        cells = (
            [
                part.strip().lower()
                for part in next(csv.reader([line], strict=True, skipinitialspace=True))
            ]
            if "," in line
            else line.lower().split()
        )
        if not header and not count and "index" in cells:
            fields = ["energy" if c in _COLUMNS else c for c in cells]
            if sorted(fields) not in (
                ["energy", "index", "occupation"],
                ["energy", "index", "occupation", "spin"],
            ):
                raise ConfigError("Expected index, occupation, energy and optional spin.")
            unit = _COLUMNS[cells[fields.index("energy")]] or unit
            header = True
            continue
        if not header and not count and len(cells) == 4:
            fields.append("spin")
        values = dict(zip(fields, cells, strict=True))
        spin = values.get("spin", "restricted")
        if spin not in ("restricted", "alpha", "beta"):
            raise ConfigError("Use restricted, alpha or beta as the spin channel.")
        table.setdefault(spin, []).append(
            _sample(values["index"], values["occupation"], values["energy"], unit)
        )
        count += 1
        if count > _MAX:
            raise ConfigError("Select at most 10,000 orbital rows.")
    if not count:
        raise ConfigError("Supply orbital indices, occupations and energies.")
    if len(table) > 1 and "restricted" in table:
        raise ConfigError("Do not combine spatial and spin orbital tables.")
    return table, unit


def _block(lines: list[str]) -> dict[str, list[_Sample]]:
    """Require one complete spatial table or one complete pair of spin tables."""
    current = "restricted"
    table: dict[str, list[_Sample]] = {}
    pending = False
    reading = False
    count = 0
    for line in lines:
        if not line or set(line) == {"-"}:
            continue
        heading = " ".join(line.upper().split())
        if heading in _SPINS:
            current = _SPINS[heading]
            if (
                pending
                or (current == "alpha" and table)
                or (current == "beta" and not table.get("alpha"))
            ):
                raise ValueError
            pending = True
            reading = False
        elif _TABLE.fullmatch(line):
            if current in table:
                raise ValueError
            table[current] = []
            pending = False
            reading = True
        elif reading and line[0].isdigit():
            index, occupation, ha, ev = line.split()
            row = _sample(index, occupation, ha, "ha")
            if row[0] != len(table[current]) or not math.isclose(
                scalar(ev), row[3], rel_tol=3e-6, abs_tol=0.0001
            ):
                raise ValueError
            table[current].append(row)
            count += 1
            if count > _MAX:
                raise ConfigError("Select at most 10,000 orbital rows.")
        elif not reading or not table[current]:
            raise ValueError
        elif line.startswith("*Only the first "):
            reading = False
            if current != "alpha":
                break
        elif current != "alpha":
            if line[0] in "+-.0123456789" and set(line) != {"-"}:
                raise ValueError
            break
        else:
            raise ValueError
    if (
        pending
        or not table
        or not all(table.values())
        or ("alpha" in table and "beta" not in table)
    ):
        raise ValueError
    return table


def _output(lines: list[str], positions: list[int]) -> tuple[dict[str, list[_Sample]], bool]:
    """Inspect the last independently complete block. Never borrow another step's verdict."""
    stop = len(lines)
    for start in reversed(positions):
        try:
            table = _block(lines[start + 1 : stop])
        except ValueError:
            stop = start
            continue
        if stop != len(lines):
            return table, False
        prefix = "\n".join(lines[positions[-2] + 1 if len(positions) > 1 else 0 : start])
        suffix = "\n".join(lines[start + 1 :])
        scf = list(_SCF.finditer(prefix))
        if not scf or scf[-1].group().upper() != "SCF CONVERGED":
            return table, False
        opt = _OPT.findall(prefix + "\n" + suffix)
        end = _NORMAL.search(suffix)
        valid = bool(
            not _NORMAL.search(prefix, scf[-1].end())
            and (not opt or opt[-1].upper() == "THE OPTIMIZATION HAS CONVERGED")
            and end
            and all(
                not line or line.upper().startswith("TOTAL RUN TIME:")
                for line in suffix[end.end() :].splitlines()
            )
            and not _SCF.search(suffix)
            and not _FAILED.search(prefix[scf[-1].end() :] + "\n" + suffix)
        )
        return table, valid
    raise ConfigError("No complete orbital table. Check column units, row numbers and spin blocks.")


def _channel(spin: str, rows: list[_Sample], trusted: bool) -> Row:
    """Compute a signed orbital separation only from complete, integral occupations."""
    capacity = 2 if spin == "restricted" else 1
    indices = [i for i, _, _, _ in rows]
    if max(indices) - min(indices) + 1 != len(rows) or len(set(indices)) != len(rows):
        raise ConfigError("Supply consecutive, unique orbital indices within each channel.")
    if any(not 0 <= occ <= capacity for _, occ, _, _ in rows):
        raise ConfigError(f"Use occupations between 0 and {capacity} in the {spin} channel.")
    levels: list[Row] = []
    for i, occ, ha, ev in sorted(rows, key=lambda r: (r[3], -r[1], r[0])):
        role = "virtual" if occ == 0 else "occupied" if occ == capacity else "fractional"
        levels.append(
            {"index": i, "occupation": occ, "energy_ha": ha, "energy_ev": ev, "role": role}
        )
    filled = [v for v in levels if v["role"] == "occupied"]
    vacant = [v for v in levels if v["role"] == "virtual"]
    warnings = []
    if any(v["role"] == "fractional" for v in levels):
        warnings.append(
            "Partially occupied levels. Supply separate alpha and beta data for open shells."
        )
    elif not filled or not vacant:
        warnings.append("The gap needs both an occupied and an empty level.")
    elif filled[-1]["energy_ev"] > vacant[0]["energy_ev"]:
        warnings.append(
            "An empty orbital lies below an occupied one. Check the state and occupations."
        )
    homo = lumo = gap_ev = gap_ha = None
    if trusted and not warnings:
        homo, lumo = filled[-1], vacant[0]
        gap_ev = lumo["energy_ev"] - homo["energy_ev"]
        gap_ha = lumo["energy_ha"] - homo["energy_ha"]
        if gap_ev == 0:
            warnings.append("The occupied and empty levels coincide at the supplied precision.")
        for group, frontier, label in ((filled, homo, "homo"), (vacant, lumo, "lumo")):
            tied = [v for v in group if v["energy_ev"] == frontier["energy_ev"]]
            for v in tied:
                v["role"] = label
            if len(tied) > 1:
                warnings.append(
                    f"{label.upper()} is degenerate across {len(tied)} reported levels."
                )
    return {
        "spin": spin,
        "count": len(levels),
        "levels": levels,
        "homo": homo,
        "lumo": lumo,
        "gap_ev": gap_ev,
        "gap_ha": gap_ha,
        "warnings": warnings,
    }


def analyse(spec: Frontier) -> Row:
    """Return orbital data only. No total energies, cubes, or optical spectra are inferred."""
    try:
        raw = spec.text.encode()
        if (
            not spec.title.isprintable()
            or not spec.title.strip()
            or len(raw) > 8 * MIB
            or raw.count(b"\n") + raw.count(b"\r") > 250000
            or b"\x00" in raw
        ):
            raise ValueError
        lines = [line.strip() for line in spec.text.lstrip("\ufeff").splitlines()]
        positions = [i for i, s in enumerate(lines) if s.upper() == "ORBITAL ENERGIES"]
        warnings = []
        if positions:
            data, valid = _output(lines, positions)
            source = "ORBITAL ENERGIES"
            unit = "ha"
            status = "complete" if valid else "unconfirmed"
            if len(positions) > 1:
                warnings.append("Showing the last complete orbital block only.")
            if not valid:
                warnings.append(
                    "Gap withheld. Check convergence and normal termination of the final step."
                )
        else:
            data, unit = _csv(lines, spec.unit)
            status = "table"
            source = "Orbital table"
            warnings.append(TABLE_WARNING)
        if "restricted" not in data:
            warnings.append(
                "Spin channels are evaluated independently. No cross-spin gap is inferred."
            )
        channels = [
            _channel(spin, data[spin], status != "unconfirmed")
            for spin in ("restricted", "alpha", "beta")
            if spin in data
        ]
        return {
            "title": spec.title.strip(),
            "source": source,
            "source_sha256": hashlib.sha256(raw).hexdigest(),
            "input_unit": unit,
            "channels": channels,
            "warnings": warnings,
            "status": status,
            "window": spec.window,
        }
    except (csv.Error, ValueError):
        raise ConfigError(
            "Check orbital indices, occupations and finite eV or hartree energies."
        ) from None
