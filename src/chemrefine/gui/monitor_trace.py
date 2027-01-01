"""Read provisional engine diagnostics without interpreting them as results."""

from __future__ import annotations

import json
import math
import re
from collections import deque
from typing import Any

from ase.data import atomic_numbers

from chemrefine.engines.api import ENGINES

Row = dict[str, Any]
_LIMIT = 200
_MAX_ATOMS = 1500
_ENERGY = re.compile(r"FINAL SINGLE POINT ENERGY(?: \(From external program\))?\s+(\S+)")
_QENERGY = re.compile(r"Total energy in the final basis set\s*=\s*(\S+)", re.I)
_PYENERGY = re.compile(r"converged SCF energy\s*=\s*(\S+)")
_PYITER = re.compile(r"cycle=\s*(\d+)\s+E=\s*(\S+)")
_FRAME = "CHEMREFINE_OPT "
_UNITS = {"energy": "Ha", "gradient": "Ha/bohr", "displacement": "Å", "scf": "Ha"}


def _value(raw: object) -> float | None:
    """Accept a single finite ordinary or Fortran scientific-notation number."""
    if isinstance(raw, str) and 0 < len(raw) <= 48 and re.fullmatch(r"[+\d.EDed-]+", raw):
        try:
            raw = float(raw.replace("D", "E").replace("d", "e"))
        except ValueError:
            return None
    if (type(raw) is int or type(raw) is float) and abs(raw) < 1e20:
        return float(raw)
    return None


def _coordinates(lines: list[str], pos: int, indexed: bool, n: int | None = None) -> Row | None:
    """Only consume complete Angstrom rows, never infer coordinates from a partial line."""
    symbols: list[str] = []
    xyz: list[list[float | None]] = []
    for line in lines[pos : pos + _MAX_ATOMS + 5]:
        fields = line.split()
        if not fields or set(line) == {"-"}:
            if symbols:
                return {"symbols": symbols, "positions": xyz} if n is None else None
            continue
        if indexed and not symbols and fields[:2] == ["I", "Atom"]:
            continue
        if indexed:
            if fields[0] != str(len(symbols) + 1):
                return None
            fields = fields[1:]
        if len(fields) != 4 or not atomic_numbers.get(fields[0]) or len(xyz) == _MAX_ATOMS:
            return None
        vector = [_value(x) for x in fields[1:]]
        if any(x is None or abs(x) > 1e5 for x in vector):
            return None
        symbols.append(fields[0])
        xyz.append(vector)
        if len(xyz) == n:
            return {"symbols": symbols, "positions": xyz}
    return None


def _xyz(seed: str) -> Row | None:
    """Read only the input geometry written by the desktop's job engine."""
    lines = seed.splitlines()
    if not lines or not re.fullmatch(r"[1-9]\d{0,3}", lines[0].strip()):
        return None
    return _coordinates(lines, 2, False, int(lines[0]))


def _vector_rows(values: Any, n: int) -> bool:
    """Check numerical arrays from script output before using them as telemetry."""
    return (
        isinstance(values, list)
        and len(values) == n
        and all(
            isinstance(r, list)
            and len(r) == 3
            and all(type(v) in (int, float) and -1e5 <= v <= 1e5 for v in r)
            for r in values
        )
    )


class _Trace:
    """Bound memory independently of the number of complete steps in the file tail."""

    def __init__(self, seed: Row | None):
        self.seed = seed
        self.frames: deque[Row] = deque()
        self.series: dict[str, deque[float]] = {k: deque(maxlen=_LIMIT) for k in _UNITS}
        self.notes: set[str] = set()
        self.partial = False

    def add(self, name: str, sample: float | None) -> None:
        """Keep only real measurements, without inventing zero for missing columns."""
        if sample is None:
            self.partial = True
            return
        if len(self.series[name]) == _LIMIT:
            self.partial = True
        self.series[name].append(sample)

    def geometry(self, frame: Row | None) -> None:
        """Calculate per-atom RMS movement in the engine's coordinate frame."""
        if frame is None:
            self.partial = True
            return
        prior = self.frames[-1] if self.frames else self.seed
        if prior and prior["symbols"] != frame["symbols"]:
            self.notes.add("Atom order or composition differs. Inconsistent frames were omitted.")
            self.partial = True
            return
        if self.frames:
            distance = sum(
                math.dist(a, b) ** 2
                for a, b in zip(self.frames[-1]["positions"], frame["positions"], strict=True)
            )
            self.add("displacement", math.sqrt(distance / len(frame["symbols"])))
        self.frames.append(frame)
        if len(self.frames) > min(100, 25000 // len(frame["symbols"])):
            self.frames.popleft()
            self.partial = True

    def script(self, text: str, *, final: bool) -> None:
        """Inspect one numeric script evaluation, dropping unrecognised data."""
        try:
            row = json.loads(text)
        except (ValueError, RecursionError):
            self.partial = True
            return
        if not isinstance(row, dict):
            self.partial = True
            return
        positions = row.get("positions_angstrom")
        symbols = row.get("symbols") if not final else (self.seed or {}).get("symbols")
        if not symbols and self.frames:
            symbols = self.frames[-1]["symbols"]
        if (
            symbols
            and isinstance(symbols, list)
            and len(symbols) <= _MAX_ATOMS
            and all(isinstance(s, str) and atomic_numbers.get(s) for s in symbols)
        ):
            if _vector_rows(positions, len(symbols)):
                self.geometry({"symbols": symbols, "positions": positions})
            gradient = row.get("gradient_hartree_per_bohr")
            if isinstance(gradient, list) and _vector_rows(gradient, len(symbols)):
                self.add(
                    "gradient",
                    math.sqrt(sum(v * v for r in gradient for v in r) / (3 * len(symbols))),
                )
        if not final:
            self.add("gradient", _value(row.get("gradient_rms")))
        self.add("energy", _value(row.get("energy_hartree")))
        if row.get("converged") is False:
            self.notes.add("The script reports an unconverged calculation.")


def monitor_format(engine: str) -> str:
    """Inspect only the registered format marker. Never instantiate or launch an engine."""
    return str(getattr(ENGINES.get(engine), "monitor_format", ""))


def trace(engine: str, output: str, seed: str = "", footer: str = "") -> Row:
    """Parse complete sampled records. Series have independent sample axes."""
    result = _Trace(_xyz(seed))
    lines = [s.strip() for s in output.splitlines()]
    scf = False
    last = 0
    py_final: deque[float] = deque(maxlen=_LIMIT + 1)
    fmt = monitor_format(engine)
    indexed = fmt == "orientation"
    script = fmt == "script"
    for i, line in enumerate(lines):
        if script and line.startswith(_FRAME):
            result.script(line[len(_FRAME) :], final=False)
            continue
        if len(line) > 2048:
            continue
        if script:
            if m := _PYENERGY.match(line):
                value = _value(m[1])
                if value is not None:
                    py_final.append(value)
        elif indexed or fmt == "cartesian":
            if (indexed and line.lower() == "standard nuclear orientation (angstroms)") or (
                not indexed and line == "CARTESIAN COORDINATES (ANGSTROEM)"
            ):
                result.geometry(_coordinates(lines, i + 1, indexed))
            if m := (_QENERGY if indexed else _ENERGY).match(line):
                result.add("energy", _value(m[1]))
            if line.startswith("Norm of the Cartesian gradient") and i + 1 < len(lines):
                m = re.match(r"RMS gradient\s+\.{3}\s+(\S+)", lines[i + 1])
                if m:
                    result.add("gradient", _value(m[1]))
            if re.match(
                r"Iteration\s+Energy \(Eh\)\s+Delta-E|Cycle\s+Energy\s+(?:DIIS|SCF|RMS|Error)",
                line,
                re.I,
            ):
                scf = True
                continue
        else:
            continue
        if script:
            m = _PYITER.match(line)
        elif scf:
            if not line or line.startswith(("-", "***")):
                continue
            m = re.match(r"(\d+)\s+(\S+)\s+[+\d.EDed-]+", line)
            scf = m is not None
        else:
            continue
        if m:
            cycle = int(m[1])
            if cycle <= last:
                result.series["scf"].clear()
            result.add("scf", _value(m[2]))
            last = cycle
    if script:
        if result.series["energy"]:
            result.notes.add("Optimizer reports trial evaluations, including line searches.")
        if footer:
            result.script(footer, final=True)
        if not result.series["energy"]:
            for value in py_final:
                result.add("energy", value)
    if not result.frames and result.seed:
        result.geometry(result.seed)
        result.notes.add("Only the submitted input geometry is available.")
    if result.series["displacement"]:
        result.notes.add("RMS atom movement uses printed coordinates without alignment.")
    if result.series["scf"]:
        result.notes.add("SCF shows electronic energies from the last visible iteration table.")
    return {
        "series": {k: list(v) for k, v in result.series.items()},
        "frames": list(result.frames),
        "units": _UNITS,
        "notes": sorted(result.notes),
        "partial": result.partial,
    }
