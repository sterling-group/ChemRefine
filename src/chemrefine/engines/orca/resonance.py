"""Extract reviewable EPR and electric-dipole transition tables from ORCA 6.1 output."""

from __future__ import annotations

import re

from chemrefine.engines.orca.output import status
from chemrefine.errors import ConfigError

_G = "The g-matrix:"
_POP = "MULLIKEN ATOMIC CHARGES AND SPIN POPULATIONS"
_DIPOLE = "ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS"
_RULE = re.compile(r"^-{3,}$")


def _populations(text: str) -> str:
    """Take the last Mulliken spin populations, preserving the original atom indices."""
    if _POP not in text:
        return ""
    sites: list[str] = []
    for line in text.rsplit(_POP, 1)[1].splitlines():
        line = line.strip()
        if line.startswith("Sum of atomic charges"):
            break
        if _RULE.fullmatch(line) or not line:
            continue
        row = re.fullmatch(r"(\d+)\s+([A-Z][a-z]?)\s*:\s*\S+\s+(\S+)", line)
        if row is None or int(row[1]) != len(sites):
            raise ConfigError("Check the final Mulliken spin population table.")
        sites.append(f"{row[1]}{row[2]} {row[3]}")
    else:
        raise ConfigError("Incomplete spin population table.")
    return "\n".join(sites)


def _epr(text: str) -> dict[str, str]:
    """Read the full g matrix and nuclear spins with ORCA's printed A(iso) values in MHz."""
    if text.count(_G) != 1:
        raise ConfigError("Choose one job containing a single electronic g-matrix.")
    tail = text.split(_G, 1)[1].strip().splitlines()
    if len(tail) < 3 or any(len(line.split()) != 3 for line in tail[:3]):
        raise ConfigError("Expected three rows in the g-matrix.")
    hfc: list[str] = []
    active = ""
    for raw in tail[3:]:
        line = raw.strip()
        if line.startswith("Nucleus") and "A:ISTP=" in line:
            header = re.match(r"Nucleus\s+(\w+)\s*:\s*A:ISTP=\s*\d+\s+I=\s*(\S+)", line)
            if active or not header:
                raise ConfigError("Incomplete nucleus header in hyperfine data.")
            active = f"{header[1]} {header[2]}"
        if line.startswith("A(Tot)"):
            if not active or "A(iso)=" not in line:
                raise ConfigError("Missing isotope or isotropic hyperfine value.")
            hfc.append(f"{active} {line.split('A(iso)=', 1)[1].strip()}")
            active = ""
    if active:
        raise ConfigError("Incomplete hyperfine coupling table.")
    return {
        "g": "\n".join(line.strip() for line in tail[:3]),
        "hyperfine": "\n".join(hfc),
        "populations": _populations(text),
    }


def _xas(text: str) -> dict[str, str]:
    """Extract only the identified eV and oscillator-strength columns of the OPS table."""
    if text.count(_DIPOLE) != 1:
        raise ConfigError("Choose a single electric-dipole absorption table.")
    rows = text.split(_DIPOLE, 1)[1].strip().splitlines()
    if (
        len(rows) < 6
        or "fosc(D2)" not in rows[1]
        or "(eV)" not in rows[2]
        or not _RULE.fullmatch(rows[3].strip())
    ):
        raise ConfigError("Expected an ORCA 6 electric-dipole absorption table in eV.")
    data = []
    for line in rows[4:]:
        if _RULE.fullmatch(line.strip()):
            break
        values = line.split()
        if "->" not in values or len(values) < 11:
            raise ConfigError("Check transition rows before importing oscillator strengths.")
        data.append(f"{values[-8]} {values[-5]}")
    else:
        raise ConfigError("Incomplete electric-dipole table.")
    return {"table": "\n".join(data), "source": "sticks"}


def spectroscopy_tables(kind: str, text: str) -> dict[str, str]:
    """Return text for review, never applying the log as a workflow result."""
    if (
        text.count("ORCA TERMINATED NORMALLY") != 1
        or "ORCA finished by error termination" in text
        or not status.parse_converged(text)
        or any(len(line) > 8192 for line in text.splitlines())
    ):
        raise ConfigError("Supply a single normally terminated ORCA output without failure flags.")
    if kind == "epr":
        return _epr(text)
    return _xas(text)
