"""Prepare a closed-shell ORCA 6 SOC input and read a printed Cartesian SOCME block."""

from __future__ import annotations

import math
import re
from typing import Any

from chemrefine.errors import ConfigError

Row = dict[str, Any]
_TITLE = "CALCULATED SOCME BETWEEN TRIPLETS AND SINGLETS"
_NUMBER = r"([+-]?(?:[0-9]{1,8}(?:\.[0-9]{0,15})?|\.[0-9]{1,15})(?:[eEdD][+-]?[0-9]{1,3})?)"
_PAIR = rf"\(\s*{_NUMBER}\s*,\s*{_NUMBER}\s*\)"
_RECORD = re.compile(r"([0-9]{1,4})\s+([0-9]{1,4})" + (r"\s+" + _PAIR) * 3)


def template(spec: Row) -> Row:
    """Generate a standalone input for a checked singlet XYZ with no external files."""
    if spec["multiplicity"] != 1:
        raise ConfigError("This SOC template requires a closed-shell singlet reference.")
    rows = [
        f"{s} {x:.12f} {y:.12f} {z:.12f}"
        for s, (x, y, z) in zip(spec["symbols"], spec["positions"], strict=True)
    ]
    content = "\n".join(
        [
            "! B3LYP def2-SVP TightSCF",
            "%tddft",
            f"  nroots {spec['roots']}",
            "  dosoc true",
            "end",
            f"* xyz {spec['charge']} 1",
            *rows,
            "*",
            "",
        ]
    )
    return {
        "input": content,
        "summary": "ORCA 6 · TD-DFT/TDA · B3LYP / def2-SVP",
        "warning": "Prepared input only. Verify a closed-shell reference, root count"
        " and basis before running externally. Paste the completed SOCME block.",
    }


def analyze(block: str) -> Row:
    """Analyze one labelled Z,X,Y table. A pasted excerpt cannot establish convergence."""
    lines = [" ".join(s.split()) for s in block.splitlines() if s.strip() and s.strip("- \t")]
    if (
        len(lines) < 4
        or lines[0] != _TITLE
        or lines[1] != "Root <T|HSO|S> (Re, Im) cm-1"
        or lines[2] != "T S Z X Y"
    ):
        raise ConfigError("Paste just the SOCME block with the title, cm-1 units and Z X Y header.")
    seen = set()
    rows: list[Row] = []
    for line in lines[3:]:
        match = _RECORD.fullmatch(line)
        if not match:
            raise ConfigError("Expected T and S roots followed by three (real, imaginary) pairs.")
        t, s = int(match[1]), int(match[2])
        if t < 1 or (t, s) in seen or len(rows) >= 1024:
            raise ConfigError("Use up to 1024 distinct T/S pairs, starting from T1 and S0.")
        seen.add((t, s))
        values = [float(v.lower().replace("d", "e")) for v in match.groups()[2:]]
        if any(not abs(v) <= 1e6 for v in values):
            raise ConfigError("Check SOC units and finite components.")
        magnitude = math.hypot(*values)
        rows.append(
            {
                "triplet": t,
                "singlet": s,
                "z": values[:2],
                "x": values[2:4],
                "y": values[4:],
                "norm_cm": magnitude,
                "rms_cm": magnitude / math.sqrt(3),
            }
        )
    rows.sort(key=lambda row: -row["norm_cm"])
    return {
        "rows": rows,
        "summary": f"{len(rows)} imported ORCA SOC pairs · cm⁻¹",
        "warning": "External excerpt only. Verify convergence and root identities"
        " in the full output. RMS assumes equally populated triplet sublevels. No rates inferred.",
    }
