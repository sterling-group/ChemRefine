"""Read one native ORCA job for desktop review without accepting a result into a run."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any

from ase.data import atomic_numbers

from chemrefine.engines.orca import inspect
from chemrefine.engines.orca.output import energy, parse_dft_from_text, status
from chemrefine.errors import ConfigError, OutputParseError

Row = dict[str, Any]
_XYZ = "CARTESIAN COORDINATES (ANGSTROEM)"
_END = "ORCA TERMINATED NORMALLY"
_FAILURE = "ORCA finished by error termination"


def _metadata(text: str) -> Row:
    """Collect visible evidence of the level of theory and the last electronic state."""
    keywords = re.findall(r"(?m)^\|\s*\d+>[ \t]*(![^\n]{1,512})$", text)
    version = re.search(r"Program Version\s+([\d.]{1,24})", text)
    charge = re.findall(r"Total Charge\s+Charge\s+\.+\s+(-?\d{1,4})\b", text)
    spin = re.findall(r"Multiplicity\s+Mult\s+\.+\s+(\d{1,4})\b", text)
    cycles = re.findall(r"SCF CONVERGED AFTER\s+(\d{1,6}) CYCLES?", text)
    return {
        "keywords": "\n".join(keywords[:6]),
        "version": version[1] if version else "",
        "charge": int(charge[-1]) if charge else None,
        "multiplicity": int(spin[-1]) if spin else None,
        "last_scf_cycles": int(cycles[-1]) if cycles else None,
    }


def _observations(text: str, report: Row, notes: list[str]) -> bool:
    """Retain measurements from one evaluation and check the extent of its mode table."""
    try:
        parsed = parse_dft_from_text(text)[0]
    except OutputParseError:
        notes.append("No complete, readable energy and geometry pair. Inspect the original log.")
        return False
    atoms = len(parsed.symbols)
    values = {
        "energy_hartree": parsed.energy_hartree,
        "gibbs_hartree": parsed.gibbs_hartree,
        "enthalpy_hartree": parsed.enthalpy_hartree,
        "energy_zpe_hartree": parsed.energy_zpe_hartree,
    }
    frequencies = parsed.frequencies or {}
    if (
        any(not atomic_numbers.get(s) for s in parsed.symbols)
        or atoms > 5000
        or any(v is not None and not math.isfinite(v) for v in values.values())
        or len(frequencies) > 3 * atoms
        or any(not math.isfinite(v) for v in frequencies.values())
    ):
        raise ConfigError("Check the geometry, energies and vibrational frequencies in this file.")
    report.update(values)
    report["atoms"] = atoms
    report["symbols"] = list(parsed.symbols)
    report["positions_angstrom"] = parsed.positions.tolist()
    report["frequencies_cm"] = [{"mode": i, "value": v} for i, v in sorted(frequencies.items())]
    found = energy.find_final_energy(text)
    if found is None or text.rfind(_XYZ) > found[1]:
        notes.append("A complete final evaluation could not be verified.")
        return False
    evaluation = text[text.rfind(_XYZ, 0, found[1]) :]
    info = inspect.inspect_template(report["keywords"])
    if info.operation == "opt_sp" and report["optimized"] is not True:
        notes.append("The requested optimization lacks a final successful verdict.")
        return False
    if info.has_freq or "VIBRATIONAL FREQUENCIES" in text:
        first = 5 if "The molecule is recognized as being linear" in evaluation else 6
        if not frequencies or set(frequencies) != set(range(first, 3 * atoms)):
            notes.append("The final frequency table is missing or incomplete. Mode count unknown.")
            return False
        imaginary = sorted(
            set(parsed.imaginary_freqs or {}) | {i for i, value in frequencies.items() if value < 0}
        )
        report["imaginary_modes"] = imaginary
        if imaginary:
            notes.append("Inspect the imaginary modes before treating this structure as a minimum.")
        else:
            notes.append("No imaginary modes in this table. Check stationarity separately.")
    return True


def analyze(text: str) -> Row:
    """Diagnose the last independent SCF and optimization verdicts, even after an abort."""
    if (
        not any(t in text for t in (_XYZ, _END, _FAILURE, "SCF NOT CONVERGED"))
        or text.count(_END) > 1
        or text.count("Program Version ") > 1
        or text.count(_XYZ) > 5000
        or any(len(line) > 8192 for line in text.splitlines())
    ):
        raise ConfigError("Choose one ORCA output from a single job.")
    report = _metadata(text)
    scf, optimized = status.convergence_verdicts(text)
    terminated = status.parse_terminated_normally(text) and _FAILURE not in text
    if terminated and any(t in text.split(_END, 1)[1] for t in (_XYZ, "SCF", "FINAL SINGLE")):
        raise ConfigError("A new calculation follows the termination banner. Choose one output.")
    notes: list[str] = []
    if scf is False:
        notes.append(
            "SCF failed. Review charge, multiplicity, short contacts and the initial guess. "
            "Consider SlowConv with a higher iteration limit only after these checks."
        )
    elif scf is None:
        notes.append("SCF convergence is unreported. Check the last electronic iteration.")
    if optimized is False:
        notes.append("The optimization did not settle. Inspect its last gradients and geometry.")
    if not terminated:
        notes.append("No clean termination. Check stderr, scratch space, memory and job limits.")
    report.update(
        sha256=hashlib.sha256(text.encode()).hexdigest(),
        terminated=terminated,
        scf=scf,
        optimized=optimized,
        imaginary_modes=None,
        frequencies_cm=[],
        notes=notes,
    )
    paired = _observations(text, report, notes)
    report["complete"] = paired and terminated and scf is True and optimized is not False
    if not report["complete"]:
        notes.append("Treat any displayed values as provisional.")
    return report
