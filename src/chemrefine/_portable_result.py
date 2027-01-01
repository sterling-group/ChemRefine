"""Read a single collected workflow after the caller has checked its execution receipt."""

from __future__ import annotations

import csv
import math
import os
import re
import stat
from contextlib import ExitStack
from dataclasses import dataclass
from io import StringIO
from pathlib import Path

from chemrefine import compute, input_tree, workflows
from chemrefine.errors import ConfigError, WriteRefusedError


@dataclass(frozen=True)
class Result:
    """A scalar only for a single row. Agreement compares energy, not SCF convergence.

    The CSV carries no convergence flag. Only the sealed water workflow can
    report convergence, from an explicit matching SCF runlog verdict.
    """

    folder: Path
    rows: int
    energy_hartree: float | None
    reference_hartree: float | None = None
    absolute_difference_hartree: float | None = None
    tolerance_hartree: float | None = None
    agrees: bool | None = None
    converged: bool | None = None


def _read(parent: input_tree.Directory, name: str, limit: int) -> bytes:
    """Bound each read and reject links, devices and files that change size."""
    with input_tree.file(parent, name) as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > limit:
            raise ValueError
        data = stream.read(info.st_size + 1)
        if len(data) != info.st_size:
            raise ValueError
        return data


def parse_energy(text: str) -> float:
    """Accept a finite decimal or scientific notation, never Python digit separators."""
    if not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", text.strip()):
        raise ValueError
    value = float(text)
    if not math.isfinite(value):
        raise ValueError
    return value


def _water_scf(outputs: input_tree.Directory) -> float | None:
    """Look for exactly one explicit convergence verdict in the sealed single-point runlog."""
    with ExitStack() as stack:
        parent = outputs
        try:
            for name in ("step1", "0"):
                input_tree.entry(parent, name)
                parent = stack.enter_context(input_tree.directory(Path(name), parent))
            input_tree.entry(parent, "step1_0.runlog")
        except FileNotFoundError:
            return None
        log = _read(parent, "step1_0.runlog", 1024**2).decode("utf-8")
    value = None
    for line in log.splitlines():
        line = line.strip()
        if line.lower().startswith("scf not converged"):
            raise ConfigError("Water runlog reports SCF nonconvergence.")
        if line.startswith("converged SCF energy"):
            match = re.fullmatch(r"converged SCF energy\s*=\s*([-+0-9.eE]+)", line)
            if value is not None or not match:
                raise ConfigError("Ambiguous SCF verdict in the water runlog.")
            value = float(match[1])
    return value


def read_result(folder: Path, *, water: bool, electronic: bool = False) -> Result:
    """Summarize steps.csv. Set water only for a confirmed bundled reference input."""
    try:
        with input_tree.directory(folder) as root:
            if water:
                expected = workflows.water_inputs()["step1.xyz"].encode()
                if _read(root, "step1.xyz", len(expected)) != expected:
                    raise ConfigError("Returned geometry differs from the water reference.")
            with input_tree.directory(Path("outputs"), root) as outputs:
                body = _read(outputs, "steps.csv", 16 * 1024**2)
                scf_energy = _water_scf(outputs) if water else None
    except (OSError, WriteRefusedError, ValueError):
        raise ConfigError(
            "Expected a readable outputs/steps.csv up to 16 MiB and, for water, step1.xyz."
        ) from None

    try:
        table = csv.DictReader(StringIO(body.decode("utf-8")), strict=True)
        fields = table.fieldnames or []
        if len(fields) != len(set(fields)):
            raise ValueError
        count = 0
        for row in table:
            count += 1
            if None in row or None in row.values():
                raise ValueError
            if (water or electronic) and (
                row["Step"] != "1"
                or row["Energy type"] != "electronic"
                or (electronic and row.get("Conformer", "0") != "0")
            ):
                raise ValueError
            energy = parse_energy(row["Energy (Hartree)"])
        if count == 0 or (water and count != 1):
            raise ValueError
    except (csv.Error, ValueError, KeyError):
        raise ConfigError("Invalid energy table in outputs/steps.csv.") from None

    if not water:
        return Result(folder, count, energy if count == 1 else None)
    # Accept a rounded eight-place report as well as the full precision energy.
    if scf_energy is not None and not (
        math.isclose(scf_energy, energy, rel_tol=0, abs_tol=1e-11) or round(scf_energy, 8) == energy
    ):
        raise ConfigError("Water SCF energy differs from the steps.csv result.")
    reference = workflows.slurm_reference()
    expected_energy = reference["energy_hartree"]
    tolerance = reference["tolerance_hartree"]
    difference = abs(energy - expected_energy)
    return Result(
        folder=folder,
        rows=count,
        energy_hartree=energy,
        reference_hartree=expected_energy,
        absolute_difference_hartree=difference,
        tolerance_hartree=tolerance,
        agrees=difference <= tolerance,
        converged=True if scf_energy is not None else None,
    )


def single_point_convergence(result: Result, *, water: bool, provider: bool) -> bool | None:
    """Validate an electronic single point without treating a missing verdict as success."""
    if water:
        if result.converged is not True or result.agrees is not True:
            raise ConfigError("The reference did not confirm both convergence and agreement.")
        return True
    try:
        with input_tree.directory(result.folder / "outputs") as outputs:
            data = _read(outputs, "steps.csv", 16 * 1024**2)
            (row,) = csv.DictReader(StringIO(data.decode("utf-8")), strict=True)
            if (
                row["Step"] != "1"
                or row["Energy type"] != "electronic"
                or row.get("Conformer", "0") != "0"
                or parse_energy(row["Energy (Hartree)"]) != result.energy_hartree
            ):
                raise ValueError
            with ExitStack() as stack:
                parent = outputs
                for name in ("step1", "0"):
                    try:
                        input_tree.entry(parent, name)
                    except FileNotFoundError:
                        # A minimal provider release can omit worker artifacts.
                        if provider:
                            return None
                        raise
                    parent = stack.enter_context(input_tree.directory(Path(name), parent))
                evidence = compute.decode_object(_read(parent, "step1_0.result.json", 16 * 1024**2))
                value = evidence["energy_hartree"]
                if (
                    evidence["converged"] is not True
                    or type(value) not in (int, float)
                    or value != result.energy_hartree
                ):
                    raise ValueError
                return True
    except (OSError, KeyError, TypeError, ValueError, csv.Error, WriteRefusedError, ConfigError):
        raise ConfigError(
            "Expected one electronic energy and consistent convergence evidence."
        ) from None
