"""Finite differences, energy bookkeeping and diagnostics on explicit electronic data.

Each schema fixes units and the meaning of an input row. Tables keep full precision in
the response. A label is the comparison key, never an inferred atom correspondence.
"""

from __future__ import annotations

import csv
import hashlib
import math
import re
from typing import Any

from chemrefine.errors import ConfigError
from chemrefine.gui.visual_fields import scalar
from chemrefine.quantities import HARTREE_TO_KCALMOL

Table = dict[str, Any]
Data = list[tuple[str, list[float]]]

_HEADERS = {
    "nbo": "donor,acceptor,e2_kcal,gap_ha,fock_ha",
    "qtaim": "point,rho,lambda1,lambda2,lambda3",
    "eda": "state,electrostatic,pauli,orbital,dispersion,interaction",
    "nocv": "channel,nu,orbital_kcal",
    "strain": "coordinate,ab_ha,a_ha,b_ha,a_ref_ha,b_ref_ha",
    "fukui": "atom,q_minus,q_n,q_plus",
    "occupations": "orbital,occupation",
    "cc": "state,t1,d1",
}


def _nbo_lines(lines: list[str]) -> list[list[str]]:
    """Read one donor / acceptor block including printed stabilization energies.

    Reject truncated or starred numeric rows, and refuse to merge multiple spin
    or job sections. A numeric suffix belongs to the line with its orbital pair.
    """
    records: list[list[str]] = []
    if sum("SECOND ORDER PERTURBATION" in s.upper() for s in lines) > 1:
        raise ConfigError("Select a single NBO spin or job section.")
    for line in lines:
        if not re.match(r"^\d+\.", line):
            continue
        donor, _, suffix = line.partition("/")
        cells = suffix.rsplit(None, 3)
        if len(cells) != 4 or not re.match(r"^\s*\d+\.", cells[0]):
            raise ConfigError("Use complete numbered donor / acceptor lines.")
        records.append([donor, *cells])
    return records


def _read(kind: str, text: str) -> Data:
    """Accept a declared CSV or TSV header, or an isolated second-order NBO table."""
    expected = _HEADERS[kind]
    lines = [s.strip() for s in text.removeprefix("\ufeff").splitlines() if s.strip()]
    if not lines or any(len(s) > 1024 for s in lines):
        raise ConfigError("Supply a table with at most 1,024 characters per line.")
    if kind == "nbo" and lines[0].lower().split(",")[0] != "donor" and "\t" not in lines[0]:
        raw = _nbo_lines(lines)
    else:
        delimiter = "\t" if "\t" in lines[0] else ","
        try:
            head, *raw = csv.reader(lines, delimiter=delimiter, strict=True)
        except csv.Error:
            raise ConfigError("Check quotes in the delimited table.") from None
        if [h.strip().lower() for h in head] != expected.split(","):
            raise ConfigError("Use the column order " + expected)
    if not 1 <= len(raw) <= 500:
        raise ConfigError("Use 1 to 500 records in a single table.")
    cols = len(expected.split(","))
    result: Data = []
    seen: set[str] = set()
    for i, row in enumerate(raw, 1):
        if len(row) != cols:
            raise ConfigError(f"Record {i} needs {cols} columns.")
        left = 2 if kind == "nbo" else 1
        labels = [" ".join(s.split()) for s in row[:left]]
        if any(not s or len(s) > 80 or not s.isprintable() for s in labels):
            raise ConfigError(f"Use a short label in record {i}.")
        key = " → ".join(labels)
        try:
            numbers = [scalar(s.strip()) for s in row[left:]]
            if kind == "strain":
                key = str(scalar(key))
        except ValueError:
            raise ConfigError(f"Check numeric values in record {i}.") from None
        if key in seen:
            raise ConfigError(f"Repeated label in record {i}. Use one section and unique keys.")
        seen.add(key)
        result.append((key, numbers))
    return result


def _strain(data: Data) -> Table:
    """Reconstruct distortion and interaction along a single two-fragment path."""
    xs = [float(k) for k, _ in data]
    if len(xs) < 2 or xs not in (sorted(xs), sorted(xs, reverse=True)) or len(set(xs)) != len(xs):
        raise ConfigError(
            "Use at least two coordinates in strictly increasing or decreasing order."
        )
    a0, b0 = data[0][1][-2:]
    rows: list[list[Any]] = []
    for key, (ab, a, b, ref_a, ref_b) in data:
        if a0 != ref_a or b0 != ref_b:
            raise ConfigError("Use fixed isolated fragment reference energies along the path.")
        rows.append(
            [
                key,
                (ab - a0 - b0) * HARTREE_TO_KCALMOL,
                ((a - a0) + (b - b0)) * HARTREE_TO_KCALMOL,
                (ab - a - b) * HARTREE_TO_KCALMOL,
                (a - a0) * HARTREE_TO_KCALMOL,
                (b - b0) * HARTREE_TO_KCALMOL,
            ]
        )
    peak = max(rows, key=lambda row: float(row[1]))
    return {
        "columns": ["Coordinate", "Total", "Strain", "Interaction", "A strain", "B strain"],
        "rows": rows,
        "metrics": {"Peak coordinate": peak[0], "Peak ΔE": peak[1]},
        "note": "kcal/mol relative to separate reference fragments. The sampled maximum "
        "does not establish a transition state.",
    }


def _qtaim(data: Data) -> Table:
    """Classify supplied stationary points from the density Hessian in atomic units."""
    rows: list[list[Any]] = []
    kinds = ("Attractor", "Bond", "Ring", "Cage")
    for label, (rho, x, y, z) in data:
        if not (rho > 0 and x <= y <= z):
            raise ConfigError("Use \u03c1 > 0 and Hessian eigenvalues in ascending order.")
        kind = kinds[sum(v > 0 for v in (x, y, z))] if 0 not in (x, y, z) else "Degenerate"
        eps = abs(x / y) - 1 if kind == "Bond" else None
        if eps is not None and not math.isfinite(eps):
            raise ConfigError("Check the scale of the Hessian eigenvalues.")
        rows.append([label, rho, x + y + z, eps, x, y, z, kind])
    return {
        "columns": ["Point", "\u03c1", "∇²\u03c1", "Ellipticity", "λ₁", "λ₂", "λ₃", "Type"],
        "rows": rows,
        "metrics": {"Points": len(rows), "Bond CPs": sum(r[-1] == "Bond" for r in rows)},
        "note": "\u03c1 in e/bohr³ and derivatives in e/bohr⁵. Assumes verified critical points. "
        "Check near-zero curvatures and gradient residuals at the source.",
    }


def _eda(data: Data) -> Table:
    """Compare a reported interaction with a four-term decomposition."""
    rows: list[list[Any]] = []
    for state, values in data:
        total = math.fsum(values[:4])
        rows.append([state, values[4], *values[:4], total, values[4] - total])
    return {
        "columns": [
            "State",
            "Interaction",
            "Electrostatic",
            "Pauli",
            "Orbital",
            "Dispersion",
            "Sum",
            "Residual",
        ],
        "rows": rows,
        "metrics": {"States": len(rows), "Max |residual|": max(abs(r[-1]) for r in rows)},
        "note": "kcal/mol. Residual = reported interaction - sum of terms. Check rounding, "
        "omitted terms and whether dispersion is already included.",
    }


def _fukui(data: Data) -> Table:
    """Compute condensed vertical finite differences with net atomic charge signs."""
    rows: list[list[Any]] = []
    for atom, (minus, neutral, plus) in data:
        add = neutral - plus
        remove = minus - neutral
        rows.append([atom, add, remove, add - remove, (add + remove) / 2, minus, neutral, plus])
    a, b = (math.fsum(float(r[i]) for r in rows) for i in (1, 2))
    if max(abs(a - 1), abs(b - 1)) > 0.02:
        raise ConfigError("Both Fukui sums must be 1 ± 0.02. Check charge signs and missing atoms.")
    return {
        "columns": ["Atom", "f⁺", "f⁻", "Dual", "Radical", "q(N-1)", "q(N)", "q(N+1)"],
        "rows": rows,
        "metrics": {"Σ f⁺": a, "Σ f⁻": b, "Largest f⁺": max(rows, key=lambda r: float(r[1]))[0]},
        "note": "f⁺ measures electron addition and f⁻ removal. Dual = f⁺ - f⁻. "
        "Values depend on the charge partition. Negative values are retained.",
    }


def _other(kind: str, data: Data) -> Table:
    """Summarize perturbation records, deformation pairs or correlation diagnostics."""
    rows = [[name, *values] for name, values in data]
    if kind == "nbo":
        if any(e2 < 0 or gap <= 0 for _, (e2, gap, _) in data):
            raise ConfigError("Use stabilization magnitudes ≥ 0 and positive energy gaps.")
        best = max(data, key=lambda p: p[1][0])
        return {
            "columns": ["Donor → acceptor", "E(2) · kcal/mol", "Gap · Ha", "F(i,j) · Ha"],
            "rows": rows,
            "metrics": {"Largest E(2)": best[1][0], "Pair": best[0]},
            "note": "Reported second-order stabilization magnitudes. A small energy gap "
            "can compromise perturbation theory. Do not sum pairs as a binding energy.",
        }
    if kind == "nocv":
        if any(nu < 0 for _, (nu, _) in data):
            raise ConfigError("Provide the positive eigenvalue magnitude for each NOCV pair.")
        return {
            "columns": ["Pair", "ΔEorb · kcal/mol", "|\u03bd|"],
            "rows": [[key, energy, nu] for key, (nu, energy) in data],
            "metrics": {"Σ ΔEorb": math.fsum(v[1] for _, v in data), "Pairs": len(rows)},
            "note": "Pair contributions in kcal/mol. Compare this partial sum with the full "
            "orbital term from the same decomposition. Use a matching Δ\u03c1 cube for each pair.",
        }
    if kind == "occupations":
        if any(not 0 <= v[0] <= 2 for _, v in data):
            raise ConfigError("Use spin-summed spatial natural occupations between 0 and 2.")
        contributions = [v[0] * (2 - v[0]) for _, v in data]
        return {
            "columns": ["Orbital", "Occupation", "n(2-n)"],
            "rows": [[*row, val] for row, val in zip(rows, contributions, strict=True)],
            "metrics": {
                "Σ n": math.fsum(v[0] for _, v in data),
                "Σ n(2-n)": math.fsum(contributions),
            },
            "note": "Quadratic unpaired-electron index over supplied orbitals only. Dynamic "
            "correlation and open shells can also yield nonzero values.",
        }
    if any(min(v) < 0 for _, v in data):
        raise ConfigError("Diagnostic norms must be nonnegative.")
    return {
        "columns": ["State", "T1", "D1"],
        "rows": rows,
        "metrics": {"Max T1": max(v[0] for _, v in data), "Max D1": max(v[1] for _, v in data)},
        "note": "Reported coupled-cluster diagnostics. Compare like references and definitions. "
        "Large singles may reflect orbital relaxation. No universal pass threshold.",
    }


def table_data(kind: str, text: str) -> Table:
    """Parse one bounded table into numeric columns, traceable values and cautions."""
    if kind not in _HEADERS:
        raise ConfigError("Choose a supported bonding analysis.")
    data = _read(kind, text)
    analyses = {"strain": _strain, "qtaim": _qtaim, "eda": _eda, "fukui": _fukui}
    result = analyses[kind](data) if kind in analyses else _other(kind, data)
    result.update(
        kind=kind,
        digest=hashlib.sha256(text.encode()).hexdigest(),
        numeric=[
            i
            for i in range(1, len(result["columns"]))
            if any(isinstance(row[i], (float, int)) for row in result["rows"])
        ],
    )
    return result
