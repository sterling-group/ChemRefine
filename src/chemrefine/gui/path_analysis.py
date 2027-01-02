"""Evidence for reviewing imaginary modes and ordered reaction paths, without a solver."""

from __future__ import annotations

import math
import re
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
from ase.data import atomic_numbers, covalent_radii

from chemrefine.errors import ConfigError
from chemrefine.gui.transfer_study import source_hash

Row = dict[str, Any]
_DATA = Path(__file__).resolve().parents[1] / "data"


def _number(value: str, bound: float = 1e5) -> float:
    """Bound external coordinates before vector arithmetic."""
    number = float(value)
    if not math.isfinite(number) or abs(number) > bound:
        raise ConfigError("An invalid or nonfinite number was found.")
    return number


def _field(comment: str, name: str) -> str:
    """Only recognize explicit unit-bearing keys. Ignore filenames, paths and commands."""
    match = re.search(r"(?:^|\s)" + name + r"=([^\s]+)", comment)
    return match[1].strip('"') if match else ""


def _parse(text: str, mode: bool) -> tuple[list[str], list[Row]]:
    """Require one stable row identity, valid elements and a bounded number of frames."""
    if not isinstance(text, str) or len(text) > 4_194_304:
        raise ConfigError("Use a file under 4 MiB.")
    lines = iter(text.splitlines())
    frames: list[Row] = []
    symbols: list[str] = []

    for header in lines:
        if not header.strip():
            continue
        n = int(header)
        if not 2 <= n <= 512 or len(frames) >= 512 or n * (len(frames) + 1) > 50000:
            raise ConfigError("Use 2-512 atoms, at most 512 frames and 50,000 coordinates.")
        comment = next(lines)
        if re.search(r"\blattice\s*=", comment, re.I) or (
            re.search(r"\bpbc\b", comment, re.I)
            and not re.fullmatch(
                r"(?i)(?:f|0|false)(?:\s+(?:f|0|false)){0,2}",
                next(iter(re.findall(r'(?i)\bpbc\s*=\s*"([^"]+)"', comment)), ""),
            )
        ):
            raise ConfigError("Only nonperiodic structures are supported.")
        names = []
        points = []
        vectors = []
        for _ in range(n):
            fields = next(lines).split()
            if len(fields) != (7 if mode else 4) or not atomic_numbers.get(fields[0]):
                raise ConfigError("Check element symbols and XYZ columns. A mode adds dx dy dz.")
            names.append(fields[0])
            points.append([_number(v) for v in fields[1:4]])
            if mode:
                vectors.append([_number(v) for v in fields[4:]])
        if symbols and names != symbols:
            raise ConfigError("Every frame must have the same atoms in the same order.")
        xyz = np.array(points)
        if np.min(np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=2) + np.eye(n)) <= 0.32:
            raise ConfigError("Two atoms overlap. Check the coordinates and angstrom units.")
        symbols = names
        energy = _field(comment, "energy_hartree")
        frames.append(
            {
                "positions": points,
                "vectors": vectors,
                "energy": _number(energy, 1e10) if energy else None,
                "header": comment,
            }
        )
    if (mode and len(frames) != 1) or (not mode and len(frames) < 2):
        raise ConfigError("Use one displacement frame or at least two ordered path frames.")
    return symbols, frames


def _threshold(a: str, b: str) -> float:
    """Match the desktop guide for molecular hydrogen and the usual covalent heuristic."""
    if a == b == "H":
        return 0.8
    return float(1.18 * (covalent_radii[atomic_numbers[a]] + covalent_radii[atomic_numbers[b]]))


def _contacts(
    symbols: list[str], start: list[list[float]], end: list[list[float]], mode: bool
) -> list[Row]:
    """Use displacement projections for modes and hysteresis for graph changes."""
    radii = [covalent_radii[atomic_numbers[s]] for s in symbols]
    changes = []
    for i, j in combinations(range(len(symbols)), 2):
        a, b = math.dist(start[i], start[j]), math.dist(end[i], end[j])
        r = radii[i] + radii[j]
        if mode:
            if min(a, b) > 1.65 * r or abs(b - a) < 0.08:
                continue
        elif not (min(a, b) <= _threshold(symbols[i], symbols[j]) and max(a, b) >= 1.32 * r):
            continue
        changes.append(
            {
                "rows": [i + 1, j + 1],
                "name": f"{symbols[i]}{i + 1}-{symbols[j]}{j + 1}",
                "start": a,
                "end": b,
                "change": b - a,
                "gained": b < a,
            }
        )
    return sorted(changes, key=lambda r: -abs(r["change"]))


def _mode(symbols: list[str], frame: Row) -> Row:
    """Normalize Cartesian vectors for display. Their orientation and scale are arbitrary."""
    text = frame["header"]
    freq = _number(_field(text, "frequency_cm1"))
    if freq >= 0:
        raise ConfigError("Use a negative frequency_cm1 for an imaginary displacement.")
    others = _field(text, "imaginary")
    counts = {}
    if others:
        for entry in others.split(","):
            i, val = entry.split(":")
            if int(i) < 0 or int(i) in counts or _number(val) >= 0:
                raise ValueError
            counts[int(i)] = _number(val)
        if counts.get(int(_field(text, "mode"))) != freq:
            raise ConfigError("The selected mode is inconsistent with the listed frequencies.")
    vectors = np.array(frame["vectors"])
    norm = np.linalg.norm(vectors, axis=1).max()
    if norm < 1e-12:
        raise ConfigError("The displacement vector is zero.")
    base = np.array(frame["positions"])
    delta = vectors * (0.32 / norm)
    changes = _contacts(symbols, (base - delta).tolist(), (base + delta).tolist(), True)
    verdict = "Mode count unreported"
    if counts:
        verdict = (
            "One reported imaginary mode"
            if len(counts) == 1
            else "Multiple imaginary modes · revisit the structure"
        )
    return {
        "symbols": symbols,
        "positions": base.tolist(),
        "vectors": delta.tolist(),
        "frequency": freq,
        "frequencies": list(counts.values()),
        "verdict": verdict,
        "changes": changes[:24],
        "method": _field(text, "method")[:80],
        "note": "The sign and amplitude are arbitrary. Inspect both directions. "
        "One imaginary mode alone cannot establish connectivity or convergence.",
    }


def _path(symbols: list[str], frames: list[Row], targets: str) -> Row:
    """Compare ordered endpoints and optionally two independent reference structures."""
    first, last = frames[0]["positions"], frames[-1]["positions"]
    changes = _contacts(symbols, first, last, False)
    verdict = "Endpoint contact changes" if changes else "No unambiguous contact changes"
    comparisons = []
    if targets.strip():
        sy, refs = _parse(targets, False)
        if sy != symbols or len(refs) != 2:
            raise ConfigError(
                "Provide two reference frames with the path's original atom ordering."
            )

        def graph(points: list[list[float]]) -> set[tuple[int, int]]:
            """Form a comparable endpoint adjacency set using the display cutoff."""
            return {
                (i, j)
                for i, j in combinations(range(len(sy)), 2)
                if math.dist(points[i], points[j]) <= _threshold(sy[i], sy[j])
            }

        a, b = graph(first), graph(last)
        x, y = (graph(ref["positions"]) for ref in refs)
        comparisons = [len(x ^ a), len(y ^ b), len(y ^ a), len(x ^ b)]
        if x == y:
            verdict = "Reference contact maps are indistinguishable"
        elif not sum(comparisons[:2]):
            verdict = "Both reference contact maps match"
        elif not sum(comparisons[2:]):
            verdict = "Reference maps match in reverse"
        else:
            verdict = "Endpoint mismatch · inspect atom mapping and distances"
    return {
        "symbols": symbols,
        "frames": [{"positions": f["positions"], "energy": f["energy"]} for f in frames],
        "changes": changes[:40],
        "total": len(changes),
        "comparisons": comparisons,
        "reference_digest": source_hash(targets) if targets.strip() else "",
        "verdict": verdict,
        "note": "Distance screen only. A change crosses 1.18 and 1.32 times summed covalent radii. "
        "Reference contacts use 1.18. For H-H the inner cutoff is 0.80 Å. "
        "Check atom mapping, metals, "
        "stereochemistry and endpoint minima independently.",
    }


def review(raw: Row) -> Row:
    """Read supplied numerical evidence only. Never resolve a filename from the request."""
    try:
        kind = raw["kind"]
        targets = raw.get("targets", "")
        if kind not in ("mode", "irc") or not isinstance(targets, str):
            raise ValueError
        name = raw.get("example")
        if name in ("good", "bad") and kind == "mode":
            text = (_DATA / f"ts_{name}.xyz").read_text(encoding="utf-8")
        elif name == "path" and kind == "irc":
            text = "".join(
                f"3\nIllustration · frame {i}\nH {-a} 0 0\nH 0 0 0\nH {b} 0 0\n"
                for i, (a, b) in enumerate(
                    ((1.8, 0.74), (1.18, 0.78), (0.93, 0.93), (0.78, 1.18), (0.74, 1.8))
                )
            )
        elif not name:
            text = raw["text"]
        else:
            raise ValueError
        symbols, frames = _parse(text, kind == "mode")
        data = _mode(symbols, frames[0]) if kind == "mode" else _path(symbols, frames, targets)
        return {**data, "example": name, "digest": source_hash(text), "text": text if name else ""}
    except (TypeError, ValueError, StopIteration, KeyError, OverflowError) as exc:
        raise ConfigError("Check the atom count, header, frequency and numerical columns.") from exc
