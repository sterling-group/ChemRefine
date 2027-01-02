"""Design and prioritize catalyst experiments from stated observations, never implied energies."""

from __future__ import annotations

import csv
import io
import itertools
import math
import re
from typing import Any, Literal

import numpy as np
from pydantic import Field, ValidationError

from chemrefine import remote_wire as wire
from chemrefine.catalog_models import digest
from chemrefine.errors import ConfigError

Row = dict[str, Any]
_AXES = ("metal", "ligand", "group", "spin")
_HEADER = ["id", *_AXES, "barrier", "selectivity", "source"]
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9 +._()/-]{0,38}")


class Design(wire.Record):
    """Explicit experimental design and hyperparameters in the selected response units."""

    metal: str = Field(max_length=512)
    ligand: str = Field(max_length=2048)
    group: str = Field(max_length=1024)
    spin: str = Field(max_length=64)
    observations: str = Field(max_length=524288, default="")
    target: Literal["barrier", "selectivity"] = "barrier"
    noise: float = Field(default=0.1, ge=0.000001, le=1000, allow_inf_nan=False)
    acquisition: Literal["improvement", "uncertainty"] = "improvement"
    count: int = Field(default=8, ge=1, le=128)


def _unique(text: str, axis: str) -> list[str]:
    """Disallow ambiguous names, duplicate levels and unsafe spreadsheet identifiers."""
    values = [v.strip() for v in text.split(",")]
    if len(values) != len(set(values)) or not all(_NAME.fullmatch(v) for v in values):
        raise ConfigError(f"Check the comma-separated {axis} choices. Use distinct short labels.")
    if axis == "spin" and any(not re.fullmatch(r"[1-9]|1\d|2[01]", s) for s in values):
        raise ConfigError("Give spin multiplicities as integers from 1 to 21.")
    return values


def identifier(row: Row) -> str:
    """Return the tuple's content ID independent of product ordering."""
    return "v" + digest([str(row[a]) for a in _AXES])[:16]


def _observations(raw: str, rows: dict[str, Row]) -> None:
    """Keep the reference ID in every row. Empty cells mean unmeasured responses."""
    reader = csv.DictReader(io.StringIO(raw.strip()))
    if reader.fieldnames != _HEADER:
        raise ConfigError("Use the exported CSV headers and case identifiers.")
    seen = set()
    for line, x in enumerate(reader, 2):
        key = x.get("id")
        if key not in rows or key in seen or None in x or any(rows[key][a] != x[a] for a in _AXES):
            raise ConfigError(f"Duplicate or mismatched design at CSV line {line}.")
        seen.add(key)
        item = rows[key]
        for k in ("barrier", "selectivity"):
            if x[k] is None:
                raise ValueError
            if not x[k].strip():
                continue
            y = float(x[k])
            if not math.isfinite(y) or (not 0 <= y <= (100 if k == "selectivity" else 1000)):
                raise ConfigError(f"Check the units or range of {k} at line {line}.")
            source = x["source"].strip()
            if not source or len(source) > 180 or source[0] in "=+-@" or not source.isprintable():
                raise ConfigError(f"Provide a source for line {line}.")
            item.update({k: y, "source": source})


def _posterior(plan: Design, rows: list[Row], labels: list[int], x: np.ndarray) -> None:
    """Zero-centered response, categorical Hamming kernel and independent Gaussian noise."""
    from scipy.linalg import solve_triangular
    from scipy.special import ndtr

    y = np.array([rows[i][plan.target] for i in labels], dtype=float)
    scale = max(float(y.std()), plan.noise)
    center = float(y.mean())
    obs = x[labels]
    k = np.exp(-0.75 * np.count_nonzero(obs[:, None, :] != obs[None, :, :], axis=2))
    chol = np.linalg.cholesky(k + np.eye(len(labels)) * ((plan.noise / scale) ** 2 + 1e-9))
    rhs = solve_triangular(chol, (y - center) / scale, lower=True)
    low = plan.target == "barrier"
    for pos in range(0, len(x), 128):
        test = x[pos : pos + 128]
        cross = np.exp(-0.75 * np.count_nonzero(obs[:, None, :] != test[None, :, :], axis=2))
        v = solve_triangular(chol, cross, lower=True)
        mean = center + scale * (v.T @ rhs)
        std = scale * np.sqrt(np.maximum(1.0 - (v**2).sum(axis=0), 1e-14))
        diff = y.min() - mean if low else mean - y.max()
        z = diff / std
        ei = diff * ndtr(z) + std * np.exp(-0.5 * z**2) / math.sqrt(2 * math.pi)
        for offset, m in enumerate(mean):
            item = rows[pos + offset]
            if item[plan.target] is not None:
                continue
            item.update(
                mean=float(m),
                sigma=float(std[offset]),
                score=float(ei[offset] if plan.acquisition == "improvement" else std[offset]),
            )


def design(raw: Row) -> Row:
    """Build a bounded categorical design, non-dominated observations and next experiments."""
    try:
        p = Design.model_validate(raw)
        axes = [_unique(getattr(p, k), k) for k in _AXES]
        if math.prod(map(len, axes)) > 4096:
            raise ConfigError("Reduce the design to 4,096 combinations.")
        rows = []
        for levels in itertools.product(*axes):
            row: Row = dict(zip(_AXES, levels, strict=True))
            row.update(
                id=identifier(row),
                barrier=None,
                selectivity=None,
                source="",
                pareto=False,
                mean=None,
                sigma=None,
                score=None,
            )
            rows.append(row)
        if p.observations.strip():
            _observations(p.observations, {r["id"]: r for r in rows})
    except (ValueError, KeyError, AttributeError, csv.Error, ValidationError) as e:
        raise ConfigError("Check the design, numbers and CSV column order.") from e
    known = [i for i, r in enumerate(rows) if r[p.target] is not None]
    if len(known) > 512:
        raise ConfigError("Choose at most 512 labelled training points.")
    paired = sorted(
        [r for r in rows if None not in (r["barrier"], r["selectivity"])],
        key=lambda r: (r["barrier"], -r["selectivity"]),
    )
    best = -math.inf
    prior = None
    for item in paired:
        key = (item["barrier"], item["selectivity"])
        item["pareto"] = key == prior or key[1] > best
        if item["pareto"]:
            best, prior = key[1], key
    codes = np.array(
        [[axis.index(r[a]) for a, axis in zip(_AXES, axes, strict=True)] for r in rows], dtype=int
    )
    remaining = [i for i, r in enumerate(rows) if r[p.target] is None]
    model = len(known) >= 3
    if model:
        _posterior(p, rows, known, codes)
        remaining.sort(key=lambda i: -rows[i]["score"])
    else:
        # Greedily cover the unmeasured space before fitting any response model.
        d = np.full(len(rows), 5)
        for j in known:
            d = np.minimum(d, (codes != codes[j]).sum(axis=1))
        for i in range(min(len(remaining), p.count)):
            k = max(range(i, len(remaining)), key=lambda j: d[remaining[j]])
            remaining[i], remaining[k] = remaining[k], remaining[i]
            d = np.minimum(d, (codes != codes[remaining[i]]).sum(axis=1))
    for rank, index in enumerate(remaining[: p.count], 1):
        rows[index]["rank"] = rank
    ordered = [rows[i] for i in remaining + known]
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=_HEADER, extrasaction="ignore")
    w.writeheader()
    w.writerows(ordered)
    return {
        "rows": ordered,
        "training": len(known),
        "fitted": model,
        "front": sum(r["pareto"] for r in rows),
        "csv": out.getvalue(),
        "unit": "kJ/mol" if p.target == "barrier" else "%",
        "signature": digest(p.model_dump()),
    }
