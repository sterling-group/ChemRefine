"""Energetic span, vibrational free energies, conformer sums and isotope sensitivity."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from pydantic import Field
from scipy.special import logsumexp

from chemrefine.errors import ConfigError
from chemrefine.gui.reaction import FigureInput
from chemrefine.quantities import BOLTZMANN, MOLAR_GAS_CONSTANT

Row = dict[str, Any]
H = 6.62607015e-34
R = MOLAR_GAS_CONSTANT * 1e-3
_C = 29979245800.0
_BAV = 1e-44


class Cycle(FigureInput):
    """Ordered resting states, each paired with the saddle that follows it."""

    temperature: float = Field(ge=100, le=2000)
    delta: float = Field(ge=-1000, lt=0)
    text: str = Field(min_length=1, max_length=8192)


class Ensemble(FigureInput):
    """One positive spectrum per conformer, shared cutoff and temperature."""

    temperature: float = Field(ge=100, le=2000)
    cutoff: float = Field(ge=1, le=500)
    text: str = Field(min_length=1, max_length=32768)


class Isotopes(FigureInput):
    """Paired reactant and first-order saddle modes for two isotopologues."""

    temperature: float = Field(ge=100, le=2000)
    cutoff: float = Field(ge=1, le=500)
    light: str = Field(min_length=1, max_length=8192)
    heavy: str = Field(min_length=1, max_length=8192)
    correction: float = Field(default=0, ge=-100, le=100)


def records(text: str, width: int, limit: int = 30) -> list[list[str]]:
    """Bound the tiny editable input tables and reject invisible columns."""
    rows = [[v.strip() for v in line.split("|")] for line in text.splitlines() if line.strip()]
    if not 1 <= len(rows) <= limit or any(
        len(row) != width or any(not v or not v.isprintable() for v in row) for row in rows
    ):
        raise ConfigError(f"Supply 1 to {limit} rows, each with {width} fields separated by |.")
    return rows


def number(text: str, lo: float, hi: float) -> float:
    """Parse one finite quantity, including scientific notation."""
    value = float(text)
    if not lo <= value <= hi:
        raise ConfigError(f"Enter a finite number from {lo} to {hi}.")
    return value


def _names(rows: list[list[str]]) -> list[str]:
    """Use unique figure labels for every cycle intermediate or conformer."""
    names = [row[0] for row in rows]
    if len(set(names)) != len(names) or any(len(name) > 30 for name in names):
        raise ConfigError("Choose unique names of up to 30 characters.")
    return names


def span(plan: Cycle) -> Row:
    """Evaluate the full single-cycle span expression in log space, including wraparound."""
    rows = records(plan.text, 3)
    names = _names(rows)
    g = np.array([number(row[1], -1000, 1000) for row in rows])
    ts = np.array([number(row[2], -1000, 1000) for row in rows])
    if np.any(ts < np.maximum(g, np.r_[g[1:], g[0] + plan.delta])):
        raise ConfigError("Each saddle must be at or above both adjacent intermediates.")
    n = len(g)
    # Row i denotes the transition state immediately following intermediate i.
    cost = ts[:, None] - g[None, :] + np.triu(np.full((n, n), plan.delta), k=1)
    i, j = np.unravel_index(cost.argmax(), cost.shape)
    rt = R * plan.temperature
    logsum = float(logsumexp(cost / rt))
    lograte = (
        math.log(BOLTZMANN * plan.temperature / H) + math.log(-math.expm1(plan.delta / rt)) - logsum
    )
    weights = np.exp(cost / rt - logsum)
    return {
        "span": float(cost[i, j]),
        "tdts": int(i),
        "tdi": int(j),
        "log10_tof": lograte / math.log(10),
        "tof": math.exp(lograte) if lograte > -700 else None,
        "terms": cost.tolist(),
        "states": [
            {
                "name": name,
                "intermediate": float(g[k]),
                "saddle": float(ts[k]),
                "i_share": float(weights[:, k].sum()),
                "ts_share": float(weights[k].sum()),
            }
            for k, name in enumerate(names)
        ],
    }


def _spectrum(raw: str, saddle: bool = False) -> list[float]:
    """Count all modes and reject missing or spurious imaginary frequencies."""
    modes = [number(v, -10000, 10000) for v in raw.replace(",", " ").split()]
    if (
        not 1 <= len(modes) <= 400
        or any(v == 0 for v in modes)
        or sum(v < 0 for v in modes) != int(saddle)
    ):
        raise ConfigError(
            "Use positive modes for minima and exactly one negative TS mode. Omit rigid motions."
        )
    return modes


def vibrations(modes: list[float], t: float, cutoff: float) -> Row:
    """Grimme entropy interpolation with harmonic ZPE and thermal vibrational energy."""
    zpe = thermal = sho = sqr = 0.0
    for nu in modes:
        if nu < 0:
            continue
        x = H * _C * nu / (BOLTZMANN * t)
        excitation = x / math.expm1(x)
        harmonic = excitation - math.log(-math.expm1(-x))
        inertia = H / (8 * math.pi**2 * _C * nu)
        reduced = inertia * _BAV / (inertia + _BAV)
        rotor = 0.5 * (1 + math.log(8 * math.pi**3 * reduced * BOLTZMANN * t / H**2))
        weight = 1 / (1 + (cutoff / nu) ** 4)
        zpe += 0.5 * x * R * t
        thermal += excitation * R * t
        sho += harmonic * R
        sqr += (weight * harmonic + (1 - weight) * rotor) * R
    return {
        "zpe": zpe,
        "thermal": thermal,
        "s_ho": sho * 1000,
        "s_q": sqr * 1000,
        "g_ho": zpe + thermal - t * sho,
        "g_q": zpe + thermal - t * sqr,
    }


def ensemble(plan: Ensemble) -> Row:
    """Combine a common energy reference and vibrational free energy without rounding."""
    raw = records(plan.text, 4)
    _names(raw)
    rows = []
    counts = set()
    for name, base, multiplicity, spectrum in raw:
        modes = _spectrum(spectrum)
        counts.add(len(modes))
        g = int(multiplicity)
        if not 1 <= g <= 10000:
            raise ConfigError("Use an integer conformer degeneracy between 1 and 10000.")
        vib = vibrations(modes, plan.temperature, plan.cutoff)
        energy = number(base, -1e9, 1e9)
        rows.append(
            {
                "name": name,
                "base": energy,
                "degeneracy": g,
                **vib,
                "g": energy + vib["g_q"],
                "low": sum(v < plan.cutoff for v in modes),
            }
        )
    if len(counts) != 1:
        raise ConfigError("Use the same number of positive modes for every conformer.")
    rt = R * plan.temperature
    minimum = min(row["g"] for row in rows)
    logw = np.array([math.log(row["degeneracy"]) - (row["g"] - minimum) / rt for row in rows])
    total = float(logsumexp(logw))
    for row, weight in zip(rows, logw, strict=True):
        row.update(weight=math.exp(float(weight) - total), relative=row["g"] - minimum)
    return {"rows": rows, "g": minimum - rt * total, "lowering": -rt * total, "count": counts.pop()}


def isotope(plan: Isotopes) -> Row:
    """Vibrational transition-state isotope factor and optional external term."""
    states = []
    counts = []
    for spectrum in (plan.light, plan.heavy):
        values = records(spectrum, 2, 1)[0]
        reactant, ts = _spectrum(values[0]), _spectrum(values[1], True)
        if len(reactant) != len(ts):
            raise ConfigError(
                "Include the negative mode in each TS spectrum and match total counts."
            )
        counts.append(len(reactant))
        a = vibrations(reactant, plan.temperature, plan.cutoff)
        b = vibrations(ts, plan.temperature, plan.cutoff)
        states.append(
            {
                "reactant": a,
                "ts": b,
                "imaginary": min(ts),
                "barrier": b["g_q"] - a["g_q"],
                "ho": b["g_ho"] - a["g_ho"],
            }
        )
    if counts[0] != counts[1]:
        raise ConfigError("Match light and heavy isotopologue mode counts.")
    delta = states[1]["barrier"] - states[0]["barrier"] + plan.correction
    exponent = delta / (R * plan.temperature)
    return {
        "states": states,
        "difference": delta,
        "log10": exponent / math.log(10),
        "kie": math.exp(exponent) if abs(exponent) < 700 else None,
    }
