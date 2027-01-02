"""Effective unimolecular reaction networks with explicitly absorbing product states.

The probabilities solve the embedded first-jump chain. Waiting times retain SI
units of seconds. The optional renewal rate counts exactly one product per reset.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
from pydantic import Field

from chemrefine.errors import ConfigError
from chemrefine.gui import reaction
from chemrefine.quantities import BOLTZMANN, MOLAR_GAS_CONSTANT

_H = 6.62607015e-34  # Planck constant, J s, exact in SI
Row = dict[str, Any]


class _Site(reaction.FigureInput):
    """Relative energy, entropy and number of independent solutes in this state."""

    label: str = Field(min_length=1, max_length=30)
    entropy: float = Field(default=0.0, ge=-1e5, le=1e5)
    molecules: int = Field(default=1, ge=1, le=32)
    degeneracy: int = Field(default=1, ge=1, le=10000)


class State(_Site):
    """A reactant, intermediate or absorbing product."""

    energy: float = Field(ge=-1e6, le=1e6)
    product: bool = False


class Link(_Site):
    """A saddle shared by both directions, or an unmeasured connection."""

    source: int = Field(ge=0, lt=36)
    target: int = Field(ge=0, lt=36)
    energy: float | None = Field(default=None, ge=-1e6, le=1e6)
    reverse: bool = False
    transmission: float = Field(default=1.0, gt=0, le=1)


class Network(reaction.FigureInput):
    """One model in common units and with one reference throughout."""

    title: str = Field(min_length=1, max_length=60)
    kind: Literal["gibbs", "hs", "electronic", "enthalpy", "zpe"]
    unit: Literal["kcal", "kj", "ha"]
    states: list[State] = Field(min_length=1, max_length=36)
    links: list[Link] = Field(max_length=60)
    start: int = Field(default=0, ge=0, lt=36)
    temperature: float = Field(default=298.15, ge=1, le=5000)
    sweep_end: float | None = Field(default=None, ge=1, le=5000)
    correction: Literal["none", "pressure", "solution"] = "none"
    pressure_bar: float = Field(default=1.01325, ge=1e-12, le=1e5)
    molarity: float = Field(default=1.0, ge=1e-12, le=1e4)
    reset_seconds: float | None = Field(default=None, ge=0, le=1e12)
    profile: reaction.Reaction | None = None
    reviewed: bool = False
    example: bool = False

    def verify(self) -> None:
        """Reject corrupt topology, silent reinterpretation and unused corrections."""
        n = len(self.states)
        if self.start >= n or self.states[self.start].product:
            raise ConfigError("Select a non-product starting state.")
        if self.kind != "hs" and any(v.entropy for v in [*self.states, *self.links]):
            raise ConfigError("Use the H and S model for nonzero entropy inputs.")
        if self.kind not in ("gibbs", "hs") and (
            self.sweep_end is not None
            or self.correction != "none"
            or self.reset_seconds is not None
            or any(v.degeneracy != 1 for v in [*self.states, *self.links])
        ):
            raise ConfigError("Thermal corrections and rates require Gibbs energies or H and S.")
        if self.correction == "none" and any(v.molecules != 1 for v in [*self.states, *self.links]):
            raise ConfigError("Select a standard-state correction before entering solute counts.")
        for edge in self.links:
            i, j = edge.source, edge.target
            if i == j or max(i, j) >= n:
                raise ConfigError("Connect two different states in the network.")
            if self.states[i].product or (self.states[j].product and edge.reverse):
                raise ConfigError(
                    "Products are absorbing. Remove outgoing and reverse product steps."
                )


def conversion(unit: str) -> float:
    """Return joules per mole per unit of the entered energy."""
    return 1000 * reaction.UNITS["kj"][1] / reaction.UNITS[unit][1]


def _thermal(model: Network, t: float) -> tuple[list[float], list[float | None], float, float]:
    """Compute effective state energies in entered units. Entropies are J/mol/K."""
    factor = conversion(model.unit)
    rt = MOLAR_GAS_CONSTANT * t / factor
    change = 0.0
    if model.correction != "none":
        ratio = model.molarity * MOLAR_GAS_CONSTANT * t / (100 * model.pressure_bar)
        change = rt * math.log(ratio) * (1 if model.correction == "pressure" else -1)

    def shift(v: _Site) -> float:
        return -v.entropy * t / factor + v.molecules * change - rt * math.log(v.degeneracy)

    origin = model.states[model.start]
    zero = origin.energy + shift(origin)
    states = [(s.energy + shift(s)) - zero for s in model.states]
    saddles = [None if e.energy is None else e.energy + shift(e) - zero for e in model.links]
    return states, saddles, change, rt


def _reach(adjacency: list[set[int]], frontier: set[int]) -> int:
    """Count reachable vertices, including the supplied start set."""
    visited = set(frontier)
    while frontier:
        nxt = frontier.pop()
        for i in adjacency[nxt] - visited:
            visited.add(i)
            frontier.add(i)
    return len(visited)


def _topology(model: Network) -> str:
    """An absorbing model must eventually release a product from every start."""
    n = len(model.states)
    products = {i for i, s in enumerate(model.states) if s.product}
    if not products:
        return "Mark at least one absorbing product to calculate first-passage kinetics."
    adj: list[set[int]] = [set() for _ in range(n)]
    back: list[set[int]] = [set() for _ in range(n)]
    for edge in model.links:
        adj[edge.source].add(edge.target)
        back[edge.target].add(edge.source)
        if edge.reverse:
            adj[edge.target].add(edge.source)
            back[edge.source].add(edge.target)
    if _reach(adj, {model.start}) != n:
        return "A state cannot be reached from the start. Connect or remove it."
    if _reach(back, products) != n:
        return "A trapped component has no route to a product. Check step directions."
    return ""


class _Ineligible(ValueError):
    """A valid energy diagram can still lack a physically interpretable rate."""


def _channels(
    model: Network, t: float, states: list[float], saddles: list[float | None], rt: float
) -> list[tuple[int, int, int, float]]:
    """Generate first-order transition-state rates with a shared reversible saddle."""
    channels = []
    for number, (edge, ts) in enumerate(zip(model.links, saddles, strict=True)):
        if ts is None:
            raise _Ineligible("Every kinetic step needs a transition-state free energy.")
        i, j = edge.source, edge.target
        if ts < max(states[i], states[j]):
            raise _Ineligible(f"Step {number + 1} has a transition state below an endpoint.")
        directions = ((i, j), (j, i)) if edge.reverse else ((i, j),)
        for start, end in directions:
            exponent = (ts - states[start]) / rt
            rate = edge.transmission * BOLTZMANN * t / _H * math.exp(-exponent)
            if rate < 1e-250:
                raise _Ineligible("Rate outside the numerical range. Check units and temperature.")
            channels.append((number, start, end, rate))
    return channels


def _solve(
    model: Network,
    channels: list[tuple[int, int, int, float]],
    perturb: int | None = None,
) -> Row:
    """Solve expected visit counts, residence times and splitting probabilities."""
    n = len(model.states)
    jump = np.zeros((n, n))
    rates = []
    for number, i, j, rate in channels:
        # Raise one saddle by 0.001 RT, perturbing both directions together.
        actual = rate * math.exp(-0.001) if number == perturb else rate
        jump[i, j] += actual
        rates.append(actual)
    escape = jump.sum(axis=1)
    transient = [i for i, s in enumerate(model.states) if not s.product]
    jump[transient, :] /= escape[transient, None]
    matrix = np.eye(n) - jump.T
    initial = np.zeros(n)
    initial[model.start] = 1
    try:
        condition = float(np.linalg.cond(matrix))
        visits = np.linalg.solve(matrix, initial)
    except np.linalg.LinAlgError as exc:
        raise _Ineligible("Network matrix is singular. Review cycles and barrier units.") from exc
    if (
        not math.isfinite(condition)
        or condition > 1e10
        or not np.isfinite(visits).all()
        or np.min(visits) < 0
        or np.max(np.abs(matrix @ visits - initial)) > 1e-7
    ):
        raise _Ineligible("Unstable kinetic solve. Review trapped cycles and barrier units.")
    times = np.zeros(n)
    times[transient] = visits[transient] / escape[transient]
    splitting = [float(v) if s.product else 0.0 for s, v in zip(model.states, visits, strict=True)]
    mean_time = float(times.sum())
    if not math.isfinite(mean_time) or mean_time <= 0 or abs(math.fsum(splitting) - 1) > 1e-7:
        raise _Ineligible("The product balance did not close. Review the proposed network.")
    return {
        "condition": condition,
        "passage_s": mean_time,
        "frequency": 1 / (mean_time + (model.reset_seconds or 0.0)),
        "residence_s": times.tolist(),
        "selectivity": splitting,
        "rates": rates,
        "events": [float(times[c[1]] * rate) for c, rate in zip(channels, rates, strict=True)],
    }


def _frame(model: Network, t: float, reason: str, *, primary: bool) -> Row:
    """Return thermochemistry even when the network is open or underdetermined."""
    values, ts, correction, rt = _thermal(model, t)
    weights = None
    if model.kind in ("gibbs", "hs"):
        w = [math.exp(-(v - min(values)) / rt) for v in values]
        weights = [v / math.fsum(w) for v in w]
    result: Row = {
        "temperature": t,
        "correction": correction,
        "energies": values,
        "saddles": ts,
        "boltzmann": weights,
        "reason": reason,
        "kinetics": None,
    }
    if reason:
        return result
    try:
        channels = _channels(model, t, values, ts, rt)
        sol = _solve(model, channels)
        if primary:
            steps: list[Row] = [
                {"forward": None, "reverse": None, "control": None} for e in model.links
            ]
            for c, events in zip(channels, sol["events"], strict=True):
                number, i, _, k = c
                steps[number]["forward" if model.links[number].source == i else "reverse"] = {
                    "rate": k,
                    "events": events,
                }
            for idx, step in enumerate(steps):
                trial = _solve(model, channels, idx)
                step["control"] = math.log(sol["frequency"] / trial["frequency"]) / 0.001
            sol["steps"] = steps
        result["kinetics"] = sol
    except _Ineligible as exc:
        result["reason"] = str(exc)
    return result


def calculate(model: Network, blocked: str = "") -> Row:
    """Evaluate a reviewed model, optionally across a 21-temperature sensitivity grid."""
    model.verify()
    reason = blocked or _topology(model)
    if model.kind not in ("gibbs", "hs"):
        reason = "This profile is not a Gibbs energy surface. No thermal probabilities or rates."
    result = _frame(model, model.temperature, reason, primary=True)
    result["sweep"] = []
    if model.sweep_end is not None:
        if model.sweep_end == model.temperature:
            raise ConfigError("Use two distinct temperatures for a sweep.")
        for t in np.linspace(model.temperature, model.sweep_end, 21):
            point = _frame(model, float(t), reason, primary=False)
            fit = point["kinetics"]
            result["sweep"].append(
                {
                    "temperature": float(t),
                    "frequency": fit["frequency"] if fit else None,
                    "selectivity": fit["selectivity"] if fit else None,
                    "boltzmann": point["boltzmann"],
                    "reason": point["reason"],
                }
            )
    return result
