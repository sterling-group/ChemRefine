"""Bounded local concentration trajectories and thermodynamic analysis for the desktop."""

from __future__ import annotations

import math
import re
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from flask import Blueprint, request
from numpy.typing import NDArray
from pydantic import Field, ValidationError
from scipy.integrate import solve_ivp
from scipy.linalg import expm

from chemrefine.catalog_models import canonical, digest
from chemrefine.errors import ConfigError
from chemrefine.gui import dynamics_thermo as thermo
from chemrefine.gui import kinetics, network, visuals
from chemrefine.gui.reaction import FigureInput
from chemrefine.quantities import BOLTZMANN

routes = Blueprint("dynamics", __name__, url_prefix="/api/dynamics")
Row = dict[str, Any]
Array = NDArray[np.float64]
_SLOT = threading.Lock()
_SAMPLES = 32
_SEED = 20270102


class Experiment(FigureInput):
    """A finite closed batch with a selected pressure and isotope-sensitive elementary step."""

    network: kinetics.Network | None = None
    species: str = Field(default="", max_length=4096)
    steps: str = Field(default="", max_length=8192)
    start_molar: float = Field(default=1, ge=1e-6, le=10)
    temperature: float = Field(ge=100, le=2000)
    temperature_end: float = Field(ge=100, le=2000)
    pressure: float = Field(ge=1e-3, le=1000)
    pressure_end: float = Field(ge=1e-3, le=1000)
    seconds: float = Field(ge=1e-9, le=1e5)
    selected: int = Field(ge=1, le=60)
    order: float = Field(ge=-3, le=3)
    kie: float = Field(ge=1e-3, le=1000)
    sigma: float = Field(ge=0, le=15)


@dataclass(frozen=True)
class _Channel:
    """One directed flux, referencing its original row for paired perturbations."""

    number: int
    lhs: Array
    rhs: Array
    reverse: bool
    barrier: float | None


@dataclass
class _System:
    """One in-memory batch model with its declared conservation weights."""

    names: list[str]
    initial: Array
    weight: Array
    products: list[int]
    channels: list[_Channel]
    steps: list[str]
    warnings: list[str]


def _side(text: str, names: list[str]) -> Array:
    """Read terms like A + 2 B without executing expressions or guessing formulae."""
    side = np.zeros(len(names))
    for piece in text.split("+"):
        match = re.fullmatch(r"(?:([1-3])\s+)?([A-Za-z][A-Za-z0-9_-]*)", piece.strip())
        if not match or match[2] not in names:
            raise ConfigError("Use defined species on both sides, such as A + 2 B -> C.")
        side[names.index(match[2])] += int(match[1] or 1)
    if side.sum() > 3:
        raise ConfigError("Each side may contain at most three molecules.")
    return side


def _manual(plan: Experiment) -> _System:
    """Validate mass closure and product roles before constructing stoichiometric rows."""
    names: list[str] = []
    products = []
    initial = []
    weights = []
    for name, value, weight, role in thermo.records(plan.species, 4, 18):
        if name in names or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,17}", name):
            raise ConfigError("Use unique short species names starting with a letter.")
        if role not in ("-", "product"):
            raise ConfigError("Set each role to product or -.")
        if role == "product":
            products.append(len(names))
        names.append(name)
        initial.append(thermo.number(value, 0, 10))
        weights.append(thermo.number(weight, 1e-3, 1e4))
    if not products or any(initial[i] for i in products) or max(initial) < 1e-6:
        raise ConfigError("Start products at zero and supply an initial reactant concentration.")
    channels = []
    steps = []
    for k, (label, forward, back) in enumerate(thermo.records(plan.steps, 3, 30)):
        left, right = label.split("->")
        a, b = _side(left, names), _side(right, names)
        if np.array_equal(a, b) or not math.isclose(
            float(a @ weights), float(b @ weights), rel_tol=1e-9
        ):
            raise ConfigError(f"Check conservation weights and stoichiometry in step {k + 1}.")
        if np.any(a[products]) or (back != "-" and np.any(b[products])):
            raise ConfigError("Products are absorbing. Remove reverse or outgoing product steps.")
        steps.append(label)
        channels.append(_Channel(k, a, b, False, thermo.number(forward, 0, 500)))
        if back != "-":
            channels.append(_Channel(k, b, a, True, thermo.number(back, 0, 500)))
    reached = set(np.flatnonzero(initial))
    for _ in names:
        for c in channels:
            if set(np.flatnonzero(c.lhs)) <= reached:
                reached.update(np.flatnonzero(c.rhs))
    if len(reached) != len(names):
        raise ConfigError("A species is unreachable from the initial mixture.")
    return _System(
        names,
        np.array(initial),
        np.array(weights),
        products,
        channels,
        steps,
        [
            "Fixed barriers at 1 M. Temperature is a sensitivity scan.",
            "Check elemental and charge balance independently of the supplied weights.",
        ],
    )


def _imported(plan: Experiment, model: kinetics.Network) -> _System:
    """Re-resolve pinned archives and apply all existing network eligibility checks."""
    if plan.species or plan.steps:
        raise ConfigError("Choose one network source.")
    checked = network.analyze(model.model_dump(mode="json"))
    if not checked["kinetics"]:
        raise ConfigError(checked["reason"])
    names = [s.label for s in model.states]
    identity = np.eye(len(names))
    channels = []
    for i, edge in enumerate(model.links):
        a, b = identity[edge.source], identity[edge.target]
        channels.append(_Channel(i, a, b, False, None))
        if edge.reverse:
            channels.append(_Channel(i, b, a, True, None))
    return _System(
        names,
        plan.start_molar * identity[model.start],
        np.ones(len(names)),
        [i for i, s in enumerate(model.states) if s.product],
        channels,
        [e.label for e in model.links],
        [
            *checked["warnings"],
            "Batch uses absorbing first-order products. Renewal and reset time are excluded.",
        ],
    )


def _rates(plan: Experiment, system: _System, t: float, p: float) -> tuple[Array, Array]:
    """Evaluate thermal rates once per grid point before paired barrier shifts."""
    rt = thermo.R * t
    prefactor = BOLTZMANN * t / thermo.H
    if plan.network is not None:
        model = plan.network.model_copy(
            update={"temperature": t, "sweep_end": None, "pressure_bar": p}
        )
        data = kinetics.calculate(model)
        if not data["kinetics"]:
            raise ConfigError(data["reason"])
        rates = np.array(data["kinetics"]["rates"])
        barriers = np.array(
            [
                -rt * math.log(k / (prefactor * model.links[c.number].transmission))
                for c, k in zip(system.channels, rates, strict=True)
            ]
        )
    else:
        barriers = np.asarray([c.barrier for c in system.channels], dtype=float)
        rates = prefactor * np.exp(-barriers / rt)
    for i, c in enumerate(system.channels):
        if c.number == plan.selected - 1:
            rates[i] *= p**plan.order
    return rates, barriers


class _Batch:
    """Use a matrix exponential for first-order systems and implicit BDF otherwise."""

    def __init__(self, system: _System) -> None:
        self.system = system
        self.left = np.stack([c.lhs for c in system.channels])
        self.stoich = np.stack([c.rhs - c.lhs for c in system.channels]).T
        self.linear = bool(np.all(self.left.sum(axis=1) == 1))
        self.balance = float(system.initial @ system.weight)
        self.deadline = time.monotonic() + 15

    def solve(self, rates: Array, times: Array) -> Array:
        """Require successful integration, nonnegative concentrations and conserved balance."""
        if time.monotonic() > self.deadline:
            raise ConfigError(
                "Trajectory budget exceeded. Reduce the time range or disable uncertainty."
            )
        initial = self.system.initial
        if not np.isfinite(rates).all() or min(rates) <= 0 or max(rates) * times[-1] > 1e12:
            raise ConfigError("The rates span an unsupported time scale. Check barriers or time.")
        if self.linear:
            matrix = (self.stoich * rates) @ self.left
            result = np.stack([expm(matrix * t) @ initial for t in times])
        else:
            calls = 0

            def derivative(t: float, values: Array) -> Array:
                nonlocal calls
                calls += 1
                if calls > 4000 or time.monotonic() > self.deadline:
                    raise ConfigError("The ODE solver exceeded its budget. Check rates and units.")
                return self.stoich @ (rates * np.prod(np.maximum(values, 0) ** self.left, axis=1))

            solution = solve_ivp(
                derivative,
                (0, float(times[-1])),
                initial,
                method="BDF",
                t_eval=times,
                rtol=2e-8,
                atol=1e-12,
            )
            if not solution.success or len(solution.t) != len(times):
                raise ConfigError(
                    "ODE integration failed. Shorten the duration or check input units."
                )
            result = solution.y.T
        if (
            not np.isfinite(result).all()
            or np.min(result) < -1e-9
            or np.max(np.abs(result @ self.system.weight - self.balance)) > 1e-6 * self.balance
        ):
            raise ConfigError(
                "Concentration or conservation checks failed. Inspect the model and scales."
            )
        return np.asarray(np.maximum(result, 0), dtype=float)


def _fractions(last: Array, system: _System) -> list[float] | None:
    """Only normalize products above numerical resolution."""
    products = last[system.products]
    return (products / products.sum()).tolist() if products.sum() > 1e-9 else None


def evolve(plan: Experiment) -> Row:
    """Propagate concentration trajectories, isotope effects and seeded uncertainty."""
    system = _manual(plan) if plan.network is None else _imported(plan, plan.network)
    if plan.selected > len(system.steps):
        raise ConfigError("Select an existing one-based reaction step.")
    if plan.temperature == plan.temperature_end or plan.pressure == plan.pressure_end:
        raise ConfigError("Choose distinct start and end values for both map axes.")
    if plan.network and plan.network.correction != "none" and plan.order:
        raise ConfigError(
            "Use zero extra pressure order when the network already corrects for pressure."
        )
    if plan.order == 0 and (not plan.network or plan.network.correction == "none"):
        system.warnings.append("Pressure order is zero. Rows at different pressures should agree.")
    if plan.network and plan.network.kind == "gibbs" and plan.network.sweep_end is None:
        system.warnings.append(
            "The sweep holds Gibbs energies fixed. Interpret it as sensitivity only."
        )
    batch = _Batch(system)
    times = np.linspace(0, plan.seconds, 81)
    base, barriers = _rates(plan, system, plan.temperature, plan.pressure)
    scale = np.array([plan.kie if c.number == plan.selected - 1 else 1.0 for c in system.channels])
    path = batch.solve(base, times)
    heavy = batch.solve(base / scale, times) if plan.kie != 1 else path
    light_total = sum(path[-1, system.products])
    heavy_total = sum(heavy[-1, system.products])
    ratio = float(light_total / heavy_total) if min(light_total, heavy_total) > 1e-9 else None
    samples = []
    if plan.sigma:
        rng = np.random.default_rng(_SEED)
        for _ in range(_SAMPLES):
            shifts = rng.normal(0, plan.sigma, len(system.steps))
            directed = np.array([shifts[c.number] for c in system.channels])
            if np.min(barriers + directed) < 0:
                continue
            trial = batch.solve(
                base * np.exp(-directed / (thermo.R * plan.temperature)), times[-1:]
            )
            samples.append(trial[-1])
        if len(samples) < _SAMPLES // 2:
            raise ConfigError("Too many uncertainty draws give negative barriers. Reduce the SD.")
        if len(samples) < _SAMPLES:
            system.warnings.append("Draws implying a negative barrier were excluded.")
    low, med, high = np.quantile(samples or [path[-1]], (0.05, 0.50, 0.95), axis=0)
    points = []
    temperatures = np.linspace(plan.temperature, plan.temperature_end, 5)
    pressures = np.geomspace(plan.pressure, plan.pressure_end, 5)
    selected = np.array([c.number == plan.selected - 1 for c in system.channels])
    for p in pressures:
        for t in temperatures:
            row: Row = {
                "temperature": float(t),
                "pressure": float(p),
                "fractions": None,
                "reason": "",
            }
            try:
                constants, dg = _rates(plan, system, float(t), float(p))
                last = batch.solve(constants, times[-1:])[-1]
                row["fractions"] = _fractions(last, system)
                if row["fractions"] is None:
                    row["reason"] = "Total product below 1 nM."
                deuterated = (
                    batch.solve(constants / scale, times[-1:])[-1] if plan.kie != 1 else last
                )
                row["heavy"] = _fractions(deuterated, system)
                for key, shift in (("lower", -plan.sigma), ("higher", plan.sigma)):
                    if not shift:
                        row[key] = row["fractions"]
                    elif min(dg[selected]) + shift >= 0:
                        modified = constants * np.exp(
                            -selected.astype(float) * shift / (thermo.R * t)
                        )
                        row[key] = _fractions(batch.solve(modified, times[-1:])[-1], system)
            except ConfigError as exc:
                row["reason"] = str(exc)
            points.append(row)
    return {
        "names": system.names,
        "products": system.products,
        "steps": system.steps,
        "initial": system.initial.tolist(),
        "times": times.tolist(),
        "light": path.tolist(),
        "heavy": heavy.tolist(),
        "ratio": ratio,
        "fractions": _fractions(path[-1], system),
        "rates": [
            {
                "step": c.number + 1,
                "reverse": c.reverse,
                "molecularity": int(c.lhs.sum()),
                "light": float(k),
                "heavy": float(k / s),
            }
            for c, k, s in zip(system.channels, base, scale, strict=True)
        ],
        "samples": len(samples),
        "seed": _SEED,
        "intervals": np.stack([low, med, high], axis=1).tolist() if samples else [],
        "grid": points,
        "temperatures": temperatures.tolist(),
        "pressures": pressures.tolist(),
        "solver": "matrix exponential" if batch.linear else "BDF",
        "balance_error": float(
            np.max(np.abs(path @ system.weight - batch.balance)) / batch.balance
        ),
        "warnings": system.warnings,
    }


@routes.post("/batch")
@routes.post("/span")
@routes.post("/ensemble")
@routes.post("/isotope")
def analyze() -> Row:
    """Run explicit desktop analyses on data only and retain no hidden solver state."""
    body = visuals.desktop_body(256 * 1024)
    action = request.path.rsplit("/", 1)[1]
    if not _SLOT.acquire(blocking=False):
        raise ConfigError("Another dynamics analysis is in progress.")
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            if action == "batch":
                result = evolve(Experiment.model_validate(body))
            elif action == "span":
                result = thermo.span(thermo.Cycle.model_validate(body))
            elif action == "ensemble":
                result = thermo.ensemble(thermo.Ensemble.model_validate(body))
            else:
                result = thermo.isotope(thermo.Isotopes.model_validate(body))
            canonical(result)
        return {"digest": digest({"action": action, "body": body}), **result}
    except ValidationError as exc:
        location = exc.errors(include_url=False, include_input=False)[0]["loc"]
        field = next((str(k) for k in location if k in Experiment.model_fields), "input")
        raise ConfigError(
            f"Check {field} in this {action} calculation and its allowed range."
        ) from None
    except (ArithmeticError, np.linalg.LinAlgError):
        raise ConfigError(
            "The solver hit a numerical limit. Check barrier units and rate scales, "
            "then try a shorter observation time."
        ) from None
    except (ValueError, TypeError, RecursionError):
        raise ConfigError(
            "Check table columns, finite numbers, units and numeric ranges."
        ) from None
    finally:
        _SLOT.release()
