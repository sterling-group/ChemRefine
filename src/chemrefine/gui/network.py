"""Private reaction-network analysis, trusted archive import and reviewed local exports."""

from __future__ import annotations

import csv
import hmac
import io
import math
from functools import lru_cache
from typing import Any, Literal

from flask import Blueprint, current_app
from pydantic import Field, ValidationError

from chemrefine import remote_wire as wire
from chemrefine.catalog import Catalog, default_root
from chemrefine.catalog_models import canonical
from chemrefine.errors import ConfigError
from chemrefine.gui import kinetics, reaction, visuals
from chemrefine.gui.reaction_plot import figure_bytes, plot_style

routes = Blueprint("network", __name__, url_prefix="/api/network")
Row = dict[str, Any]
_KINDS = {
    "energy_hartree": "electronic",
    "energy_zpe_hartree": "zpe",
    "enthalpy_hartree": "enthalpy",
    "gibbs_hartree": "gibbs",
}


def _archive(spec: reaction.Reaction) -> tuple[kinetics.Network, Row]:
    """Unify identical archived observations; never merge by title or structure ID."""
    if spec.reference != "first":
        raise ConfigError("Select a common first-state zero in Results before importing.")
    catalog = Catalog(default_root())
    data = reaction.profile(spec, lru_cache(maxsize=36)(catalog.get))
    states: list[Row] = []
    links: list[Row] = []
    index: dict[tuple[str, int, int], int] = {}
    shared: dict[tuple[str, int, int], tuple[int, int]] = {}
    blocked = ""
    for path in data["paths"]:
        last = None
        pending = None
        for p in path["points"]:
            key = (p["revision"], p["step"], p["index"])
            if p["converged"] is not True or p["terminated_normally"] is not True:
                blocked = (
                    "Kinetics require confirmed convergence and normal termination for all points."
                )
            if not (p["algorithm"] or p["xc"]):
                blocked = "Kinetics require method metadata for all points."
            if p["role"] == "ts":
                if last is None or pending is not None or key in index:
                    raise ConfigError(
                        "Each transition state needs a distinct minimum on both sides."
                    )
                frequencies = p["imaginary_freqs"]
                if not frequencies or len(frequencies) != 1 or frequencies[0][1] >= 0:
                    blocked = "An archived saddle lacks a single recorded imaginary mode."
                pending = p
                continue
            if key in shared or (
                pending and key == (pending["revision"], pending["step"], pending["index"])
            ):
                raise ConfigError("An observation cannot serve as both a minimum and a saddle.")
            if p["imaginary_freqs"] or p["imaginary_freqs"] is None:
                blocked = "Kinetics require a recorded absence of imaginary modes for minima."
            role = p["role"] == "product"
            if key not in index:
                index[key] = len(states)
                states.append({"label": p["label"], "energy": p["value"], "product": role})
            i = index[key]
            if states[i]["product"] != role:
                raise ConfigError("Assign a consistent product role to each archived observation.")
            if last is None:
                if i != 0 or role or p["role"] != "reactant":
                    raise ConfigError("Each pathway must begin with the same reactant observation.")
            else:
                if last == i or states[last]["product"]:
                    raise ConfigError("Check successive minima and terminal product roles.")
                duplicate = False
                if pending is not None:
                    ts = (pending["revision"], pending["step"], pending["index"])
                    if ts in shared:
                        if shared[ts] != (last, i):
                            raise ConfigError(
                                "A repeated saddle must link the same ordered states."
                            )
                        duplicate = True
                    shared[ts] = (last, i)
                if not duplicate:
                    links.append(
                        {
                            "label": pending["label"] if pending else "Unmeasured",
                            "energy": pending["value"] if pending else None,
                            "source": last,
                            "target": i,
                            "reverse": False,
                        }
                    )
                pending = None
            last = i
        if pending is not None or last is None or not states[last]["product"]:
            raise ConfigError("Each imported path must end with a product observation.")
    model = kinetics.Network.model_validate(
        {
            "title": spec.title,
            "kind": _KINDS[spec.field],
            "unit": spec.unit,
            "states": states,
            "links": links,
            "profile": spec,
        }
    )
    return model, {"blocked": blocked, "paths": data["paths"], "warnings": data["warnings"]}


def analyze(raw: Row) -> Row:
    """Re-resolve archive references before every preview, report and file export."""
    try:
        model = kinetics.Network.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(
            "Use finite numeric values, visible names and valid model ranges."
        ) from exc
    warnings = []
    archive = None
    blocked = ""
    if model.profile is not None:
        original, archive = _archive(model.profile)
        # Inferred conditions are never taken from a label in the browser.
        if (
            model.example
            or model.start
            or model.unit != original.unit
            or model.kind != original.kind
            or model.states != original.states
            or model.links != original.links
        ):
            raise ConfigError("A pinned observation or connection changed. Reimport the profile.")
        warnings.extend(archive["warnings"])
        warnings.append("Archived steps use forward directions only. Review directions and states.")
        blocked = archive["blocked"]
        if not model.reviewed:
            blocked = "Review the temperature, method, transition modes and step directions first."
    elif model.example:
        warnings.append(
            "Illustrative input. Values are not measurements or computed literature data."
        )
    else:
        warnings.append(
            "User model. Inputs and barrier assignments are not independently verified."
        )
    if model.kind == "hs":
        warnings.append(
            "H and S are fixed over this interval. Heat capacity changes are neglected."
        )
    if model.kind == "gibbs" and model.sweep_end is not None:
        warnings.append("Sensitivity only. Input Gibbs energies are held fixed during this sweep.")
    if model.correction != "none":
        warnings.append("Standard state conversion excludes solvation and nonideal activities.")
    result = kinetics.calculate(model, blocked)
    if result["sweep"] and any(p["reason"] for p in result["sweep"]):
        warnings.append("One or more temperatures have no kinetic solution. See the exported data.")
    result.update(
        {
            "model": model.model_dump(mode="json"),
            "unit": reaction.UNITS[model.unit][0],
            "warnings": list(dict.fromkeys(warnings)),
            "archive": archive,
            "assumptions": [
                "Single conserved center, effective first-order steps, fixed reservoir activities.",
                "The first arrival at any designated product ends the trajectory.",
                "Turnover assumes one product per cycle and independent renewal at the start.",
                "Boltzmann fractions describe a closed ensemble, not reactive yields.",
            ],
        }
    )
    return result


def _table(data: Row) -> bytes:
    """Numerical observables only. All user strings stay in the companion JSON."""
    out = io.StringIO(newline="")
    writer = csv.writer(out)
    writer.writerow(
        [
            "type",
            "index",
            "from",
            "to",
            "temperature_K",
            "energy",
            "units",
            "boltzmann",
            "selectivity",
            "residence_s",
            "barrier",
            "rate_per_s",
            "events_per_product",
            "rate_control",
        ]
    )
    t = data["temperature"]
    fit = data["kinetics"]
    energies = data["energies"]
    for i, g in enumerate(energies):
        writer.writerow(
            [
                "state",
                i + 1,
                None,
                None,
                t,
                g,
                data["unit"],
                data["boltzmann"][i] if data["boltzmann"] else None,
                fit["selectivity"][i] if fit else None,
                fit["residence_s"][i] if fit else None,
                None,
                None,
                None,
                None,
            ]
        )
    for i, edge in enumerate(data["model"]["links"]):
        a, b = edge["source"], edge["target"]
        g = data["saddles"][i]
        step = fit["steps"][i] if fit else {}
        for key, start, end in [("forward", a, b), ("reverse", b, a)]:
            if key == "reverse" and not edge["reverse"]:
                continue
            row = step.get(key, {})
            writer.writerow(
                [
                    key,
                    i + 1,
                    start + 1,
                    end + 1,
                    t,
                    g,
                    data["unit"],
                    None,
                    None,
                    None,
                    g - energies[start] if g is not None else None,
                    row.get("rate"),
                    row.get("events"),
                    step.get("control"),
                ]
            )
    return out.getvalue().encode()


def _sweep(data: Row) -> bytes:
    """Temperature response curves keyed by stable row numbers."""
    out = io.StringIO(newline="")
    writer = csv.writer(out)
    writer.writerow(["temperature_K", "frequency_per_s", "state", "boltzmann", "selectivity"])
    for p in data["sweep"]:
        for i, q in enumerate(p["boltzmann"]):
            writer.writerow(
                [
                    p["temperature"],
                    p["frequency"],
                    i + 1,
                    q,
                    p["selectivity"][i] if p["selectivity"] else None,
                ]
            )
    return out.getvalue().encode()


def render(data: Row, fmt: str) -> bytes:
    """Make a two-panel publication figure in physical units from the network summary."""
    from matplotlib.figure import Figure

    spec = data["model"]
    with plot_style():
        fig = Figure(figsize=(7.4, 4.3))
        ax, left = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.45, 1]})
        fig.subplots_adjust(top=0.76, bottom=0.22, left=0.12, right=0.97, wspace=0.42)
        fig.text(0.045, 0.93, spec["title"][:54], size=13, weight="bold", color="#193d56")
        kind = {"gibbs": "G", "hs": "G", "enthalpy": "H", "electronic": "E", "zpe": "E + ZPE"}[
            spec["kind"]
        ]
        model = (
            "Illustrative model"
            if spec["example"]
            else "Archive"
            if spec["profile"]
            else "User model"
        )
        fig.text(
            0.045,
            0.855,
            f"{model} · {data['temperature']:g} K · {len(spec['states'])} states"
            f" · {len(spec['links'])} steps",
            color="#486476",
        )
        n = len(spec["states"])
        names = [
            f"{i + 1} {v['label'][:10]}" if n <= 6 else str(i + 1)
            for i, v in enumerate(spec["states"])
        ]
        palette = ["#c76e28" if v["product"] else "#0b7c80" for v in spec["states"]]
        centers = list(range(n))
        ax.axhline(0, color="#b6c5ce", lw=0.7)
        ax.bar(centers, data["energies"], color=palette)
        for a in (ax, left):
            a.spines[["right", "top"]].set_visible(False)
            a.grid(axis="y", lw=0.5, color="#d7e2e8")
            a.set_axisbelow(True)
        spacing = max(1, math.ceil(n / 12))
        ax.set_xticks(
            centers[::spacing],
            names[::spacing],
            rotation=23 if n <= 6 else 0,
            ha="right" if n <= 6 else "center",
        )
        ax.set_ylabel(f"Relative {kind} ({data['unit']})")
        fit = data["kinetics"]
        if fit:
            ids = [i for i, v in enumerate(spec["states"]) if v["product"]]
            left.bar(range(len(ids)), [100 * fit["selectivity"][i] for i in ids], color="#c76e28")
            left.set_ylim(0, 100)
            left.set_xticks(
                range(0, len(ids), spacing),
                [names[i] for i in ids[::spacing]],
                rotation=24 if n <= 6 else 0,
                ha="right" if n <= 6 else "center",
            )
            left.set_ylabel("Product probability (%)")
            label = (
                "Renewal TOF" if spec["reset_seconds"] is not None else "Inverse mean passage time"
            )
            note = f"{label} = {fit['frequency']:.5g} /s · first-order steps"
        elif data["boltzmann"] is not None:
            left.bar(centers, [100 * q for q in data["boltzmann"]], color=palette)
            left.set_xticks(centers[::spacing], [str(i + 1) for i in centers[::spacing]])
            left.set_ylabel("Boltzmann fraction (%)")
            note = "Closed-ensemble weights only · kinetics unavailable"
        else:
            left.axis("off")
            left.text(0.0, 0.64, "No kinetic assignment", weight="bold", transform=left.transAxes)
            left.text(0.0, 0.54, "Use Gibbs energies for rates.", transform=left.transAxes)
            note = "Static comparison · no thermal populations"
        fig.text(0.047, 0.036, note, size=7, color="#486476")
        return figure_bytes(fig, fmt)


class _Preview(wire.Record):
    """Calculate without side effects."""

    spec: dict[str, Any]


class _Save(_Preview):
    """Authorize an export to an existing folder on the desktop."""

    approval: wire.Digest
    folder: str = Field(min_length=1, max_length=4096)
    confirm: Literal[True]


@routes.post("/import", defaults={"action": "import"})
@routes.post("/analyze", defaults={"action": "analyze"})
@routes.post("/export", defaults={"action": "export"})
def serve(action: str) -> Row:
    """Accept a local desktop request with no provider, engine or scheduler operations."""
    try:
        body = visuals.desktop_body(192 * 1024)
        if action == "import":
            model, _ = _archive(reaction.Reaction.model_validate(body))
            return {"model": model.model_dump(mode="json")}
        req = _Save.model_validate(body) if action == "export" else _Preview.model_validate(body)
        result = analyze(req.spec)
        seal = hmac.digest(
            current_app.extensions["catalog_review_key"],
            b"network/1\0" + canonical(result),
            "sha256",
        ).hex()
        if isinstance(req, _Save):
            if body.get("confirm") is not True or not hmac.compare_digest(req.approval, seal):
                raise ConfigError("Review the current network and confirm its export first.")
            files = {fmt: render(result, fmt) for fmt in ("svg", "pdf", "png")}
            files["csv"] = _table(result)
            if result["sweep"]:
                files["sweep.csv"] = _sweep(result)
            return visuals.save_capture(
                req.folder,
                "network",
                {"version": "chemrefine.network/1", "analysis": result},
                files,
            )
        return {"approval": seal, "view": result}
    except (ValueError, TypeError, OverflowError) as exc:
        raise ConfigError("Check your network, source references and analysis settings.") from exc
