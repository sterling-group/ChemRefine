"""Experimental spectrum overlays and assignments, restricted to the local desktop."""

from __future__ import annotations

import csv
import io
import math
import re
from typing import Any, Literal

import numpy as np
from flask import Blueprint, request
from numpy.typing import ArrayLike
from pydantic import Field, ValidationError
from scipy.constants import c, electron_volt, h
from scipy.signal import find_peaks

from chemrefine import remote_wire as wire
from chemrefine.catalog_models import digest
from chemrefine.errors import ConfigError
from chemrefine.gui import sketch, spectroscopy_mass, spectroscopy_modes, visual_spectra, visuals
from chemrefine.gui.visual_fields import scalar

routes = Blueprint("spectroscopy", __name__, url_prefix="/api/spectroscopy")
Row = dict[str, Any]


def compare(
    simulated_x: ArrayLike, simulated_y: ArrayLike, experimental_text: str, shift: float = 0.0
) -> Row:
    """Fit a nonnegative amplitude on shared experimental points for all spectrum panels.

    The explicit additive shift applies to the prediction axis. No baseline removal,
    automatic alignment, smoothing or extrapolation takes place.
    """
    try:
        samples = []
        for line in experimental_text.lstrip("\ufeff").splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            x, y = line.split(",") if "," in line else line.split()
            samples.append((scalar(x.strip()), scalar(y.strip())))
            if len(samples) > 20000:
                raise ValueError
        if not 3 <= len(samples) <= 20000 or not math.isfinite(shift) or abs(shift) > 1e12:
            raise ValueError
        obs_x, obs = np.asarray(sorted(samples)).T
        axes = np.asarray(simulated_x, dtype=float) + shift
        prediction = np.asarray(simulated_y, dtype=float)
        if axes.ndim != 1 or len(axes) < 2 or axes.shape != prediction.shape:
            raise ValueError
        order = np.argsort(axes)
        axes = axes[order]
        prediction = prediction[order]
        if any(
            not np.isfinite(a).all() or np.abs(a).max() > 1e50
            for a in (axes, prediction, obs_x, obs)
        ):
            raise ValueError
        if np.any(np.diff(axes) <= 0) or np.any(np.diff(obs_x) <= 0):
            raise ValueError
    except (ValueError, TypeError, OverflowError):
        raise ConfigError("Use 3-20,000 finite x,y measurements with unique axis values.") from None
    overlap = (obs_x >= axes[0]) & (obs_x <= axes[-1])
    if overlap.sum() < 3:
        raise ConfigError("At least three measurements must overlap the predicted range.")
    grid = obs_x[overlap]
    observed = obs[overlap]
    raw = np.interp(grid, axes, prediction)
    if np.max(np.abs(raw)) < 1e-50:
        raise ConfigError("No predicted signal in the selected overlap.")
    scale = max(0.0, float(observed @ raw) / float(raw @ raw))
    predicted = raw * scale
    corr = None
    if np.ptp(raw) > 0 and np.ptp(observed) > 0:
        left = raw - raw.mean()
        right = observed - observed.mean()
        left /= np.max(np.abs(left))
        right /= np.max(np.abs(right))
        norm = float(np.linalg.norm(left) * np.linalg.norm(right))
        corr = float(np.clip((left @ right) / norm, -1.0, 1.0))
    return {
        "x": grid.tolist(),
        "observed": observed.tolist(),
        "predicted": predicted.tolist(),
        "scale": scale,
        "shift": shift,
        "rmse": float(np.sqrt(np.mean((predicted - observed) ** 2))),
        "correlation": corr,
        "count": len(grid),
        "excluded": int((~overlap).sum()),
    }


class Spectrum(wire.Record):
    """Physical stick strengths or an ion formula and an optional measured spectrum."""

    kind: Literal["ir", "raman", "uv", "nmr", "ms"]
    text: str = Field(default="", max_length=2**21)
    experiment: str = Field(default="", max_length=2**20)
    shift: float = Field(default=0, ge=-1e4, le=1e4)
    scale: float = Field(default=1, ge=0.5, le=1.5)
    width: float = Field(default=10, ge=0.001, le=1000)
    tolerance: float = Field(default=5, gt=0, le=1000)
    unit: Literal["nm", "eV"] = "nm"
    mhz: float = Field(default=400, ge=1, le=1500)
    nmr: Literal["shift", "shielding"] = "shift"
    reference: float = Field(default=0, ge=-1e5, le=1e5)
    formula: str = Field(default="", max_length=256)
    charge: int = Field(default=1, ge=-8, le=8)
    fragments: str = Field(default="", max_length=8192)
    smiles: str = Field(default="", max_length=1024)


class _Export(wire.Record):
    """Rebuild only the reviewed spectrum in a new private directory."""

    plan: Spectrum
    approval: wire.Digest
    folder: str = Field(min_length=1, max_length=4096)
    confirm: Literal[True]


def _table(text: str, limit: int) -> list[tuple[list[str], str]]:
    """Allow numeric CSV or whitespace tables with optional assignments after a bar."""
    rows: list[tuple[list[str], str]] = []
    for line in text.lstrip("\ufeff").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        values, _, label = line.partition("|")
        cells = [p.strip() for p in values.split(",")] if "," in values else values.split()
        if (
            not 2 <= len(cells) <= 8
            or len(label) > 150
            or not label.strip().isprintable()
            or len(rows) >= limit
        ):
            raise ConfigError(f"Check columns and labels. Use up to {limit} rows without headers.")
        rows.append((cells, label.strip()))
    if not rows:
        raise ConfigError("Load a spectrum or enter a transition table.")
    return rows


def _optical(plan: Spectrum) -> Row:
    """Convert excitation energies to wavelengths or read positive vibrational bands."""
    kind = plan.kind
    if kind not in ("ir", "raman", "uv"):
        raise ValueError
    if kind == "uv" and plan.scale != 1:
        raise ConfigError("Frequency scaling applies to vibrational modes only.")
    geometry = None
    if kind != "uv" and "[FREQ]" in plan.text.upper():
        entries, geometry = spectroscopy_modes.molden(plan.text, kind == "raman", plan.scale)
    else:
        entries = []
        for i, (cells, label) in enumerate(_table(plan.text, 1024), 1):
            value, strength = map(scalar, cells)
            if not 1e-6 <= value <= 1e6 or strength < 0:
                raise ConfigError("Use positive positions and nonnegative strengths.")
            if kind == "uv":
                factor = h * c * 1e9 / electron_volt
                wavelength = value if plan.unit == "nm" else factor / value
                energy = factor / wavelength
                entries.append(
                    {
                        "label": label or f"State {i}",
                        "x": wavelength,
                        "strength": strength,
                        "energy_ev": energy,
                        "details": f"{energy:.6g} eV · f = {strength:.6g}",
                    }
                )
            else:
                entries.append(
                    {
                        "label": label or f"Band {i}",
                        "x": value * plan.scale,
                        "strength": strength,
                        "unscaled": value,
                        "details": f"Input {value:g} cm⁻¹ · scale {plan.scale:g}",
                    }
                )
    text = "\n".join(f"{r['x']} {r['strength']}" for r in entries)
    data = visual_spectra.spectrum_data(
        visual_spectra.Spectrum(kind=kind, text=text, width=plan.width)
    )
    x, y = np.asarray(data["trace"]).T
    return {
        "entries": entries,
        "geometry": geometry,
        "x": x.tolist(),
        "y": y.tolist(),
        "unit": data["unit"],
        "reverse": kind == "ir",
        "line_shape": "Gaussian",
    }


def _multiplet(
    center: float, integral: float, pairs: list[str], mhz: float
) -> list[tuple[float, float]]:
    """Convolve independent spin-half groups, preserving the integrated population."""
    lines = [(center, integral)]
    for pair in pairs:
        token, number = pair.split(":")
        if not re.fullmatch(r"[1-9]|1[0-2]", number):
            raise ConfigError("Use J:count with 1-12 equivalent spin-half partners per group.")
        n = int(number)
        j = abs(scalar(token))
        if not 0 < j <= 10000 or (n + 1) * len(lines) > 256:
            raise ConfigError("Check nonzero couplings. Limit each site to 256 components.")
        lines = [
            (x + (i - n / 2) * j / mhz, a * math.comb(n, i) / 2**n)
            for x, a in lines
            for i in range(n + 1)
        ]
    return sorted(lines)


def _nmr(plan: Spectrum) -> Row:
    """First-order splitting in Hz and equal-linewidth Lorentzians on a ppm grid."""
    entries = []
    for i, (cells, label) in enumerate(_table(plan.text, 256), 1):
        value, integral = map(scalar, cells[:2])
        if abs(value) > 1e5 or not 0 < integral <= 1e6:
            raise ConfigError("Check ppm values and positive site integrals.")
        center = (
            (plan.reference - value) / (1 - plan.reference * 1e-6)
            if plan.nmr == "shielding"
            else value
        )
        lines = _multiplet(center, integral, cells[2:], plan.mhz)
        for x, a in lines:
            entries.append(
                {
                    "label": label or f"Site {i}",
                    "x": x,
                    "strength": a,
                    "center": center,
                    "details": f"δ {center:.6g} ppm · J:count {' '.join(cells[2:]) or 'none'}",
                }
            )
        if len(entries) > 1024:
            raise ConfigError("Use at most 1024 first-order components.")
    width = plan.width / plan.mhz
    centers = np.array([v["x"] for v in entries])
    lower, upper = centers.min() - 8 * width, centers.max() + 8 * width
    grid = np.unique(
        np.concatenate(
            [
                np.linspace(lower, upper, 1801),
                (centers[:, None] + width * np.linspace(-4, 4, 49)).ravel(),
            ]
        )
    )
    y = np.zeros_like(grid)
    for r in entries:
        y += r["strength"] / (1 + 4 * ((grid - r["x"]) / width) ** 2)
    return {
        "x": grid.tolist(),
        "y": y.tolist(),
        "unit": "ppm",
        "reverse": True,
        "line_shape": "Lorentzian",
        "entries": entries,
    }


def _mass(plan: Spectrum) -> Row:
    """Keep experimental centroid data discrete and normalize intensities to the base peak."""
    if plan.shift:
        raise ConfigError("Use calibrated mass-to-charge values without an offset.")
    counts = spectroscopy_mass.composition(plan.formula)
    result = spectroscopy_mass.envelope(counts, plan.charge)
    x, y = np.empty(0), np.empty(0)
    if plan.experiment.strip():
        values = []
        for cells, label in _table(plan.experiment, 20000):
            pos, signal = map(scalar, cells)
            if pos <= 0 or signal < 0 or label:
                raise ConfigError("Use positive m/z values and nonnegative intensities.")
            values.append((pos, signal))
        x, y = np.array(sorted(values)).T
        if (np.diff(x) <= 0).any() or y.max() <= 0:
            raise ConfigError("Use distinct measured centroids and at least one positive peak.")
        y = 100 * y / y.max()
    features = spectroscopy_mass.fragments(
        counts, plan.charge, plan.fragments, plan.smiles, x[y > 0], plan.tolerance
    )
    return {
        **result,
        "unit": "m/z",
        "reverse": False,
        "x": x.tolist(),
        "y": y.tolist(),
        "fragments": features,
        "line_shape": "Nominal isotope centroids",
    }


def analyze(plan: Spectrum) -> Row:
    """Assign the nearest observed maximum within tolerance, marking nonunique matches."""
    result = (
        _mass(plan) if plan.kind == "ms" else _nmr(plan) if plan.kind == "nmr" else _optical(plan)
    )
    fit = None
    peaks = np.empty(0)
    if plan.kind == "ms":
        peaks = np.asarray(result["x"])[np.asarray(result["y"]) > 0]
    elif plan.experiment.strip():
        fit = compare(result["x"], result["y"], plan.experiment, plan.shift)
        indices = find_peaks(fit["observed"])[0]
        peaks = np.asarray(fit["x"])[indices]
    used: dict[float, int] = {}
    for row in result["entries"]:
        pos = row["x"] + plan.shift
        row.update(aligned=pos, observed=None, delta=None)
        if len(peaks) and row["strength"] > 0:
            match = float(peaks[np.argmin(np.abs(peaks - pos))])
            delta = (match - pos) * (1e6 / pos if plan.kind == "ms" else 1)
            if abs(delta) <= plan.tolerance:
                row.update(observed=match, delta=delta)
                used[match] = used.get(match, 0) + 1
    for row in result["entries"]:
        row["shared"] = used.get(row["observed"], 0) > 1
    return {
        **result,
        "kind": plan.kind,
        "fit": fit,
        "shift": plan.shift,
        "sha256": digest(plan.model_dump()),
    }


def _capture(plan: Spectrum, report: Row, folder: str) -> Row:
    """Export numerical tables and full evidence, retaining user labels in JSON only."""
    assignments = io.StringIO()
    out = csv.writer(assignments)
    out.writerow(["index", "calculated", "aligned", "strength", "observed", "delta", "shared"])
    for index, row in enumerate(report["entries"], 1):
        out.writerow(
            [index, *(row[k] for k in ("x", "aligned", "strength", "observed", "delta", "shared"))]
        )
    files = {"assignments.csv": assignments.getvalue().encode()}
    if fit := report["fit"]:
        trace = io.StringIO()
        writer = csv.writer(trace)
        writer.writerow(["x", "observed", "scaled_prediction", "residual"])
        for x, y, p in zip(fit["x"], fit["observed"], fit["predicted"], strict=True):
            writer.writerow([x, y, p, y - p])
        files["comparison.csv"] = trace.getvalue().encode()
    return visuals.save_capture(
        folder, plan.kind, {"plan": plan.model_dump(), "result": report}, files
    )


@routes.post("/analyze")
@routes.post("/export")
def spectroscopy() -> Row:
    """Process inert numbers and labels only. Require an explicit reviewed export."""
    raw = visuals.desktop_body(5 * 1024**2)
    try:
        export = _Export.model_validate(raw) if request.path.endswith("/export") else None
        plan = export.plan if export else Spectrum.model_validate(raw)
        result = analyze(plan)
        approval = sketch.sign("spectroscopy", result["sha256"])
        if export:
            if raw["confirm"] is not True or export.approval != approval:
                raise ConfigError("Analyze the current data and confirm the export.")
            return _capture(plan, result, export.folder)
        return {"result": result, "approval": approval}
    except ValidationError as exc:
        field = exc.errors(include_input=False)[0]["loc"]
        raise ConfigError(f"Check the spectroscopy setting {'.'.join(map(str, field))}.") from None
    except (ValueError, IndexError, TypeError, OverflowError, RecursionError):
        raise ConfigError(
            "Check the requested units, column counts and numerical values."
        ) from None
