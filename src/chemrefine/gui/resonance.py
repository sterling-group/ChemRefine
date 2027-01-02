"""Field-swept EPR and imported X-ray absorption analysis for the spectroscopy workspace."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any, Literal

import numpy as np
from flask import Blueprint
from numpy.typing import NDArray
from pydantic import Field, ValidationError
from scipy.constants import physical_constants
from scipy.ndimage import gaussian_filter1d

from chemrefine import remote_wire as wire
from chemrefine.catalog_models import digest
from chemrefine.errors import ConfigError
from chemrefine.gui import protocols, visuals

routes = Blueprint("resonance", __name__, url_prefix="/api/resonance")
Row = dict[str, Any]
Array = NDArray[np.float64]
# Hz per tesla to MHz per mT.
_MU = physical_constants["Bohr magneton in Hz/T"][0] * 1e-9
_SIGMA = 1 / math.sqrt(8 * math.log(2))
_MAX_FILE = 24 * 1024**2


class _Common(wire.Record):
    """Manual horizontal alignment and an optional measured trace in the same units."""

    shift: float = Field(default=0.0, ge=-1e5, le=1e5, allow_inf_nan=False)
    experiment: str = Field(default="", max_length=2**20)


class EPR(_Common):
    """Principal g values or a 3 by 3 matrix, nuclear couplings and signed site populations."""

    g: str = Field(min_length=1, max_length=1024)
    hyperfine: str = Field(default="", max_length=32768)
    populations: str = Field(default="", max_length=262144)
    ghz: float = Field(default=9.5, ge=0.1, le=500, allow_inf_nan=False)
    width: float = Field(default=0.5, ge=0.001, le=100, allow_inf_nan=False)
    derivative: bool = True
    powder: bool = True


class XAS(_Common):
    """An energy-strength stick list or already sampled absorption cross section."""

    source: Literal["sticks", "spectrum"] = "sticks"
    table: str = Field(min_length=1, max_length=2**20)
    width: float = Field(default=1, ge=0.001, le=1000, allow_inf_nan=False)


class _Output(wire.Record):
    """One external job for a read-only conversion to editable spectroscopy tables."""

    kind: Literal["epr", "xas"]
    text: str = Field(min_length=1, max_length=_MAX_FILE)


def _table(text: str, columns: tuple[int, ...], limit: int) -> list[list[str]]:
    """Check row arity up front, supporting comments and CSV or whitespace delimiters."""
    rows: list[list[str]] = []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        cells = [s.strip() for s in line.split(",")] if "," in line else line.split()
        if len(cells) not in columns or not all(cells) or len(rows) >= limit:
            raise ConfigError("Check the column counts, missing values and number of rows.")
        rows.append(cells)
    return rows


def _numbers(row: list[str]) -> list[float]:
    """Reject nonfinite, oversized and nondecimal entries before numerical operations."""
    if any(len(s) > 40 or not re.fullmatch(r"[0-9eEdD+.-]+", s) for s in row):
        raise ConfigError("Use decimal numbers and no header. Mark comments with #.")
    values = [float(s.replace("D", "E").replace("d", "e")) for s in row]
    if any(not math.isfinite(n) or abs(n) > 1e9 for n in values):
        raise ConfigError("Use finite values and check the units.")
    return values


def _sites(text: str, coupling: bool) -> list[Row]:
    """Read a unique site label and spin population or one nuclear hyperfine specification."""
    rows = []
    seen = set()
    for label, *fields in _table(text, (3, 5) if coupling else (2,), 32 if coupling else 5000):
        if label in seen or not re.fullmatch(r"[\w.()+-]{1,36}", label):
            raise ConfigError("Give each atom or isotope a unique short label.")
        seen.add(label)
        vals = _numbers(fields)
        if coupling:
            spin, *a = vals
            if not 0.5 <= spin <= 9.5 or not (2 * spin).is_integer():
                raise ConfigError("Use a positive integer or half-integer nuclear spin I.")
            rows.append({"label": label, "spin": spin, "a": a, "iso": sum(a) / len(a)})
        else:
            if abs(vals[0]) > 200:
                raise ConfigError("Check the signed atomic spin populations.")
            rows.append({"label": label, "population": vals[0]})
    return rows


def _grid(lo: float, hi: float, width: float) -> Array:
    """Resolve the Gaussian FWHM by at least twelve samples and pad both tails."""
    count = max(1501, math.ceil(12 * ((hi - lo) / width + 6)) + 1)
    if count > 32769:
        raise ConfigError("Narrow the spectral range or increase the width for adequate sampling.")
    return np.linspace(lo - 3 * width, hi + 3 * width, count)


def _broaden(x: Array, weights: Array, width: float, derivative: bool = False) -> Array:
    """Convolve area weights with a normalized Gaussian and optionally differentiate."""
    dx = float(x[1] - x[0])
    y = gaussian_filter1d(
        weights, _SIGMA * width / dx, order=int(derivative), mode="constant", truncate=6
    )
    return np.asarray(y / (dx ** (1 + int(derivative))), dtype=float)


def _deposit(x: Array, centers: Array, heights: Array) -> Array:
    """Split each line between neighboring bins, conserving total oscillator strength."""
    index = (centers - x[0]) / (x[1] - x[0])
    base = index.astype(int)
    frac = index - base
    return np.bincount(base, weights=heights * (1 - frac), minlength=len(x)) + np.bincount(
        base + 1, weights=heights * frac, minlength=len(x)
    )


def _principal(text: str) -> Array:
    """Read positive principal g values or obtain principal magnitudes by SVD."""
    rows = np.array([_numbers(row) for row in _table(text, (3,), 3)])
    if rows.shape == (1, 3):
        g = np.sort(rows[0])
    elif rows.shape == (3, 3):
        g = np.sort(np.linalg.svd(rows, compute_uv=False))
    else:
        raise ConfigError("Enter three principal values or three rows of the g matrix.")
    if g[0] < 0.1 or g[-1] > 20:
        raise ConfigError("Check the dimensionless g values. Expected magnitudes 0.1 to 20.")
    return np.asarray(g, dtype=float)


def _directions(g: Array, powder: bool) -> Array:
    """Use an equal-area Fibonacci hemisphere or the isotropic mean in solution."""
    if not powder or g[0] == g[-1]:
        return np.array([g.mean()])
    k = np.arange(8192)
    z = (k + 0.5) / len(k)
    phi = math.pi * (3 - math.sqrt(5)) * k
    return np.asarray(
        np.sqrt(
            (1 - z * z) * ((g[0] * np.cos(phi)) ** 2 + (g[1] * np.sin(phi)) ** 2) + (z * g[2]) ** 2
        ),
        dtype=float,
    )


def epr(spec: EPR) -> Row:
    """First-order S=1/2 field positions with equally populated nuclear projections."""
    g = _principal(spec.g)
    sites = _sites(spec.populations, False)
    nuclei = _sites(spec.hyperfine, True)
    offsets = np.zeros(1)
    for site in nuclei:
        spin = site["spin"]
        if len(offsets) * (2 * spin + 1) > 1024:
            raise ConfigError("Select fewer nuclei. At most 1,024 spin projections are supported.")
        delta = site["iso"] * np.arange(-spin, spin + 1)
        offsets = (offsets[:, None] + delta).ravel()
    nu = 1000 * spec.ghz
    if np.max(np.abs(offsets)) >= 0.1 * nu:
        raise ConfigError("The hyperfine interaction is too large for this high-field model.")
    geff = _directions(g, spec.powder)
    x = _grid(
        (nu - offsets.max()) / (_MU * geff.max()),
        (nu - offsets.min()) / (_MU * geff.min()),
        spec.width,
    )
    sticks = np.zeros_like(x)
    split, multiplicities = np.unique(offsets, return_counts=True)
    for offset, count in zip(split, multiplicities, strict=True):
        centers = (nu - offset) / (_MU * geff)
        sticks += _deposit(x, centers, np.full_like(centers, count / (len(offsets) * len(geff))))
    y = _broaden(x, sticks, spec.width, spec.derivative)
    y /= np.max(np.abs(y))
    return {
        "kind": "epr",
        "unit": "mT",
        "x": x.tolist(),
        "y": y.tolist(),
        "g": g.tolist(),
        "mean_g": float(g.mean()),
        "field_mt": float(nu / (_MU * g.mean())),
        "hyperfine": nuclei,
        "sites": sites,
        "spin_sum": sum(s["population"] for s in sites) if sites else None,
        "projections": len(offsets),
        "directions": len(geff),
        "notes": [
            "S = ½ high-field model with equal line weights and isotropic A. "
            "Principal hyperfine values are averaged. Check orientation and isotope effects.",
            "Signed atomic spin populations depend on the population analysis. "
            "They are reported separately from the coupling model.",
        ],
    }


def xas(spec: XAS) -> Row:
    """Broaden discrete transitions or report the largest interior rise of sampled absorption."""
    sticks = spec.source == "sticks"
    data = np.array([_numbers(row) for row in _table(spec.table, (2,), 4096 if sticks else 32768)])
    if len(data) < (1 if sticks else 5) or data[:, 0].min() <= 0:
        raise ConfigError("Provide positive energies in eV and at least five sampled points.")
    energy, values = data.T
    slope_x = None
    if sticks:
        if values.min() < 0 or values.max() <= 0:
            raise ConfigError("Use nonnegative oscillator strengths with at least one transition.")
        x = _grid(float(energy.min()), float(energy.max()), spec.width)
        y = _broaden(x, _deposit(x, energy, values), spec.width)
        notes = [
            "Gaussian broadening conserves stick area. Confirm core excitations and edge "
            "selection in the external calculation."
        ]
    else:
        if np.any(np.diff(energy) < 1e-8) or np.ptp(values) == 0:
            raise ConfigError("Use ascending energies with distinct samples and a varying signal.")
        x, y = energy, values
        slope = np.gradient(y, x)
        peak = int(np.argmax(slope))
        if 0 < peak < len(x) - 1 and slope[peak] > 0:
            slope_x = float(x[peak])
        notes = [
            "Largest positive derivative at an interior sample is an edge estimate only. "
            "Check background, normalization and competing features."
        ]
    return {
        "kind": "xas",
        "unit": "eV",
        "x": x.tolist(),
        "y": y.tolist(),
        "peak_ev": float(x[np.argmax(y)]),
        "rise_ev": slope_x,
        "count": len(data),
        "strength_sum": float(values.sum()) if sticks else None,
        "notes": notes,
    }


def analyze(spec: EPR | XAS) -> Row:
    """Compare only the shared measured domain and record the manual axis adjustment."""
    result = epr(spec) if isinstance(spec, EPR) else xas(spec)
    result.update(shift=spec.shift, sha256=digest(spec.model_dump()), comparison=None)
    if spec.experiment.strip():
        from chemrefine.gui.spectroscopy import compare

        result["comparison"] = compare(result["x"], result["y"], spec.experiment, shift=spec.shift)
    return result


@routes.post("/epr", defaults={"action": "epr"})
@routes.post("/xas", defaults={"action": "xas"})
@routes.post("/import", defaults={"action": "import"})
def resonance(action: str) -> Row:
    """Only process bounded, same-origin desktop text. No code or file paths are accepted."""
    body = visuals.desktop_body(2 * _MAX_FILE if action == "import" else 5 * 1024**2)
    try:
        if action == "import":
            req = _Output.model_validate(body)
            module = protocols.native_adapter()
            tables = module.spectroscopy_tables(req.kind, req.text)
            return {
                "tables": tables,
                "sha256": hashlib.sha256(req.text.encode()).hexdigest(),
                "title": module.catalog()["title"],
            }
        return analyze(EPR.model_validate(body) if action == "epr" else XAS.model_validate(body))
    except ValidationError as exc:
        field = exc.errors(include_input=False)[0]["loc"]
        raise ConfigError(f"Check the spectroscopy input {'.'.join(map(str, field))}.") from None
    except (TypeError, ValueError, ArithmeticError, np.linalg.LinAlgError):
        raise ConfigError("Check all table entries, units and finite numeric values.") from None
