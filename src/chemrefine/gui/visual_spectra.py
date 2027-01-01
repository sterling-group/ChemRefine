"""Two-column spectral data, displayed as measured or as Gaussian-broadened sticks."""

from __future__ import annotations

import hashlib
import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from chemrefine.errors import ConfigError
from chemrefine.gui.reaction_plot import figure_bytes, plot_style
from chemrefine.gui.visual_fields import MIB, scalar

Row = dict[str, Any]
_NAMES = {"ir": "Infrared", "raman": "Raman", "uv": "UV-visible"}
_COLORS = {"ir": "#087f83", "raman": "#684ba9", "uv": "#245d99"}


class Spectrum(BaseModel):
    """Allow numeric spectra only. The selected axis determines the input units."""

    model_config = ConfigDict(
        strict=True, extra="forbid", allow_inf_nan=False, hide_input_in_errors=True
    )
    kind: Literal["ir", "raman", "uv"]
    text: str = Field(min_length=1, max_length=MIB)
    mode: Literal["sticks", "trace"] = "sticks"
    width: float = Field(default=0, ge=0, le=1000)
    scale: float = Field(default=1, ge=0.5, le=1.5)


def _pairs(req: Spectrum) -> list[tuple[float, float]]:
    """Accept unambiguous columns and optional unit-specific headers."""
    data: list[tuple[float, float]] = []
    header = False
    headings = {
        "ir": {"cm-1", "wavenumber", "frequency", "wavenumber_cm-1", "frequency_cm-1"},
        "raman": {
            "cm-1",
            "shift",
            "shift_cm-1",
            "wavenumber",
            "wavenumber_cm-1",
            "frequency",
            "frequency_cm-1",
        },
        "uv": {"nm", "wavelength", "wavelength_nm"},
    }
    for line in req.text.lstrip("\ufeff").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [v.strip() for v in line.split(",")] if "," in line else line.split()
        if len(parts) != 2:
            raise ValueError
        x, y = parts
        if (
            not data
            and not header
            and x.lower() in headings[req.kind]
            and y.lower()
            in ("intensity", "strength", "absorbance", "activity", "oscillator_strength", "signal")
        ):
            header = True
            continue
        a, b = scalar(x), scalar(y)
        if not 0 < a <= 1e6 or (req.mode == "sticks" and b < 0):
            raise ConfigError("Use positive axis values and nonnegative stick intensities.")
        data.append((a, b))
        if len(data) > (2048 if req.mode == "sticks" else 20000):
            raise ConfigError("Use at most 2,048 transitions or 20,000 measured samples.")
    if not data or (
        req.mode == "trace" and (len(data) < 2 or len({x for x, y in data}) != len(data))
    ):
        raise ConfigError(
            "Supply at least one transition or two distinct trace positions without duplicates."
        )
    return sorted(data)


def spectrum_data(req: Spectrum) -> Row:
    """Retain every source intensity and display the chosen broadening explicitly."""
    if (req.mode == "trace" and (req.width or req.scale != 1)) or (
        req.kind == "uv" and req.scale != 1
    ):
        raise ConfigError(
            "Only vibrational sticks can be scaled. A measured trace is drawn as supplied."
        )
    try:
        values = _pairs(req)
        source = hashlib.sha256(req.text.encode()).hexdigest()
    except ValueError:
        raise ConfigError(
            "Use a two-column file of positions and intensities. Check the selected axis and units."
        ) from None
    a, b = np.asarray(values, dtype=float).T
    a = a * req.scale
    unit = "nm" if req.kind == "uv" else "cm⁻¹"
    margin = max(float(np.ptp(a)) * 0.04, req.width * 2)
    if not margin:
        margin = max(1, float(a[0]) * 0.03)
    lower = max(0.0, float(a[0]) - margin)
    upper = float(a[-1]) + margin
    x, y = a, b
    if req.width:
        # Include each line centre in the sampling grid. Reject widths that
        # cannot be resolved even by the maximum allowed export size.
        n = max(1800, math.ceil((upper - lower) / max(1e-12, req.width) * 7))
        if n > 32000:
            raise ConfigError("Use wider bands or a narrower input interval for this resolution.")
        x = np.unique(np.concatenate((np.linspace(lower, upper, n), a)))
        y = np.zeros_like(x)
        for center, height in zip(a, b, strict=True):
            start, end = np.searchsorted(x, [center - 5 * req.width, center + 5 * req.width])
            y[start:end] += height * np.exp(
                -4 * math.log(2) * ((x[start:end] - center) / req.width) ** 2
            )
    return {
        "kind": req.kind,
        "name": _NAMES[req.kind],
        "unit": unit,
        "mode": req.mode,
        "width": req.width,
        "scale": req.scale,
        "digest": source,
        "source": values,
        "lines": list(zip(a.tolist(), b.tolist(), strict=True)),
        "trace": list(zip(x.tolist(), y.tolist(), strict=True))
        if req.width or req.mode == "trace"
        else [],
        "limits": [upper, lower] if req.kind == "ir" else [lower, upper],
        "inset": [0.14, 0.96],
    }


def spectrum_plot(data: Row, fmt: str) -> bytes:
    """Use the same physical axes for print and the interactive cursor."""
    with plot_style():
        from matplotlib.figure import Figure
        from matplotlib.ticker import MaxNLocator

        fig = Figure(figsize=(7.2, 4.1), dpi=72, facecolor="white")
        left, right = data["inset"]
        ax = fig.add_axes((left, 0.17, right - left, 0.64))
        color = _COLORS[data["kind"]]
        x, y = np.asarray(data["lines"]).T
        if data["mode"] == "sticks":
            ax.vlines(x, 0, y, color=color, alpha=0.35 if data["width"] else 1.0, linewidth=0.95)
            ax.set_ylim(bottom=0, top=float(max(y)) * 1.12 or 1.0)
        if data["trace"]:
            a, b = np.asarray(data["trace"]).T
            ax.plot(a, b, color=color, linewidth=1.4)
            if data["width"]:
                ax.set_ylim(bottom=0, top=float(max(b)) * 1.12 or 1.0)
        ax.set_xlim(*data["limits"])
        ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dae5ec", linewidth=0.6)
        ax.spines[["right", "top"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#90a9ba")
        ax.tick_params(colors="#486174", labelsize=8)
        axis = {"uv": "Wavelength", "ir": "Wavenumber", "raman": "Raman shift"}[data["kind"]]
        ax.set_xlabel(f"{axis} ({data['unit']})", labelpad=7, color="#17334b")
        ax.set_ylabel(
            "Signal (input units)" if data["mode"] == "trace" else "Intensity (input units)",
            labelpad=7,
            color="#17334b",
        )
        fig.text(
            0.04, 0.898, data["name"] + " spectrum", fontsize=13, fontweight="bold", color="#17334b"
        )
        label = "Measured trace" if data["mode"] == "trace" else "Discrete transitions"
        if data["width"]:
            label = f"Gaussian · FWHM {data['width']:g} {data['unit']}"
        if data["scale"] != 1:
            label += f" · Scale {data['scale']:g}"
        fig.text(0.96, 0.898, label, ha="right", fontsize=8, color=color)
        return figure_bytes(fig, fmt)
