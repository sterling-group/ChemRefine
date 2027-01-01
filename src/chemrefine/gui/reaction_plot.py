"""Reaction levels for the desktop preview and print, drawn in physical points."""

from __future__ import annotations

import math
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from io import BytesIO
from typing import TYPE_CHECKING, Any

from chemrefine.errors import ConfigError

if TYPE_CHECKING:
    from matplotlib.figure import Figure

_LOCK = threading.RLock()
_COLORS = ("#087f83", "#c45426", "#644cad")
_INK = "#17334b"
_MUTED = "#4b6173"
Row = dict[str, Any]


@contextmanager
def plot_style() -> Iterator[None]:
    """Serialize matplotlib's process-wide settings, including during the lazy import."""
    with _LOCK:
        from matplotlib import rc_context

        with rc_context(
            {
                "font.family": "DejaVu Sans",
                "font.size": 8,
                "text.usetex": False,
                "text.parse_math": False,
                "svg.fonttype": "none",
                "svg.hashsalt": "chemrefine",
                "pdf.fonttype": 42,
                "pdf.use14corefonts": False,
                "figure.autolayout": False,
                "figure.constrained_layout.use": False,
                "savefig.bbox": None,
                "savefig.transparent": False,
            }
        ):
            yield


def figure_bytes(fig: Figure, fmt: str) -> bytes:
    """Encode a figure under plot_style, preserving the exact interactive coordinate frame."""
    metadata = {
        "svg": {"Creator": "ChemRefine", "Date": None},
        "pdf": {"Creator": "ChemRefine", "CreationDate": None, "ModDate": None},
        "png": {"Software": "ChemRefine"},
    }
    if fmt not in metadata:
        raise ConfigError("Choose SVG, PDF or PNG.")
    stream = BytesIO()
    fig.savefig(stream, format=fmt, dpi=600, facecolor="white", metadata=metadata[fmt])
    return stream.getvalue()


def _number(value: float, precision: int) -> str:
    """Keep signs, tiny differences and Hartree precision legible in a narrow column."""
    if not math.isfinite(value):
        raise ConfigError("A reaction level needs a finite energy.")
    if abs(value) >= 1e5 or 0 < abs(value) < 10**-precision:
        return f"{value:.2e}"
    return f"{value or 0:.{precision}f}"


def _label(value: str, limit: int) -> str:
    """Keep user labels to one line. The renderer treats dollar signs as plain text."""
    if len(value) > limit or not value.isprintable():
        raise ConfigError(f"Use up to {limit} printable characters for a figure label.")
    return value


def render(profile: Row, fmt: str) -> tuple[bytes, list[Row]]:
    """Draw one to three paths. Return level centers as fractions from the upper left.

    Each step shares a column across paths. Within a column each path has a separate
    horizontal lane, so even exactly coincident energies remain individually selectable.
    """
    paths = profile["paths"]
    if not 1 <= len(paths) <= 3 or any(not 1 <= len(p["points"]) <= 12 for p in paths):
        raise ConfigError("Choose one to three paths with one to twelve levels each.")
    with plot_style():
        return _draw(profile, fmt)


def _draw(profile: Row, fmt: str) -> tuple[bytes, list[Row]]:
    """Use one layout for screen, SVG, PDF and high-resolution raster output."""
    from matplotlib.figure import Figure
    from matplotlib.font_manager import FontProperties, findfont, get_font
    from matplotlib.textpath import TextToPath
    from matplotlib.ticker import MaxNLocator

    paths = profile["paths"]
    axis = _label(profile["axis"], 40)
    title = _label(profile["title"], 60)
    precision = 6 if "Ha" in axis else 2
    count = len(paths)
    columns = max(len(p["points"]) for p in paths)
    points = [point for p in paths for point in p["points"]]
    values = [float(pt["value"]) for pt in points]
    ts = any(pt["role"] == "ts" for pt in points)
    names = [_label(p["name"], 24) for p in paths]
    labels = [[_label(pt["label"], 18) for pt in p["points"]] for p in paths]
    distinct = any(series != labels[0] for series in labels)
    glyphs = get_font(findfont(FontProperties())).get_charmap()
    for line in [title, axis, *names, *(label for series in labels for label in series)]:
        if any(ord(c) not in glyphs for c in line):
            raise ConfigError("Use labels supported by the DejaVu Sans publication font.")
    reference = ""
    if count > 1:
        reference = (
            "Separate zeros per path"
            if profile.get("reference") == "each"
            else "Shared zero · first state"
        )
    measure = TextToPath()

    def extent(text: str, size: float, *, bold: bool = False) -> float:
        """Measure with the same publication font used by the vector renderers."""
        font = FontProperties(size=size, weight="bold" if bold else "normal")
        return float(measure.get_text_width_height_descent(text, font, False)[0])

    value_width = max(extent(_number(v, precision), 8, bold=True) for v in values)
    name_width = max(extent(name, 8) for series in labels for name in series)
    legend = [extent(name, 8) + 40 for name in names]
    stride = max(31.0, value_width + 9)
    gap = max(56.0, name_width + 15, count * stride + 16)
    left, right, top = 58.0, 15.0, 52.0
    width = max(
        7.2 * 72,
        left + right + gap * columns,
        sum(legend) + 40 + extent(reference, 7.5),
        extent(title, 13, bold=True) + 40,
    )
    column = (width - left - right) / columns
    lane = min(65, (column - 16) / count)
    half = min(27.0, lane * 0.38)
    height = 260.0 + (count - 1) * 11 * distinct
    bottom = 213.0
    fig = Figure(figsize=(width / 72, height / 72), dpi=72, facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_axis_off()
    ax.set(xlim=(0, width), ylim=(height, 0))

    def text(x: float, y: float, label: str, **kwargs: Any) -> None:
        """Center ink at the same anchor across vector and raster backends."""
        ax.text(x, y, label, va="center", zorder=5, **kwargs)

    text(16, 18, title, fontsize=13, fontweight="bold", color=_INK)
    x = 16.0
    for i, name in enumerate(names):
        ax.plot([x, x + 16], [37, 37], lw=2, color=_COLORS[i], solid_capstyle="round")
        text(x + 22, 37, name, color=_INK)
        x += legend[i]

    text(width - right, 37, reference, color=_MUTED, fontsize=7.5, ha="right")

    low, high = min(values), max(values)
    margin = (high - low) * 0.18 if high > low else 1.0
    low, high = low - margin, high + margin
    ticks = MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]).tick_values(low, high)

    def ordinate(energy: float) -> float:
        """Linear energy axis with extra room for level value annotations."""
        return top + (high - energy) / (high - low) * (bottom - top)

    text(13, (top + bottom) / 2, axis, ha="center", rotation=90, color=_INK, fontsize=9)
    for tick in ticks:
        if low <= tick <= high:
            y = ordinate(float(tick))
            label = f"{tick or 0:.3g}"
            text(left - 7, y, label, ha="right", color=_MUTED, fontsize=7.5)
            ax.plot(
                [left, width - right],
                [y, y],
                color="#adbdc6" if tick == 0 else "#dce5e9",
                lw=0.65,
                zorder=0,
            )
    ax.plot([left, left, width - right], [top, bottom, bottom], lw=0.75, color="#9cabb7")

    hotspots = []
    for i, p in enumerate(paths):
        color = _COLORS[i]
        previous: tuple[float, float] | None = None
        for j, pt in enumerate(p["points"]):
            center = left + column * (j + 0.5)
            x = center + lane * (i - (count - 1) / 2)
            y = ordinate(pt["value"])
            hotspots.append({"path": i, "index": j, "x": x / width, "y": y / height})
            if previous:
                ax.plot(
                    [previous[0] + half, x - half],
                    [previous[1], y],
                    color=color,
                    lw=1,
                    ls=(0, ((3.5, 2.4), (1.5, 2.2), (5, 1.8, 1.4, 1.8))[i]),
                    alpha=0.83,
                    zorder=1,
                )
            previous = (x, y)
            ax.plot(
                [x - half, x + half], [y, y], lw=2.2, color=color, solid_capstyle="round", zorder=3
            )
            if pt["role"] == "ts":
                ax.plot(x, y, marker="D", ms=4.2, mfc="white", mec=color, mew=1.35, zorder=4)
            text(
                x,
                y - 10,
                _number(pt["value"], precision),
                ha="center",
                color=color,
                fontsize=8,
                fontweight="bold",
                bbox={"fc": "white", "ec": "none", "pad": 1},
            )
            if distinct or i == 0:
                text(
                    center,
                    bottom + 11 + i * 11,
                    labels[i][j],
                    ha="center",
                    color=color if distinct else _INK,
                )
    text(left, height - 13, "Reaction coordinate →", color=_MUTED)
    if ts:
        x = width / 2 - 39
        ax.plot(x, height - 13, marker="D", ms=3.7, mfc="white", mec=_MUTED)
        text(x + 8, height - 13, "Transition state", color=_MUTED, fontsize=7.5)
    if profile.get("warnings"):
        text(
            width - right,
            height - 13,
            "Review required · see source notes",
            ha="right",
            color="#92420f",
            fontsize=7.5,
        )
    return figure_bytes(fig, fmt), hotspots
