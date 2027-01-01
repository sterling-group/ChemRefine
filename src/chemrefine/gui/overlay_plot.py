"""Publication figures for rigid overlays. Geometry and measurements are in ångströms."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
from ase.data import atomic_numbers, covalent_radii
from numpy.typing import NDArray

from chemrefine.errors import ConfigError
from chemrefine.gui.reaction_plot import figure_bytes, plot_style

if TYPE_CHECKING:
    from matplotlib.axes import Axes

_Array = NDArray[np.float64]
_WIDTH, _HEIGHT = 7.2 * 72, 4.8 * 72
_AMBER, _TEAL, _INK, _MUTED = "#c45426", "#087f83", "#17334b", "#4b6173"


def _project(xyz: _Array, yaw: float, pitch: float) -> _Array:
    """Rotate both geometries around Y then X, preserving a common scale and depth."""
    a, b = math.radians(yaw), math.radians(pitch)
    x, y, z = xyz.T
    side = x * math.cos(a) + z * math.sin(a)
    depth = z * math.cos(a) - x * math.sin(a)
    screen = np.column_stack(
        (side, y * math.cos(b) - depth * math.sin(b), depth * math.cos(b) + y * math.sin(b))
    )
    xy = screen[:, :2]
    span = np.maximum(np.ptp(xy, axis=0), 0.5)
    xy -= (xy.min(axis=0) + xy.max(axis=0)) / 2
    xy *= min((_WIDTH - 110) / span[0], (_HEIGHT - 170) / span[1])
    xy += [_WIDTH / 2, _HEIGHT / 2 + 7]
    return screen


def _guides(xyz: _Array, radii: _Array) -> list[tuple[int, int]]:
    """Use the viewer's 3D distance rule, omitting guides for excessively dense data."""
    edges: list[tuple[int, int]] = []
    for i, p in enumerate(xyz[:-1]):
        d = np.linalg.norm(xyz[i + 1 :] - p, axis=1)
        neighbors = np.flatnonzero((d > 0.32) & (d < 1.18 * (radii[i] + radii[i + 1 :])))
        if len(edges) + len(neighbors) > len(xyz) * 6:
            return []
        edges.extend((i, i + 1 + int(j)) for j in neighbors)
    return edges


def _labels(
    ax: Axes, points: _Array, symbols: list[str], priority: list[int], radius: _Array
) -> int:
    """Give selected atoms first choice of readable space and skip colliding labels."""
    occupied: list[tuple[float, float, float]] = []
    for i in priority[:64]:
        x, y = points[len(symbols) + i, :2]
        label = f"{symbols[i]}{i + 1}"
        half = 2.8 * len(label) + 1
        pad = radius[i] + 3
        for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, 1), (1, -1), (-1, -1)):
            cx, cy = x + dx * (pad + half), y + dy * (pad + 5)
            if not 8 + half <= cx <= _WIDTH - 8 - half or not 70 <= cy <= _HEIGHT - 55:
                continue
            if np.any(
                (np.abs(points[:, 0] - cx) < half + radius)
                & (np.abs(points[:, 1] - cy) < 5 + radius)
            ) or any(abs(cx - xx) < half + h and abs(cy - yy) < 11 for xx, yy, h in occupied):
                continue
            ax.text(
                cx,
                cy,
                label,
                ha="center",
                va="center",
                fontsize=7.5,
                color=_INK,
                bbox={"fc": "white", "ec": "none", "pad": 0.6},
                zorder=6,
            )
            occupied.append((cx, cy, half))
            break
        if len(occupied) == 32:
            break
    return len(occupied)


def _scene(ax: Axes, data: dict[str, Any], xyz: _Array, radii: _Array) -> list[str]:
    """Draw the orthographic scene and report which annotations were actually visible."""
    from matplotlib.collections import LineCollection

    count = len(radii)
    points = _project(xyz, data["yaw"], data["pitch"])
    notes = ["Lines are distance guides only"]
    for offset, ink in ((0, _AMBER), (count, _TEAL)):
        edges = _guides(xyz[offset : offset + count], radii)
        if edges:
            lines = points[np.asarray(edges) + offset, :2]
            ax.add_collection(
                LineCollection(lines.tolist(), colors=ink, linewidths=1.1, alpha=0.63)
            )

    # A hollow reference remains visible behind a coincident, filled current atom.
    size = np.clip((radii + 0.5) * (36 / math.sqrt(count)), 2.0, 6.5)
    radius = np.concatenate([size * 1.38, size * 0.83])
    order = np.argsort(points[:, 2], kind="stable")
    ax.scatter(
        points[order, 0],
        points[order, 1],
        s=(2 * radius[order]) ** 2,
        facecolors=np.where(order < count, "none", _TEAL),
        edgecolors=np.where(order < count, _AMBER, "white").tolist(),
        linewidths=np.where(order < count, 1.2, 0.55).tolist(),
        zorder=3,
    )
    ranking = np.argsort(-np.asarray(data["displacements"]), kind="stable").tolist()
    if data["arrows"]:
        shown = 0
        for i in ranking:
            start, end = points[i, :2], points[count + i, :2]
            if np.linalg.norm(end - start) < radius[i] + radius[count + i] + 10:
                continue
            ax.annotate(
                "",
                (end[0], end[1]),
                (start[0], start[1]),
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": _INK,
                    "lw": 1.05,
                    "shrinkA": radius[i] + 1,
                    "shrinkB": radius[count + i] + 1,
                    "mutation_scale": 8,
                },
                zorder=4,
            )
            shown += 1
            if shown == 12:
                break
        notes.append(f"Largest visible shifts shown with arrows: {shown}")
    if data["labels"]:
        pair = [v - 1 for v in data["distance"]["pair"]] if data["distance"] else []
        priority = list(dict.fromkeys([*pair, *ranking]))
        total = _labels(ax, points, data["symbols"], priority, radius)
        notes.append(f"Reference rows labelled: {total}/{count}")
    return notes


def _caption(ax: Axes, data: dict[str, Any]) -> None:
    """Report three-dimensional distances irrespective of camera angle."""
    measurements = [
        ("RMSD · all atoms", data["rmsd"]),
        ("RMSD · fit atoms", data["fit_rmsd"]),
        ("Maximum shift", data["max_displacement"]),
    ]
    for i, (label, value) in enumerate(measurements):
        x = 15 + i * 103
        ax.text(x, 44, label, fontsize=8, color=_MUTED)
        ax.text(x, 28, f"{value:.3f} Å", fontsize=10, fontweight="bold", color=_INK)
    pair = data["distance"]
    if pair:
        a, b = pair["pair"]
        delta = pair["delta"] if abs(pair["delta"]) >= 0.0005 else 0.0
        ax.text(324, 44, f"Distance · atoms {a}-{b}   (Δ {delta:+.3f} Å)", color=_MUTED)
        ax.text(
            324,
            28,
            f"{pair['before']:.3f} → {pair['after']:.3f} Å",
            fontsize=10,
            fontweight="bold",
            color=_INK,
        )
    else:
        count = len(data["symbols"])
        ax.text(324, 44, "Fit selection", color=_MUTED)
        ax.text(
            324,
            28,
            f"{len(data['subset'] or data['symbols'])} of {count} atoms",
            fontsize=10,
            fontweight="bold",
            color=_INK,
        )


def render(overlay: dict[str, Any], fmt: str) -> bytes:
    """Render the server-computed overlay in the shared desktop publication style."""
    count = len(overlay["symbols"])
    if not 1 <= count <= 1500:
        raise ConfigError("Show no more than 1,500 atoms in an overlay.")
    xyz = np.asarray([overlay["reference"], overlay["aligned"]], dtype=np.float64)
    if xyz.shape != (2, count, 3) or not np.isfinite(xyz).all() or np.abs(xyz).max() > 1e6:
        raise ConfigError("Check both sets of coordinates before rendering.")
    if not all(math.isfinite(overlay[k]) for k in ("yaw", "pitch")):
        raise ConfigError("Choose finite viewing angles.")
    labels = [overlay[k] for k in ("title", "reference_name", "current_name")]
    if any(
        not isinstance(t, str) or not t.isprintable() or not t.strip() or len(t) > 60
        for t in labels
    ):
        raise ConfigError("Use 1 to 60 printable characters per label.")
    radii = np.array([covalent_radii[atomic_numbers[s]] for s in overlay["symbols"]])
    with plot_style():
        from matplotlib.figure import Figure
        from matplotlib.font_manager import FontProperties
        from matplotlib.textpath import TextToPath

        fig = Figure(figsize=(_WIDTH / 72, _HEIGHT / 72), dpi=72, facecolor="white")
        ax = fig.add_axes((0, 0, 1, 1))
        ax.set_axis_off()
        ax.set(xlim=(0, _WIDTH), ylim=(0, _HEIGHT))
        measure = TextToPath()
        prop = FontProperties(size=13, weight="bold")
        width = measure.get_text_width_height_descent(labels[0], prop, False)[0]
        ax.text(
            15,
            _HEIGHT - 18,
            labels[0],
            fontsize=13 * min(1, (_WIDTH - 30) / max(1, width)),
            va="center",
            fontweight="bold",
            color=_INK,
        )
        for i, (name, color) in enumerate(zip(labels[1:], (_AMBER, _TEAL), strict=True)):
            x, y = 20 + i * _WIDTH / 2, _HEIGHT - 38
            ax.plot(x, y, marker="o", ms=8, mec=color, mew=1.2, mfc="none" if i == 0 else color)
            text = ("Reference" if i == 0 else "Current") + " · " + name
            while (
                measure.get_text_width_height_descent(text, FontProperties(size=8), False)[0]
                > _WIDTH / 2 - 48
            ):
                text = text[:-2] + "…"
            ax.text(x + 10, y, text, color=_INK, va="center")
        notes = _scene(ax, overlay, xyz.reshape(-1, 3), radii)
        _caption(ax, overlay)
        ax.plot([15, _WIDTH - 15], [60, 60], color="#dce5e9", lw=0.7)
        ax.text(15, 9, "    ·    ".join(notes), color=_MUTED, fontsize=7.3)
        return figure_bytes(fig, fmt)
