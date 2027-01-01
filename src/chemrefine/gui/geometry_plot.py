"""Depth-ordered molecular illustrations for the desktop draft and exported figures."""

from __future__ import annotations

from typing import Any

import numpy as np
from ase.data import atomic_numbers, covalent_radii
from ase.data.colors import jmol_colors

from chemrefine.gui.reaction_plot import figure_bytes, plot_style

_COLORS = {"H": "#f2f7fc", "C": "#526a82", "O": "#d94249", "N": "#3d65c4", "S": "#efbe37"}


def render(data: dict[str, Any], fmt: str) -> bytes:
    """Draw the same orthographic model for preview and vector or high-resolution output."""
    from matplotlib.colors import to_rgb
    from matplotlib.figure import Figure
    from matplotlib.patches import Circle

    frame = data["frame"]
    coords = np.asarray(frame["positions"])
    a, b = np.deg2rad([data["yaw"], data["pitch"]])
    x, y, z = (coords - coords.mean(axis=0)).T
    xx = x * np.cos(a) + z * np.sin(a)
    depth = z * np.cos(a) - x * np.sin(a)
    points = np.column_stack(
        [xx, y * np.cos(b) - depth * np.sin(b), depth * np.cos(b) + y * np.sin(b)]
    )
    colors = []
    radii = []
    for symbol in frame["symbols"]:
        n = atomic_numbers[symbol]
        rgb = _COLORS.get(symbol, jmol_colors[min(n, len(jmol_colors) - 1)])
        colors.append(np.array(to_rgb(rgb)))
        radii.append(0.12 + 0.31 * min(1.6, float(covalent_radii[n])))
    rad = np.array(radii)
    low = (points[:, :2] - rad[:, None]).min(axis=0)
    high = (points[:, :2] + rad[:, None]).max(axis=0)
    factor = min(442 / (high[0] - low[0]), 242 / (high[1] - low[1]), 112)
    points[:, :2] = (points[:, :2] - (low + high) / 2) * factor + [252, 173]
    rad *= factor
    with plot_style():
        fig = Figure(figsize=(7, 5), dpi=72, facecolor="white")
        ax = fig.add_axes((0, 0, 1, 1))
        ax.set(xlim=(0, 504), ylim=(0, 360))
        ax.set_axis_off()
        ink = "#193752"
        ax.text(
            16,
            333,
            data["title"],
            fontsize=min(14, 465 / len(data["title"])),
            fontweight="bold",
            color=ink,
        )
        order = np.argsort(np.argsort(points[:, 2], kind="stable"), kind="stable")
        for i, j in data["guide_pairs"]:
            level = min(order[i], order[j]) * 3
            ax.plot(
                *points[[i, j], :2].T,
                color="#758b9e",
                lw=max(0.5, 0.113 * factor),
                solid_capstyle="round",
                zorder=float(level),
            )
        for i, (px, py, _) in enumerate(points):
            r = rad[i]
            color = colors[i]
            level = order[i] * 3 + 1
            ax.add_patch(
                Circle((px, py), r, facecolor=color, edgecolor=color * 0.6, lw=0.45, zorder=level)
            )
            if r >= 3:
                ax.add_patch(
                    Circle(
                        (px - 0.24 * r, py + 0.32 * r),
                        r * 0.43,
                        facecolor=color * 0.72 + 0.28,
                        edgecolor="none",
                        zorder=level + 0.1,
                    )
                )
            if data["labels"] and r >= 7:
                text = frame["symbols"][i] + str(i + 1)
                size = min(9, 2.6 * r / len(text))
                if size >= 5:
                    ax.text(
                        px,
                        py,
                        text,
                        color=ink if np.mean(color) > 0.59 else "white",
                        ha="center",
                        va="center",
                        fontsize=size,
                        fontweight="bold",
                        zorder=level + 1,
                    )
        ax.text(
            16,
            14,
            "Distance guides only  ·  Labels use reference rows where space permits",
            fontsize=8,
            color="#52687c",
            zorder=9999,
        )
        return figure_bytes(fig, fmt)
