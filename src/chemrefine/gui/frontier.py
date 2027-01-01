"""Desktop-only orbital diagrams and explicit, provenance-bound figure exports."""

from __future__ import annotations

import base64
import csv
import hmac
import io as streams
import os
import secrets
from pathlib import Path
from statistics import mean
from typing import Any

from flask import Blueprint, current_app, request
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from chemrefine import compute, io, portable_files
from chemrefine.catalog_models import Digest, canonical
from chemrefine.errors import ConfigError
from chemrefine.gui.orbital_data import TABLE_WARNING, Frontier, analyse
from chemrefine.gui.reaction_plot import figure_bytes, plot_style

routes = Blueprint("frontier", __name__, url_prefix="/api/frontier")
Row = dict[str, Any]
_INK = "#16354d"
_NOTE = "#48647a"
_COLORS = {
    "homo": "#007974",
    "occupied": "#306070",
    "lumo": "#ad4a20",
    "virtual": "#827369",
    "fractional": "#6e4e9c",
}


class _Review(Frontier):
    """Optionally link an unedited, session-signed set of levels to its geometry."""

    provenance: str | None = Field(default=None, max_length=32768)


def _signature(record: bytes, table: str) -> str:
    """Bind the exact origin record and table without retaining raw grids on the server."""
    key = current_app.extensions["catalog_review_key"]
    return hmac.digest(key, b"levels/1\0" + record + b"\0" + table.encode(), "sha256").hex()


def linked_result(result: Row, geometry: Row, *, example: bool = False) -> Row:
    """Carry the coordinates and solver settings into a subsequent figure export."""
    meta = {k: v for k, v in result.items() if k not in {"table", "channels"}}
    record = canonical(
        {
            **meta,
            "example": example,
            "symbols": geometry["symbols"],
            "positions_angstrom": geometry["positions"],
        }
    )
    token = _signature(record, result["table"]) + "." + record.decode()
    return {**result, "provenance": token}


class _Save(BaseModel):
    """Only re-render a reviewed text input in the current desktop session."""

    model_config = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True)
    spec: _Review
    folder: str = Field(min_length=1, max_length=4096)
    approval: Digest
    confirm: bool


def _shown(channel: Row, n: int) -> list[Row]:
    """A local frontier window, including both sides of an occupation boundary."""
    levels: list[Row] = channel["levels"]
    full = 2 if channel["spin"] == "restricted" else 1
    edge = next((i for i, v in enumerate(levels) if v["occupation"] < full), len(levels))
    return levels[max(0, edge - n) : edge + n]


def _separate(coords: list[float], top: float, bottom: float) -> list[float]:
    """Spread labels without moving the true energy lines in a near-degenerate manifold."""
    # Pool neighboring labels that would overlap, centering each stack at its mean.
    groups: list[list[float]] = []
    for i, y in enumerate(coords):
        groups.append([y - i * 15])
        while len(groups) > 1 and mean(groups[-2]) > mean(groups[-1]):
            groups[-2].extend(groups.pop())
    limit = bottom - (len(coords) - 1) * 15
    anchors = [max(top, min(limit, mean(group))) for group in groups for _ in group]
    return [a + 15 * i for i, a in enumerate(anchors)]


def _number(value: float) -> str:
    """Bound the label width without implying a zero gap for small positive intervals."""
    if abs(value) >= 1e4 or 0 < abs(value) < 0.0001:
        return f"{value:.2e}"
    return f"{value or 0:.4f}"


def diagram(data: Row, fmt: str) -> tuple[bytes, list[Row]]:
    """Generate one vector layout and normalized label hit coordinates for the desktop."""
    with plot_style():
        from matplotlib.figure import Figure
        from matplotlib.font_manager import FontProperties, findfont, get_font
        from matplotlib.textpath import TextToPath
        from matplotlib.ticker import MaxNLocator

        font = get_font(findfont(FontProperties())).get_charmap()
        if any(ord(ch) not in font for ch in data["title"]):
            raise ConfigError("Use a title supported by the DejaVu Sans publication font.")
        text_width = TextToPath().get_text_width_height_descent(
            data["title"], FontProperties(size=14, weight="bold"), False
        )[0]
        channels = data["channels"]
        shown = [list(reversed(_shown(c, data["window"]))) for c in channels]
        extent: list[float] = [v["energy_ev"] for rows in shown for v in rows]
        low, high = min(extent), max(extent)
        delta = high - low
        padding = max(delta * 0.11, 1e-8 * max(abs(low), 1)) if delta else 1.0
        low, high = low - padding, high + padding
        width = 490 if len(channels) == 1 else 680
        height = max(335, 15 * max(map(len, shown)) + 145)
        top, bottom, left = 83, height - 40, 57
        volume = (width - left - 12) / len(channels)
        fig = Figure(figsize=(width / 72, height / 72), dpi=72, facecolor="white")
        ax = fig.add_axes((0, 0, 1, 1))
        ax.set_axis_off()
        ax.set(xlim=(0, width), ylim=(height, 0))

        def y(energy: float) -> float:
            """Project each value onto the same physical axis."""
            return top + (high - energy) / (high - low) * (bottom - top)

        def label(x: float, ypos: float, s: str, **kwargs: Any) -> None:
            """Plain labels only, never TeX, links or arbitrary markup."""
            ax.text(x, ypos, s, va="center", zorder=6, **kwargs)

        label(
            15,
            19,
            data["title"],
            color=_INK,
            fontweight="bold",
            fontsize=14 * min(1, (width - 42) / max(1, text_width)),
        )
        label(15, 38, "Orbital energies    /    eV", color=_NOTE, fontsize=8)
        for offset, role, caption in [
            (234, "occupied", "Occupied"),
            (157, "virtual", "Empty"),
            (94, "fractional", "Partial"),
        ]:
            x: float = width - offset
            ax.plot([x, x + 12], [38, 38], color=_COLORS[role], linewidth=2)
            label(x + 17, 38, caption, color=_NOTE, fontsize=8)
        ax.plot([15, width - 15], [50, 50], color="#d8e4ec", lw=0.7)
        ticks = MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]).tick_values(low, high)
        for tick in ticks:
            if low <= tick <= high:
                yt = y(float(tick))
                label(left - 7, yt, f"{tick or 0:.4g}", ha="right", fontsize=7.5, color=_NOTE)
                ax.plot(
                    [left, width - 15],
                    [yt, yt],
                    lw=0.8 if tick == 0 else 0.5,
                    color="#c0d3de" if tick == 0 else "#e1ebf1",
                )
        ax.plot([left, left], [top, bottom], color="#a1b4c4", lw=0.75)
        spots = []
        for ci, (channel, levels) in enumerate(zip(channels, shown, strict=True)):
            x = left + volume * ci
            mid = x + volume * 0.32
            spin = channel["spin"]
            gap = channel["gap_ev"]
            caption = f"Gap  {_number(gap)} eV" if gap is not None else "Gap withheld"
            label(x + 9, 67, spin.title(), fontsize=10, color=_INK, fontweight="bold")
            label(
                x + volume - 10,
                67,
                caption,
                ha="right",
                color=_INK if gap is not None else "#934417",
                fontweight="bold",
                fontsize=10,
            )
            if ci:
                ax.plot([x, x], [top - 19, bottom], lw=0.7, color="#d8e4ec")
            if gap is not None and gap > 0:
                a, b = y(channel["homo"]["energy_ev"]), y(channel["lumo"]["energy_ev"])
                ax.plot([mid - 38, mid - 44, mid - 44, mid - 38], [a, a, b, b], color=_INK, lw=1.1)
                label(mid - 49, (a + b) / 2, "ΔE", color=_INK, ha="right", fontsize=9)
            coords = [y(v["energy_ev"]) for v in levels]
            labels = _separate(coords, top + 2, bottom - 2)
            for i, v in enumerate(levels):
                ychart, ylab = coords[i], labels[i]
                role = v["role"]
                color = _COLORS[role]
                frontier = role in ("homo", "lumo")
                # Exactly coincident lines share the horizontal span at the same energy.
                size = 52 / coords.count(ychart)
                start = mid - 28 + size * (i - coords.index(ychart))
                ax.plot(
                    [start, start + size - 1],
                    [ychart, ychart],
                    color=color,
                    lw=2.5 if frontier else 1.25,
                    ls="--" if role == "fractional" else "-",
                    solid_capstyle="butt",
                )
                ax.plot([mid + 24, mid + 49], [ychart, ylab], lw=0.65, color=color, alpha=0.6)
                ax.plot(mid + 49, ylab, marker="o", markersize=4.5 if frontier else 3, color=color)
                label(mid + 57, ylab, f"#{v['index']}", color=color, fontsize=7.5)
                if frontier:
                    label(
                        x + volume - 76,
                        ylab,
                        role.upper(),
                        ha="right",
                        color=color,
                        fontweight="bold",
                        fontsize=8,
                    )
                label(
                    x + volume - 10,
                    ylab,
                    _number(v["energy_ev"]),
                    color=color,
                    ha="right",
                    fontsize=8.5,
                    fontweight="bold" if frontier else "normal",
                )
                spots.append(
                    {"spin": spin, "index": v["index"], "x": (mid + 49) / width, "y": ylab / height}
                )
        ax.plot([15, width - 15], [height - 29, height - 29], color="#d8e4ec", lw=0.7)
        status = {
            "table": "Supplied table",
            "complete": "Completed output",
            "unconfirmed": "Unconfirmed output",
        }
        caption = status[data["status"]] + " · one-electron levels"
        if meta := data.get("calculation"):
            origin = "Example" if meta["example"] else "Local"
            caption = f"{origin} · {meta['method']} / {meta['basis']} · SCF converged"
        label(
            15,
            height - 15,
            caption,
            color=_NOTE,
            fontsize=8,
        )
        label(
            width - 15,
            height - 15,
            "Not an optical excitation energy",
            ha="right",
            color=_NOTE,
            fontsize=8,
        )
        return figure_bytes(fig, fmt), spots


def _save(req: _Save, data: Row) -> Row:
    """Export all supplied levels and review evidence but never write the source output."""
    folder = Path(io.expand_home(req.folder))
    if not folder.is_absolute() or "\0" in req.folder or not io.dir_there(folder):
        raise ConfigError("Choose an existing folder on this computer.")
    dest = folder / ("ChemRefine-frontier-" + secrets.token_hex(5))
    buf = streams.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(
        ["spin", "index", "occupation", "energy_ha", "energy_ev", "role", "gap_ha", "gap_ev"]
    )
    for channel in data["channels"]:
        for v in channel["levels"]:
            writer.writerow(
                [
                    channel["spin"],
                    v["index"],
                    v["occupation"],
                    v["energy_ha"],
                    v["energy_ev"],
                    v["role"],
                    channel["gap_ha"],
                    channel["gap_ev"],
                ]
            )
    files = {fmt: diagram(data, fmt)[0] for fmt in ("svg", "pdf", "png")}
    files.update(
        csv=buf.getvalue().encode(),
        json=canonical({"version": "chemrefine.frontier/1", "result": data}),
    )
    with io.user_write(dest):
        portable_files.mkdir_private(dest)
        for suffix, body in files.items():
            with os.fdopen(
                portable_files.open_private(dest / ("frontier." + suffix), exclusive=True), "wb"
            ) as out:
                out.write(body)
    return {"path": str(dest), "files": ["frontier." + suffix for suffix in files]}


@routes.post("/analyze")
@routes.post("/export")
def frontier() -> Row:
    """Require an authorized, local, same-origin session and explicit save confirmation."""
    if (
        not current_app.config["CHEMREFINE_DESKTOP"]
        or request.remote_addr != "127.0.0.1"
        or not request.host.startswith("127.0.0.1:")
        or request.origin != f"http://{request.host}"
        or request.mimetype != "application/json"
        or request.args
        or not 0 < (request.content_length or 0) <= 12 * 1024**2
    ):
        raise ConfigError("Open Frontier in the local desktop and use a table up to 8 MiB.")
    try:
        body = compute.decode_object(request.get_data(cache=False))
        save = _Save.model_validate(body) if request.path.endswith("/export") else None
        spec = save.spec if save else _Review.model_validate(body)
        data = analyse(spec)
        if spec.provenance is not None:
            seal, _, record = spec.provenance.partition(".")
            if not hmac.compare_digest(
                seal.encode(), _signature(record.encode(), spec.text).encode()
            ):
                raise ConfigError(
                    "The local energy table changed. Reopen the original calculation."
                )
            data["calculation"] = compute.decode_object(record.encode())
            data["warnings"].remove(TABLE_WARNING)
    except ValidationError:
        raise ConfigError(
            "Use an orbital source up to 8 MiB and a short, printable title."
        ) from None
    seal = hmac.digest(
        current_app.extensions["catalog_review_key"], b"frontier/1\0" + canonical(data), "sha256"
    ).hex()
    if save:
        if not save.confirm or not hmac.compare_digest(save.approval, seal):
            raise ConfigError("Review the current diagram before confirming export.")
        return _save(save, data)
    image, spots = diagram(data, "svg")
    return {
        "result": data,
        "image": "data:image/svg+xml;base64," + base64.b64encode(image).decode("ascii"),
        "spots": spots,
        "approval": seal,
    }
