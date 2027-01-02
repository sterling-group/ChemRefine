"""Private, review-bound report generation from the desktop and immutable observations.

Canvas images remain separate from recorded scientific evidence. All renderer inputs
and the independently reconstructed source files are bound to the preview receipt.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import hmac
import io
import json
import math
import re
import struct
import textwrap
import zlib
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from flask import current_app
from pydantic import Field, ValidationError, field_validator

from chemrefine import __version__, workflows
from chemrefine import remote_wire as wire
from chemrefine.catalog_models import canonical
from chemrefine.errors import ConfigError
from chemrefine.gui import study_analysis, transfer_study, visuals
from chemrefine.gui.reaction_plot import plot_style

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

Row = dict[str, Any]
_PNG = "data:image/png;base64,"
_MAGIC = b"\x89PNG\r\n\x1a\n"
_INK = "#15334e"
_MUTED = "#485f72"
_ACCENT = "#006e72"
_CASES = ("doublet", "cation_singlet", "cation_triplet")
_LEGEND = ("Neutral doublet", "Cation singlet", "Cation triplet")


class _Label(wire.Record):
    """A printable heading shared by the report and its individual panels."""

    title: str = Field(min_length=1, max_length=100)

    @field_validator("title")
    @classmethod
    def title_visible(cls, value: str) -> str:
        """Exclude empty titles and control characters from printed headings."""
        if not value.isprintable() or not value.strip():
            raise ValueError("Enter a visible title.")
        return value.strip()

    @field_validator("caption", "notes", "refs", check_fields=False)
    @classmethod
    def plain_text(cls, value: str) -> str:
        """Normalize pasted line endings while retaining paragraph breaks."""
        cleaned = value.replace("\r\n", "\n")
        if not cleaned.replace("\n", "").isprintable():
            raise ValueError("Use plain text and line breaks only.")
        return cleaned.strip()


class _Panel(_Label):
    """One captured raster and its user-supplied context."""

    image: str = Field(min_length=64, max_length=16 * 1024**2 + len(_PNG))
    caption: str = Field(default="", max_length=600)


class _Draft(_Label):
    """An arrangement of panels, optional recorded study and supporting text."""

    source: Literal["panels", "archive", "transfer"]
    columns: int = Field(ge=1, le=3)
    step: int | None = None
    revision: str | None = Field(default=None, max_length=64)
    run: str | None = Field(default=None, max_length=24)
    panels: list[_Panel] = Field(max_length=12)
    notes: str = Field(default="", max_length=6000)
    refs: str = Field(default="", max_length=6000)


class _Export(_Draft):
    """Bind the requested destination and confirmation to the last proof."""

    folder: str = Field(min_length=1, max_length=4096)
    approval: wire.Digest
    confirm: bool


@dataclass
class _Study:
    """The parts used for the generated page and standalone supporting files."""

    summary: str
    methods: str
    label: str
    details: list[str]
    frame: int
    symbols: list[str]
    positions: list[list[float]]
    series: list[tuple[str, list[float | None]]]
    axis: str
    citation: str
    files: dict[str, bytes]


def _archive(spec: _Draft) -> _Study:
    """Use exactly the CSV screening policy and immutable source of Supporting information."""
    selection = study_analysis.Selection.model_validate(
        {"revision": spec.revision, "step": spec.step}
    )
    files = study_analysis.supporting(selection, [])
    evidence = json.loads(files["evidence.json"])
    summary = evidence["summary"]
    step = evidence["step"]
    rows = step["observations"]
    if not rows:
        raise ConfigError("Choose an archive step with recorded molecular structures.")
    csv_rows = list(csv.DictReader(io.StringIO(files["energies.csv"].decode())))
    # Plot absolute energies, since stages may contain distinct compositions.
    values = [float(r["energy_hartree"]) if r["energy_hartree"] else None for r in csv_rows]
    first = next((i for i, v in enumerate(values) if v is not None), 0)
    n = sum(v is not None for v in values)
    unknown = sum(
        v is not None and (r["converged"] is None or r["terminated_normally"] is None)
        for r, v in zip(rows, values, strict=True)
    )
    method = " · ".join(
        filter(
            None, (step["engine"], step["operation"], step["algorithm"], step["xc"], step["basis"])
        )
    )
    details = [
        f"{summary['label']} · step {spec.step} · {summary['evidence']} evidence",
        f"Method as recorded · {method}",
        f"Charge {step['charge']} · multiplicity {step['multiplicity']} · archive order.",
        f"Unconfirmed convergence or termination · {unknown} plotted.",
        "Evaluated energies without failure flags. Verify methods, species and references.",
        f"Revision {selection.revision}",
        f"Run {summary['run_id']} · {summary['producer']}",
    ]
    return _Study(
        f"Structures · {len(rows)}   /   Electronic energies · {n}",
        files["methods.txt"].decode(),
        "Archived observations",
        details,
        first + 1,
        rows[first]["symbols"],
        rows[first]["positions_angstrom"],
        [("Electronic energy", values)],
        "Electronic energy (Ha)",
        "",
        files,
    )


def _transfer(spec: _Draft) -> _Study:
    """Generate the hydrogen-transfer report from the same measured frames as the study."""
    if not spec.run or not re.fullmatch(r"(?:example|[0-9a-f]{24})", spec.run):
        raise ConfigError("Choose a completed hydrogen study or the recorded example.")
    data = transfer_study.result(spec.run)
    frames = data["frames"]
    entries = [item for item in workflows.search() if item.get("revision") == data["revision"]]
    if len(entries) != 1:
        raise ConfigError("The study workflow reference cannot be verified.")
    engines = ", ".join(entries[0]["engines"])
    citation = f"Hydrogen transfer study referenced by the workflow · https://doi.org/{data['doi']}"
    details = [
        f"{data['origin']} · H + H₂ · {engines} · {data['method']}",
        "Each series has its own energy zero at frame 1. Connecting lines only guide the eye.",
        "The five sampled geometries do not establish a transition state or a free energy barrier.",
        f"Workflow comparison value {data['literature']:.2f} kJ/mol · "
        f"signed difference {data['deviation']:+.4f} kJ/mol.",
        f"Maximum doublet mirror difference {data['symmetry_error']:.3g} kJ/mol.",
        f"Run {spec.run} · workflow revision {data['revision']}",
        citation,
    ]
    summary = f"Neutral doublet · frame 3 minus frame 1 = {data['barrier']:.3f} kJ/mol"
    methods = (
        "\n".join(
            [
                summary,
                *details,
                f"Input SHA-256 {data['digest']}",
                "Coordinates in angstrom. Energies are electronic.",
            ]
        )
        + "\n"
    )
    csv_file = io.StringIO(newline="")
    writer = csv.writer(csv_file)
    writer.writerow(
        [
            "frame",
            "d12_A",
            "d23_A",
            "state",
            "energy_hartree",
            "relative_kj_mol",
            "S_squared",
            "occ1",
            "occ2",
            "occ3",
        ]
    )
    xyz = []
    series = []
    for i, frame in enumerate(frames, 1):
        xyz.extend(["3", f"frame={i} units=angstrom"])
        xyz.extend("H " + " ".join(map(repr, coord)) for coord in frame["positions"])
        for state in _CASES:
            row = frame[state]
            writer.writerow(
                [
                    i,
                    *frame["distances"],
                    state,
                    row["energy"],
                    row["delta"],
                    row["spin_square"],
                    *row["occupations"],
                ]
            )
    for key, label in zip(_CASES, _LEGEND, strict=True):
        series.append((label, [frame[key]["delta"] for frame in frames]))
    files = {
        "methods.txt": methods.encode(),
        "structures.xyz": ("\n".join(xyz) + "\n").encode(),
        "energies.csv": csv_file.getvalue().encode(),
        "evidence.json": canonical(data),
    }
    return _Study(
        summary,
        methods,
        "Hydrogen transfer",
        details,
        3,
        frames[2]["symbols"],
        frames[2]["positions"],
        series,
        "Relative energy (kJ/mol)",
        citation,
        files,
    )


def _panel_png(panel: _Panel) -> tuple[bytes, Row]:
    """Check dimensions before decoding and discard ancillary chunks including metadata.

    RGB/RGBA noninterlaced 8-bit input is sufficient for a desktop canvas. Ancillary
    blocks must never bring along embedded files, compressed text or animation.
    """
    if not panel.image.startswith(_PNG):
        raise ConfigError("Only canvas PNG images are accepted.")
    raw = base64.b64decode(panel.image[len(_PNG) :], validate=True)
    if raw[:8] != _MAGIC or raw[8:16] != b"\0\0\0\rIHDR" or len(raw) < 45:
        raise ConfigError("Panel PNG header is invalid.")
    w, h, depth, color, compression, filtering, interlace = struct.unpack(">IIBBBBB", raw[16:29])
    if not (1 <= w <= 12000 and 1 <= h <= 12000 and w * h <= 16_000_000):
        raise ConfigError("Reduce each panel to 16 megapixels and 12,000 pixels per side.")
    if depth != 8 or color not in (2, 6) or compression or filtering or interlace:
        raise ConfigError("Use an 8-bit RGB or RGBA canvas.")
    clean = bytearray(_MAGIC)
    offset = 8
    seen = False
    for _ in range(8192):
        if offset + 12 > len(raw):
            break
        length = int.from_bytes(raw[offset : offset + 4], "big")
        chunk = raw[offset + 4 : offset + 8]
        end = offset + 12 + length
        if end > len(raw) or zlib.crc32(raw[offset + 4 : end - 4]) != int.from_bytes(
            raw[end - 4 : end], "big"
        ):
            break
        if chunk == b"IEND":
            if not seen or length or end != len(raw):
                break
            clean.extend(raw[offset:end])
            return bytes(clean), {
                "width": w,
                "height": h,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "render_sha256": hashlib.sha256(clean).hexdigest(),
            }
        if chunk == b"IDAT" or offset == 8:
            clean.extend(raw[offset:end])
            if chunk == b"IDAT":
                seen = True
        elif chunk in (b"acTL", b"fdAT", b"fcTL", b"tRNS") or not chunk[:1].islower():
            break
        offset = end
    raise ConfigError("Panel PNG is incomplete or unsupported. Capture this panel again.")


def _layout(title: str, heading: str, page: int) -> Figure:
    """Use physical points on a letter sheet for consistent preview and vector output."""
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    fig = Figure(figsize=(8.5, 11), dpi=72, facecolor="white")
    fig.text(
        0.065,
        0.939,
        "CHEMREFINE     /     " + heading.upper(),
        color=_ACCENT,
        size=9,
        weight="bold",
    )
    fig.text(0.935, 0.939, f"{page:02d}", color=_MUTED, ha="right", size=9)
    for size in (17, 15, 13, 11, 9):
        lines = _wrap(title, 530, size, bold=True)
        if len(lines) <= 2:
            break
    fig.text(0.065, 0.915, "\n".join(lines), color=_INK, size=size, weight="bold", va="top")
    fig.add_artist(Line2D([0.065, 0.935], [0.062, 0.062], linewidth=0.6, color="#b7cdd7"))
    fig.text(0.065, 0.038, f"ChemRefine {__version__}  ·  Research record", color=_MUTED, size=8)
    fig.text(
        0.935,
        0.038,
        "Review methods, sources and assignments before publication.",
        ha="right",
        color=_MUTED,
        size=8,
    )
    return fig


def _wrap(text: str, width: float, font: float = 10, *, bold: bool = False) -> list[str]:
    """Wrap in points, including identifiers and long URLs, without interpreting markup."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextToPath

    fp = FontProperties(family="DejaVu Sans", size=font, weight="bold" if bold else "normal")
    measure = TextToPath().get_text_width_height_descent
    lines = []
    for paragraph in text.splitlines():
        for line in textwrap.wrap(
            paragraph, width=max(1, int(width / (font * 0.54))), break_on_hyphens=False
        ):
            while measure(line, fp, ismath=False)[0] > width:
                length = max(1, int(len(line) * 0.9))
                if line.rfind(" ", 0, length) > length // 2:
                    length = line.rfind(" ", 0, length)
                while length > 1 and measure(line[:length], fp, ismath=False)[0] > width:
                    length -= 1
                lines.append(line[:length])
                line = line[length:].lstrip()
            if line:
                lines.append(line)
    return lines


def _plot_data(ax: Axes, study: _Study) -> None:
    """Do not connect disjoint archived observations or infer their reaction coordinate."""
    from matplotlib.ticker import MaxNLocator

    many = len(study.series) > 1
    plotted = False
    for i, (label, values) in enumerate(study.series):
        entries = [(index, v) for index, v in enumerate(values, 1) if v is not None]
        if not entries:
            continue
        plotted = True
        x, y = zip(*entries, strict=True)
        ax.plot(
            x,
            y,
            linestyle="-" if many else "none",
            marker=("o", "s", "^")[i],
            color=(_ACCENT, "#b75c1a", "#705599")[i],
            label=label,
            markersize=4 if len(x) < 60 else 2,
            linewidth=1.2,
        )
    if many:
        ax.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.30), ncols=3, fontsize=8, frameon=False
        )
    if not plotted:
        ax.set_axis_off()
        ax.text(
            0.5,
            0.5,
            "No eligible electronic energies were recorded.",
            transform=ax.transAxes,
            ha="center",
            color=_MUTED,
        )
        return
    ax.set_ylabel(study.axis, size=9)
    ax.set_xlabel("Sampled frame" if many else "Archive frame", size=9)
    count = len(study.series[0][1])
    ax.set_xlim(0.5, count + 0.5)
    if count <= 10:
        ax.set_xticks(range(1, count + 1))
    else:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8, prune="both"))
    if count == 1 and (value := study.series[0][1][0]) is not None:
        ax.set_yticks([value], [f"{value:.7g}"])
        ax.annotate(
            f"{value:.9f} Ha",
            (1, value),
            xytext=(0, 12),
            textcoords="offset points",
            ha="center",
            color=_INK,
        )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#dee7ec", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=_MUTED)


def _structure(ax: Axes, study: _Study) -> None:
    """View the first two principal spatial directions, with bounded distance guides."""
    from ase.data import atomic_numbers, covalent_radii
    from ase.data.colors import jmol_colors
    from matplotlib.collections import LineCollection

    from chemrefine.gui.overlay_plot import guides

    xyz = np.asarray(study.positions, dtype=float)
    ax.set_axis_off()
    if np.max(np.abs(xyz)) > 1e7:
        raise ConfigError("Use molecular coordinates in angstrom near the origin.")
    centered = xyz - xyz.mean(axis=0)
    _, axes = np.linalg.eigh(centered.T @ centered)
    xy = centered @ axes[:, ::-1][:, :2]
    n = len(xy)
    ids = [atomic_numbers.get(s, 0) for s in study.symbols]
    radii = np.array([covalent_radii[i] for i in ids])
    if len(study.series) > 1:
        # H₃ has two surveyed separations. Draw the sampled coordinates,
        # without implying ordinary bonds at the symmetric geometry.
        ax.plot(xy[:, 0], xy[:, 1], ls="--", color="#7a93a2", lw=1.4, zorder=1)
        for i in (0, 1):
            ax.annotate(
                f"{math.dist(xyz[i], xyz[i + 1]):.3f} Å",
                (xy[i] + xy[i + 1]) / 2,
                xytext=(0, -18),
                textcoords="offset points",
                ha="center",
                size=7,
                color=_MUTED,
            )
    elif n <= 2000:
        edges = guides(xyz, radii)
        if edges:
            ax.add_collection(
                LineCollection(xy[np.asarray(edges)], colors="#7a93a2", linewidths=1.7, zorder=1)
            )
    colors = [jmol_colors[min(i, len(jmol_colors) - 1)] for i in ids]
    size = max(1, min(380, 1900 / n))
    ax.scatter(
        xy[:, 0],
        xy[:, 1],
        s=size,
        c=colors,
        edgecolors=_INK,
        linewidths=0.6,
        zorder=2,
        rasterized=n > 2000,
    )
    if n <= 8:
        for symbol, (x, y) in zip(study.symbols, xy, strict=True):
            ax.annotate(
                symbol,
                (x, y),
                xytext=(0, 15),
                textcoords="offset points",
                ha="center",
                color=_INK,
                size=8,
            )
    ax.set_aspect("equal", adjustable="datalim")
    ax.margins(0.28)


def _study_page(req: _Draft, study: _Study) -> Figure:
    """Compose the front page from recorded measurements and their provenance."""
    fig = _layout(req.title, study.label, 1)
    fig.text(0.065, 0.826, study.summary, color=_ACCENT, size=12, weight="bold")
    _plot_data(fig.add_axes((0.162, 0.585, 0.754, 0.186)), study)
    fig.text(
        0.065,
        0.447,
        f"Frame {study.frame}  ·  {len(study.symbols)} atoms",
        color=_INK,
        size=10,
        weight="bold",
    )
    _structure(fig.add_axes((0.06, 0.267, 0.30, 0.15)), study)
    fig.text(0.065, 0.214, "Projection · distance guides only", color=_MUTED, size=8)
    fig.text(0.386, 0.447, "Methods and interpretation", color=_INK, size=10, weight="bold")
    lines = [line for part in study.details for line in _wrap(part, 325, 9)]
    if len(lines) > 20:
        lines = [*lines[:19], "See methods.txt for complete details."]
    fig.text(0.386, 0.425, "\n".join(lines), color=_INK, size=9, linespacing=1.28, va="top")
    return fig


def _panels(req: _Draft, images: list[bytes], start: int) -> Iterator[Figure]:
    """Keep letter and label together. Preserve aspect ratios despite disparate inputs."""
    from PIL import Image

    cols = req.columns
    rows = 1 if cols == 1 else 2
    width = (0.87 - (cols - 1) * 0.025) / cols
    height = 0.74 / rows
    for page, first in enumerate(range(0, len(images), rows * cols), start):
        fig = _layout(req.title, "User figures", page)
        for i, raw in enumerate(images[first : first + rows * cols]):
            index = first + i
            item = req.panels[index]
            x = 0.065 + (i % cols) * (width + 0.025)
            top = 0.825 - (i // cols) * height
            title = _wrap(chr(65 + index) + "   " + item.title, width * 612, 10, bold=True)
            if len(title) > 2:
                title = [*title[:1], title[1] + "…"]
            fig.text(x, top, "\n".join(title), size=10, weight="bold", color=_INK, va="top")
            with Image.open(io.BytesIO(raw), mode="r", formats=["PNG"]) as img:
                img.thumbnail(
                    (math.ceil(612 * width * 4.2), math.ceil(792 * (height - 0.13) * 4.2))
                )
                ax = fig.add_axes((x, top - height + 0.09, width, height - 0.135))
                ax.imshow(img, interpolation="none")
                ax.set_axis_off()
            lines = _wrap(item.caption, width * 612, 8)
            if len(lines) > 4:
                lines = [*lines[:3], "Full caption in supplement."]
            fig.text(x, top - height + 0.077, "\n".join(lines), size=8, color=_MUTED, va="top")
        yield fig


def _transfer_table(fig: Figure, study: _Study) -> None:
    """Print the ordered numeric evidence even when the figure is viewed without the CSV."""
    from matplotlib.patches import Rectangle

    records = json.loads(study.files["evidence.json"])
    cols = (0.072, 0.237, 0.343, 0.506, 0.636, 0.760, 0.910)
    labels = ("Frame", "r₁₂ / Å", "r₂₃ / Å", "E / Eₕ", "ΔE", "⟨S²⟩", "n₁  n₂  n₃")
    for k, (state, title) in enumerate(zip(_CASES, _LEGEND, strict=True)):
        top = 0.824 - 0.202 * k
        fig.text(0.065, top, title, color=_ACCENT, size=10, weight="bold")
        for i in range(6):
            y = top - 0.031 - 0.026 * i
            if i % 2 == 0:
                fig.add_artist(
                    Rectangle(
                        (0.065, y - 0.007),
                        0.87,
                        0.025,
                        transform=fig.transFigure,
                        facecolor="#e8f2f6" if i == 0 else "#f5f8fa",
                        edgecolor="none",
                    )
                )
            if i:
                frame = records["frames"][i - 1]
                entry = frame[state]
                values = (
                    str(i),
                    *(f"{x:.4f}" for x in frame["distances"]),
                    f"{entry['energy']:.8f}",
                    f"{entry['delta']:.4f}",
                    f"{entry['spin_square']:.4f}",
                    "  ".join(f"{n:.3f}" for n in entry["occupations"]),
                )
            else:
                values = labels
            for j, (x, v) in enumerate(zip(cols, values, strict=True)):
                fig.text(
                    x,
                    y,
                    v,
                    size=8,
                    weight="bold" if i == 0 else "normal",
                    color=_INK,
                    ha="left" if j == 0 else "right",
                )
    fig.text(
        0.065,
        0.214,
        "ΔE in kJ/mol relative to frame 1 of each state. The last column lists active occupations.",
        size=8,
        color=_MUTED,
    )


def _supplement(req: _Draft, study: _Study | None, start: int) -> Iterator[Figure]:
    """Keep all user-supplied text, including long panel captions, in the PDF."""
    parts = []
    if req.notes:
        parts.append(("Research notes", req.notes))
    if req.refs:
        parts.append(("User-supplied references", req.refs))
    if study and req.source == "transfer":
        table = _layout(req.title, "Numerical supplement", start)
        _transfer_table(table, study)
        table.text(0.065, 0.165, "Workflow source", size=10, weight="bold", color=_ACCENT)
        table.text(0.065, 0.144, study.citation, size=9, color=_INK)
        yield table
        start += 1
    elif study and study.citation:
        parts.append(("Workflow source", study.citation))
    for index, panel in enumerate(req.panels):
        width = ((0.87 - (req.columns - 1) * 0.025) / req.columns) * 612
        title = chr(65 + index) + "   " + panel.title
        if len(_wrap(panel.caption, width, 8)) > 4 or len(_wrap(title, width, 10, bold=True)) > 2:
            parts.append((title, panel.caption))
    if not parts:
        return
    lines: list[tuple[str, bool]] = []
    for title, content in parts:
        lines.extend((line, True) for line in _wrap(title, 522, 10, bold=True))
        lines.extend((line, False) for line in _wrap(content, 522, 10))
        lines.append(("", False))
    if len(lines) > 512:
        raise ConfigError("Condense notes, references and captions to at most 512 wrapped lines.")
    for number, index in enumerate(range(0, len(lines), 42), start):
        fig = _layout(req.title, "Supplement", number)
        for i, (text, bold) in enumerate(lines[index : index + 42]):
            fig.text(
                0.065,
                0.817 - i * 0.0173,
                text,
                size=10,
                color=_ACCENT if bold else _INK,
                weight="bold" if bold else "normal",
            )
        yield fig


def _pages(req: _Draft, study: _Study | None, images: list[bytes]) -> Iterator[Figure]:
    """Preserve the numbering of study, figure and supplement pages."""
    count = 0
    if study is not None:
        yield _study_page(req, study)
        count += 1
    for sheet in _panels(req, images, count + 1):
        count += 1
        yield sheet
    yield from _supplement(req, study, count + 1)


def _png(fig: Figure, dpi: int) -> bytes:
    """Render a single page on white at the requested output resolution."""
    stream = io.BytesIO()
    fig.savefig(
        stream, format="png", dpi=dpi, facecolor="white", metadata={"Software": "ChemRefine"}
    )
    return stream.getvalue()


def _prepare(req: _Draft) -> Row:
    """Rebuild the evidence, verify panel dimensions and prove or export the report."""
    if req.source == "panels" and not req.panels:
        raise ConfigError("Add at least one captured panel or choose a study.")
    if sum(len(p.image) for p in req.panels) > 48 * 1024**2:
        raise ConfigError("Reduce the combined panel size below 48 MiB.")
    study = (
        _archive(req)
        if req.source == "archive"
        else _transfer(req)
        if req.source == "transfer"
        else None
    )
    source = study.label if study else "Independent canvas panels"
    summary = (
        study.summary if study else f"Panels · {len(req.panels)}   /   Columns · {req.columns}"
    )
    images = []
    panels = []
    pixels = 0
    for p in req.panels:
        png, detail = _panel_png(p)
        pixels += detail["width"] * detail["height"]
        if pixels > 48_000_000:
            raise ConfigError("Limit the total panel area to 48 megapixels.")
        images.append(png)
        panels.append({"title": p.title, "caption": p.caption, **detail})
    files = study.files.copy() if study else {}
    meta = {
        "version": "chemrefine.publication/1",
        "chemrefine": __version__,
        "title": req.title,
        "columns": req.columns,
        "source": req.source,
        "study": source,
        "summary": summary,
        "evidence": {key: hashlib.sha256(content).hexdigest() for key, content in files.items()},
        "panels": panels,
        "notes": req.notes,
        "references": req.refs,
    }
    token = hmac.digest(
        current_app.extensions["catalog_review_key"], b"publication/1\0" + canonical(meta), "sha256"
    ).hex()
    from matplotlib.backends.backend_pdf import PdfPages

    if isinstance(req, _Export):
        if not req.confirm or not hmac.compare_digest(token, req.approval):
            raise ConfigError("Preview and confirm the current report before exporting.")
        output = io.BytesIO()
        with PdfPages(
            output, metadata={"Title": req.title, "Creator": "ChemRefine", "CreationDate": None}
        ) as pdf:
            for i, fig in enumerate(_pages(req, study, images), 1):
                pdf.savefig(fig, dpi=300)
                if i == 1:
                    files["png"] = _png(fig, 300)
                fig.clear()
        files["pdf"] = output.getvalue()
        for i, image in enumerate(images):
            files[f"panel-{chr(65 + i)}.png"] = image
        files["notes.txt"] = (
            "\n\n".join(
                [
                    req.title,
                    "Research notes",
                    req.notes,
                    "User-supplied references",
                    req.refs,
                    *[
                        f"{chr(65 + i)}. {item.title}\n{item.caption}"
                        for i, item in enumerate(req.panels)
                    ],
                ]
            )
            + "\n"
        ).encode()
        meta["files"] = {key: hashlib.sha256(content).hexdigest() for key, content in files.items()}
        return visuals.save_capture(req.folder, "report", meta, files)
    pages = []
    for fig in _pages(req, study, images):
        pages.append(_PNG + base64.b64encode(_png(fig, 100)).decode("ascii"))
        fig.clear()
    return {
        "approval": token,
        "image": pages[0],
        "pages": pages,
        "page_count": len(pages),
        "summary": summary,
        "methods": study.methods if study else "",
    }


def prepare(body: Row, *, save: bool) -> Row:
    """Review or export a sealed study and/or layout in the authenticated desktop."""
    try:
        req = (_Export if save else _Draft).model_validate(body)
    except ValidationError as exc:
        raise ConfigError("Check the source, report title, layout, notes and panel sizes.") from exc
    try:
        with plot_style():
            return _prepare(req)
    except (ValueError, SyntaxError, OSError, OverflowError, struct.error) as exc:
        raise ConfigError("Check the selected study, output folder and PNG panel data.") from exc
