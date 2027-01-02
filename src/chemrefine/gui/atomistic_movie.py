"""Render a fixed-camera GIF and export every numerical sample in a private directory."""

from __future__ import annotations

import csv
import io
import threading
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
from ase.data import atomic_numbers, covalent_radii
from ase.data.colors import jmol_colors

from chemrefine.errors import ConfigError
from chemrefine.gui import visuals

Row = dict[str, Any]
_LOCK = threading.Lock()


def _gif(report: Row, window: int, rate: int) -> tuple[bytes, list[int]]:
    """Use a single proper rotation and length scale for every frame in a window."""
    from matplotlib import get_data_path
    from PIL import Image, ImageDraw, ImageFont

    spec = report["source"]["spec"]
    atoms = spec["symbols"]
    rows = [r for r in report["data"]["rows"] if r["window"] == window]
    n = len(rows)
    indices = np.rint(np.linspace(0, n - 1, min(n, 100))).astype(int).tolist()
    xyz = np.asarray([rows[i]["positions"] for i in indices])
    centered = xyz - xyz.mean(axis=1, keepdims=True)
    _, _, axes = np.linalg.svd(centered.reshape(-1, 3), full_matrices=False)
    axes[-1] *= np.sign(np.linalg.det(axes))
    view = centered @ axes.T
    scale = min(140, 179 / (float(np.abs(view[:, :, :2]).max()) + 0.48))
    zs = [atomic_numbers[a] for a in atoms]
    colors = [tuple(map(int, jmol_colors[z] * 255)) for z in zs]
    fonts = Path(get_data_path()) / "fonts" / "ttf"
    bold = ImageFont.truetype(str(fonts / "DejaVuSans-Bold.ttf"), 23)
    text = ImageFont.truetype(str(fonts / "DejaVuSans.ttf"), 17)
    dark, teal = "#183451", "#047b77"
    static = Image.new("RGB", (960, 540), "white")
    pen = ImageDraw.Draw(static)
    pen.text((32, 24), f"{report['data']['engine']}    /    {spec['mode']}", fill=dark, font=bold)
    pen.text(
        (32, 63),
        f"Window {window + 1}   ·   Time in fs   ·   Display {rate} fps",
        fill=teal,
        font=text,
    )
    a, b = spec["first"] - 1, spec["second"] - 1
    pen.text(
        (500, 150), f"{atoms[a]}{a + 1}  -  {atoms[b]}{b + 1} distance / Å", fill=dark, font=bold
    )
    values = np.asarray([r["distance"] for r in rows])
    xs = np.linspace(506, 907, n)
    ys = 353 - 135 * (values - values.min()) / max(float(np.ptp(values)), 1e-12)
    pen.line(list(zip(xs.tolist(), ys.tolist(), strict=True)), fill=teal, width=3)
    pen.line((500, 370, 912, 370), fill="#b2c8d4", width=2)
    pen.text((500, 380), "0 fs", fill=dark, font=text)
    pen.text((912, 380), f"{rows[-1]['time_fs']:g} fs", anchor="ra", fill=dark, font=text)
    pen.text(
        (32, 496),
        "Centered coordinates  ·  Fixed scale  ·  Atom contacts are distance guides",
        font=text,
        fill=dark,
    )
    frames = []
    for k, i in enumerate(indices):
        image = static.copy()
        pen = ImageDraw.Draw(image)
        v = view[k]
        screen = v[:, :2] * [scale, -scale] + [245, 285]
        for p, q in combinations(range(len(atoms)), 2):
            if np.linalg.norm(v[p] - v[q]) < 1.15 * (covalent_radii[zs[p]] + covalent_radii[zs[q]]):
                pen.line(
                    [tuple(screen[p]), tuple(screen[q])],
                    fill="#a3b9c7",
                    width=max(1, int(scale * 0.12)),
                )
        for p in np.argsort(v[:, 2]):
            x, y = screen[p]
            r = max(3, scale * min(0.48, 0.15 + 0.27 * covalent_radii[zs[p]]))
            pen.ellipse(
                (x - r, y - r, x + r, y + r),
                fill=colors[p],
                outline=teal if p in (a, b) else dark,
                width=2,
            )
            if r > 14:
                pen.text(
                    (x, y),
                    atoms[p],
                    anchor="mm",
                    fill=dark if sum(colors[p]) > 380 else "white",
                    font=text,
                )
        pen.ellipse((xs[i] - 6, ys[i] - 6, xs[i] + 6, ys[i] + 6), fill="#e1612e")
        pen.text(
            (500, 429), f"{values[i]:.4f} Å    ·    {rows[i]['time_fs']:g} fs", fill=dark, font=bold
        )
        frames.append(image.convert("P", palette=Image.Palette.ADAPTIVE))
    stream = io.BytesIO()
    frames[0].save(
        stream,
        "GIF",
        save_all=True,
        append_images=frames[1:],
        duration=max(1, round(100 / rate)) * 10,
        loop=0,
    )
    return stream.getvalue(), indices


def save(folder: str, report: Row, window: int, rate: int) -> Row:
    """Save the selected movie and separate XYZ files so windows never look consecutive."""
    if not _LOCK.acquire(blocking=False):
        raise ConfigError("Another trajectory movie is being rendered.")
    try:
        movie, indices = _gif(report, window, rate)
        metadata = {**report, "movie": {"window": window, "requested_fps": rate, "frames": indices}}
        atoms = report["source"]["spec"]["symbols"]
        table = io.StringIO()
        header = [
            "window",
            "step",
            "time_fs",
            "distance_A",
            "rmsd_A",
            "radius_A",
            "cluster",
            "potential_eV",
            "kinetic_eV",
            "bias_eV",
            "total_eV",
            "temperature_K",
        ]
        writer = csv.writer(table)
        writer.writerow(header)
        files = {"gif": movie}
        for i in range(len(report["data"]["windows"])):
            frames = []
            for row in report["data"]["rows"]:
                if row["window"] != i:
                    continue
                frames.extend([str(len(atoms)), f"Window {i + 1} | {row['time_fs']} fs"])
                frames.extend(
                    " ".join([s, *map(str, p)])
                    for s, p in zip(atoms, row["positions"], strict=True)
                )
                writer.writerow(
                    [
                        i + 1,
                        row["step"],
                        row["time_fs"],
                        row["distance"],
                        row["rmsd"],
                        row["radius"],
                        row["cluster"] + 1,
                        *(
                            row.get(k)
                            for k in ("potential", "kinetic", "bias", "total", "temperature")
                        ),
                    ]
                )
            files[f"window-{i + 1}.xyz"] = ("\n".join(frames) + "\n").encode()
        files["csv"] = table.getvalue().encode()
        return visuals.save_capture(folder, "trajectory", metadata, files)
    finally:
        _LOCK.release()
