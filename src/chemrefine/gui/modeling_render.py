"""CPU orthographic ray tracing of molecular geometry for figure and motion exports."""

from __future__ import annotations

import io
import itertools
import math
import threading
from typing import Annotated, Any, Literal

import numpy as np
from ase.data import atomic_numbers, covalent_radii
from ase.data.colors import jmol_colors
from pydantic import Field

from chemrefine.errors import ConfigError
from chemrefine.gui import modeling_geometry as geo
from chemrefine.gui import sketch, visuals

_LOCK = threading.Lock()
_Unit = Annotated[float, Field(ge=-1.001, le=1.001, allow_inf_nan=False)]
_Axis = tuple[_Unit, _Unit, _Unit]
_Atom = Annotated[int, Field(ge=0, lt=256)]
Row = dict[str, Any]


class _Capture(geo.Structure):
    """Reframe the full structure along an orthonormal desktop camera basis."""

    kind: Literal["png", "turntable", "torsion", "cif"]
    width: Literal[1024, 2048, 4096] = 2048
    camera: tuple[_Axis, _Axis, _Axis] = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    torsion: tuple[_Atom, _Atom, _Atom, _Atom] | None = None
    folder: str = Field(min_length=1, max_length=4096)
    confirm: Literal[True]


def _frames(req: _Capture) -> Any:
    """Provide rigid turntable or open-chain torsion frames at ten-degree increments."""
    camera = np.asarray(req.camera)
    if not np.allclose(camera @ camera.T, np.eye(3), atol=1e-6) or np.linalg.det(camera) < 0:
        raise ConfigError("Choose an orthonormal right-handed camera.")
    g = req.graph
    initial = np.asarray(g.positions)
    center = initial.mean(axis=0)
    view = (initial - center) @ camera.T
    if req.kind == "png":
        return view[None]
    frames = []
    if req.kind == "torsion":
        from rdkit.Chem import rdMolTransforms as transform

        req.molecule()
        ids = req.torsion
        if (
            not ids
            or max(ids) >= len(g.symbols)
            or len(set(ids)) != 4
            or g.connectivity != "explicit"
            or any(map(sketch.is_metal, g.symbols))
        ):
            raise ConfigError("Select a bonded, nonmetal torsion in order.")
        warnings: list[str] = []
        mol = sketch.build(g, warnings)
        if warnings or not sketch.valid(mol, warnings):
            raise ConfigError(warnings[-1])
        edges = [mol.GetBondBetweenAtoms(i, j) for i, j in itertools.pairwise(ids)]
        if not all(edges) or edges[1].GetBondTypeAsDouble() != 1 or edges[1].IsInRing():
            raise ConfigError("Choose a chain of four atoms with a non-ring single bond axis.")
        conf = mol.GetConformer()
        angle = transform.GetDihedralDeg(conf, *ids)
        if not math.isfinite(angle):
            raise ConfigError("Choose a defined torsion.")
        for step in range(0, 360, 10):
            transform.SetDihedralDeg(conf, *ids, angle + step)
            frames.append((conf.GetPositions() - center) @ camera.T)
    else:
        for angle in np.arange(36) * math.pi / 18:
            c, s = math.cos(angle), math.sin(angle)
            frames.append(view @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]]))
    return np.asarray(frames)


def _trace(frame: Any, g: sketch.Graph, width: int, scale: float) -> Any:
    """Intersect parallel rays with spheres and clipped cylinders in memory-bounded strips."""
    from PIL import Image

    h = 3 * width // 4
    pixels = np.full((h, width, 3), 255, dtype=np.uint8)
    depth = np.full((h, width), -np.inf, dtype=np.float32)
    positions = frame * np.array([scale, -scale, scale]) + [width / 2, h / 2, 0]
    budget = 7 * width * h

    def draw(a: Any, r: float, rgb: Any, end: Any = None) -> None:
        """Compute front roots and shade only visible intersections of one primitive."""
        nonlocal budget
        b = a if end is None else end
        left, top = np.maximum(0, np.floor(np.minimum(a, b)[:2] - r)).astype(int)
        right, bottom = np.minimum([width, h], np.ceil(np.maximum(a, b)[:2] + r)).astype(int)
        budget -= (right - left) * (bottom - top)
        if budget < 0:
            raise ConfigError(
                "This view has too many overlapping primitives. Reduce the structure."
            )
        v = b - a
        length = np.linalg.norm(v)
        if end is not None and length < 1e-5:
            return
        u, vv, w = v / max(length, 1e-5)
        divisor = 1 - w * w
        if divisor < 1e-8:
            return
        x = np.arange(left, right, dtype=np.float32)[None, :] + 0.5 - float(a[0])
        for start in range(top, bottom, 96):
            stop = min(bottom, start + 96)
            y = np.arange(start, stop, dtype=np.float32)[:, None] + 0.5 - float(a[1])
            dot = x * float(u) + y * float(vv)
            disc = dot * dot + float(divisor) * (r * r - x * x - y * y)
            z = (dot * float(w) + np.sqrt(np.maximum(disc, 0))) / float(divisor)
            along = dot + float(w) * z
            cut = np.s_[start:stop, left:right]
            surface = z + float(a[2])
            visible = (disc >= 0) & (surface > depth[cut])
            if end is not None:
                visible &= (along >= 0) & (along <= length)
            if not np.any(visible):
                continue
            depth[cut][visible] = surface[visible]
            nx, ny, nz = (
                (x - along * float(u)) / r,
                (y - along * float(vv)) / r,
                (z - along * float(w)) / r,
            )
            diffuse = np.maximum(0, -0.42 * nx - 0.55 * ny + 0.72 * nz)
            highlight = np.clip(-0.23 * nx - 0.30 * ny + 0.926 * nz, 0, 1) ** 36
            shade = (0.33 + 0.66 * diffuse + 0.09 * nz)[visible, None]
            pixels[cut][visible] = np.clip(shade * rgb + 90 * highlight[visible, None], 0, 255)

    for p, symbol in zip(positions, g.symbols, strict=True):
        z = atomic_numbers[symbol]
        color = 235 * jmol_colors[min(z, len(jmol_colors) - 1)]
        if symbol == "C":
            color = np.array([64, 78, 99])
        radius = 0.155 + 0.26 * min(1.5, float(covalent_radii[z]))
        draw(p, radius * scale, color)
    for i, j, order in g.bonds:
        a, b = positions[i], positions[j]
        direction = np.array([a[1] - b[1], b[0] - a[0], 0.0])
        direction /= max(np.linalg.norm(direction), 1e-5)
        count = int(order)
        for lane in range(count):
            offset = (lane - (count - 1) / 2) * 0.17 * scale * direction
            draw(
                a + offset,
                (0.106 if count == 1 else 0.057) * scale,
                np.array([151, 164, 177]),
                b + offset,
            )
    return Image.fromarray(pixels)


def _render(req: _Capture) -> bytes:
    """Auto-fit all actual frames at a common scale and encode a PNG or looping GIF."""
    from PIL import Image

    frames = _frames(req)
    if not np.isfinite(frames).all():
        raise ConfigError("The requested motion contains undefined coordinates.")
    if len(frames) > 1 and np.allclose(frames, frames[0], atol=1e-9, rtol=0):
        raise ConfigError("Choose a view and molecule that change during the rotation.")
    width = req.width if req.kind == "png" else 640
    extents = np.max(np.abs(frames[:, :, :2]), axis=(0, 1)) + 0.68
    scale = 0.48 * min(width / extents[0], 0.75 * width / extents[1])
    out = io.BytesIO()
    if req.kind == "png":
        # Supersample smaller figures without exceeding the 4096-pixel working width.
        factor = 2 if width <= 2048 else 1
        image = _trace(frames[0], req.graph, factor * width, factor * scale)
        if factor > 1:
            image = image.resize((width, 3 * width // 4), Image.Resampling.LANCZOS)
        image.save(out, "PNG", dpi=(600, 600))
    else:
        images = [
            _trace(frame, req.graph, width, scale).convert("P", palette=Image.Palette.ADAPTIVE)
            for frame in frames
        ]
        images[0].save(
            out,
            "GIF",
            save_all=True,
            append_images=images[1:],
            duration=80,
            loop=0,
            optimize=False,
            disposal=2,
        )
    return out.getvalue()


def export(raw: bytes) -> Row:
    """Save newly rendered files and geometry sidecars through the desktop capture boundary."""
    req = _Capture.model_validate_json(raw)
    meta = req.model_dump(exclude={"folder": True, "confirm": True, "graph": {"hints"}})
    if req.kind == "cif":
        payload = {"cif": geo.crystal_cif(req)}
    else:
        if not _LOCK.acquire(blocking=False):
            raise ConfigError("Wait for the active figure export to finish.")
        try:
            suffix = "png" if req.kind == "png" else "gif"
            payload = {suffix: _render(req)}
            if suffix == "gif":
                meta.update(width=640, frames=36, step_degrees=10, frame_ms=80)
            meta["representation"] = (
                "Orthographic spheres and covalent cylinders. Aromatic bonds use one cylinder. "
                "Cell edges and coordination guides omitted. Rigid motion is illustrative."
            )
        finally:
            _LOCK.release()
    return visuals.save_capture(req.folder, "modeling", meta, payload)


def motion(folder: str, result: Row) -> Row:
    """Render a validated IRC at a fixed camera scale with synchronized relative energy."""
    from pathlib import Path

    from matplotlib import get_data_path
    from PIL import Image, ImageDraw, ImageFont

    from chemrefine.catalog_models import canonical

    body = result["data"]
    if not body["validated"]:
        raise ConfigError("Complete the saddle and endpoint checks first.")
    spec = result["source"]["spec"]
    symbols = spec["symbols"]
    xyz = np.array([r["positions"] for r in body["rows"]])
    energies = np.array(result["relative"])
    count = len(xyz)
    peak = body["peak"]
    if not 0 < peak < count - 1 or len(energies) != count or count > 2048:
        raise ConfigError("Inspect the path and energy samples.")
    if not _LOCK.acquire(blocking=False):
        raise ConfigError("A molecular export is already running.")
    try:
        selected = sorted({*np.linspace(0, count - 1, min(95, count), dtype=int).tolist(), peak})
        # Pick a fixed molecular view with clear atom separation and visible displacement.
        points = xyz - xyz.mean(axis=1, keepdims=True)
        best = -1.0
        for angle in np.linspace(0.05, math.pi, 12):
            for pitch in np.linspace(-1.25, 1.25, 11):
                a, b = math.sin(angle), math.cos(angle)
                c, d = math.sin(pitch), math.cos(pitch)
                camera = np.array([[b, a, 0], [-d * a, d * b, c], [c * a, -c * b, d]])
                v = points[[0, peak, -1]] @ camera.T
                motion_size = float(np.linalg.norm(v[0, :, :2] - v[2, :, :2]))
                separation = min(
                    float(np.linalg.norm(frame[i, :2] - frame[j, :2]))
                    for frame in v
                    for i, j in itertools.combinations(range(len(symbols)), 2)
                )
                score = min(separation, 0.72) + 0.5 * motion_size
                if score > best:
                    best = score
                    view = points @ camera.T
        scale = float(184 / (np.max(np.abs(view[:, :, :2])) + 0.42))
        fontdir = Path(get_data_path()) / "fonts" / "ttf"

        def font(size: int, bold: bool = False) -> Any:
            """Use the same portable typefaces as the static report."""
            filename = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
            return ImageFont.truetype(str(fontdir / filename), size)

        main, muted, accent, marker = "#112e48", "#465f77", "#007970", "#b7450e"
        still = Image.new("RGB", (1152, 648), "white")
        draw = ImageDraw.Draw(still)
        draw.text(
            (46, 30),
            "CHEMREFINE     /     INTRINSIC REACTION COORDINATE",
            font=font(16, True),
            fill=accent,
        )
        draw.text(
            (44, 62), "Electronic energy along the reaction path", font=font(32, True), fill=main
        )
        draw.text(
            (46, 113),
            f"{spec['method']} / {spec['basis']}    ·    M = {spec['multiplicity']}"
            "    ·    Fixed view    ·    Distance guides",
            font=font(18),
            fill=muted,
        )
        draw.text((605, 190), "Relative energy   /   kJ mol⁻¹", font=font(19, True), fill=main)
        xs = np.linspace(672, 1094, count)
        lo, hi = min(0.0, float(energies.min())), float(energies.max())
        ys = 452 - 202 * (energies - lo) / max(hi - lo, 1e-12)
        for t in range(5):
            y = 452 - t * 50.5
            draw.line((660, y, 1100, y), fill="#d9e6eb", width=1)
            draw.text(
                (651, y), f"{lo + (hi - lo) * t / 4:z.1f}", fill=muted, font=font(15), anchor="rm"
            )
        draw.line(
            list(zip(xs.tolist(), ys.tolist(), strict=True)), fill=accent, width=4, joint="curve"
        )
        for i, label in ((0, "R"), (peak, "TS"), (count - 1, "P")):
            draw.text((xs[i], 480), label, font=font(15, True), fill=main, anchor="mm")
        draw.line((42, 574, 1110, 574), fill="#cadbe9", width=2)
        draw.text(
            (44, 596),
            "Sample order only. Playback speed has no physical time scale.",
            font=font(16),
            fill=muted,
        )
        frames = []
        label_font = font(22, True)
        numbers = [atomic_numbers[k] for k in symbols]
        for idx in selected:
            f = view[idx]
            edges = [
                (i, j, 1.0)
                for i, j in itertools.combinations(range(len(f)), 2)
                if 0.32
                < np.linalg.norm(f[i] - f[j])
                < (
                    0.8
                    if symbols[i] == symbols[j] == "H"
                    else 1.18 * (covalent_radii[numbers[i]] + covalent_radii[numbers[j]])
                )
            ]
            graph = sketch.Graph.model_validate_json(
                canonical(
                    {
                        "symbols": symbols,
                        "positions": f.tolist(),
                        "bonds": edges,
                        "connectivity": "inferred",
                    }
                )
            )
            frame = still.copy()
            frame.paste(_trace(f, graph, 576, scale), (0, 138))
            pen = ImageDraw.Draw(frame)
            x, y = float(xs[idx]), float(ys[idx])
            pen.ellipse((x - 10, y - 10, x + 10, y + 10), fill=marker, outline="white", width=3)
            pen.text((603, 523), f"ΔE   {energies[idx]:+z.3f} kJ/mol", font=label_font, fill=marker)
            pen.text((1100, 523), f"{idx + 1} / {count}", font=font(17), fill=muted, anchor="ra")
            pen.text((1100, 596), "Frame " + str(idx + 1), font=font(16), fill=muted, anchor="ra")
            frames.append(frame.convert("P", palette=Image.Palette.ADAPTIVE))
        out = io.BytesIO()
        frames[0].save(
            out,
            "GIF",
            save_all=True,
            append_images=frames[1:],
            loop=0,
            optimize=False,
            duration=[850 if k in (0, peak, count - 1) else 75 for k in selected],
            disposal=2,
        )
        path = []
        for idx, frame in enumerate(xyz):
            path.extend(
                [
                    str(len(frame)),
                    f"frame={idx + 1} energy_hartree={body['rows'][idx]['energy']} units=angstrom",
                ]
            )
            path.extend(
                s + " " + " ".join(str(v) for v in p) for s, p in zip(symbols, frame, strict=True)
            )
        meta = {
            "input": result["digest"],
            "model": spec,
            "frames": selected,
            "index_base": 0,
            "order": "IRC samples, no physical time",
            "energies_kj_mol": energies.tolist(),
        }
        return visuals.save_capture(
            folder,
            "trajectory",
            meta,
            {"gif": out.getvalue(), "xyz": ("\n".join(path) + "\n").encode()},
        )
    finally:
        _LOCK.release()
