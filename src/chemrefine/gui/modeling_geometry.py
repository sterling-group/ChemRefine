"""Periodic geometry, nonbonded contact checks and reproducible finite solvent clusters."""

from __future__ import annotations

import io
import math
import re
import warnings
from typing import Annotated, Any, Literal, Self, cast

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers, covalent_radii, vdw_radii
from ase.geometry import find_mic, minkowski_reduce
from ase.io.cif import parse_cif_ase, write_cif
from ase.spacegroup.spacegroup import SpacegroupError, parse_sitesym
from pydantic import Field, model_validator

from chemrefine.errors import ConfigError
from chemrefine.gui import sketch
from chemrefine.remote_wire import Record

_Length = Annotated[float, Field(ge=-1000, le=1000, allow_inf_nan=False)]
_Vector = tuple[_Length, _Length, _Length]
Cell = tuple[_Vector, _Vector, _Vector]
Row = dict[str, Any]
_Count = Annotated[int, Field(ge=1, le=6)]


class Structure(Record):
    """A builder graph with optional periodic lattice vectors in rows, in angstrom."""

    graph: sketch.Graph
    cell: Cell | None = None

    @model_validator(mode="after")
    def _geometry(self) -> Self:
        """Keep minimum-image calculations bounded and avoid silently losing chemistry."""
        if self.cell is not None:
            _check_cell(self.cell)
            if self.graph.connectivity != "none":
                raise ValueError("Periodic structures are unbonded site lists.")
        return self

    def molecule(self) -> sketch.Graph:
        """Restrict molecular transformations in the modeling routes to finite systems."""
        if self.cell is not None:
            raise ConfigError("This operation is only defined for isolated molecules.")
        return self.graph


class _Crystal(Record):
    """A single CIF data block with a bounded integer supercell multiplier."""

    text: str = Field(min_length=1, max_length=512 * 1024)
    repeat: tuple[_Count, _Count, _Count] = (1, 1, 1)


def _check_cell(cell: Any) -> None:
    """Refuse nearly singular cells before symmetry expansion or lattice reduction."""
    array = np.array(cell, dtype=float)
    if (
        not np.isfinite(array).all()
        or np.linalg.det(array) <= 0
        or np.linalg.svd(array, compute_uv=False)[-1] < 0.5
        or np.max(np.abs(array)) > 1000
    ):
        raise ConfigError("Supply a right-handed 3D cell with independent lattice vectors.")


def read_crystal(raw: bytes) -> tuple[Structure, str]:
    """Expand a full-occupancy structure using the CIF operators or tabulated space group."""
    request = _Crystal.model_validate_json(raw)
    text = request.text
    if text.startswith("#\\#CIF_2.0") or max(map(len, text.splitlines()), default=0) > 4096:
        raise ConfigError("Use a CIF 1.x file with lines under 4097 characters.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            (block,) = parse_cif_ase(io.StringIO(text))
            cell = block.get_cell()
            _check_cell(cell)
            symbols = block.get_symbols()
            if not 1 <= len(symbols) <= 256:
                raise ConfigError("Use a single structure with at most 256 expanded sites.")
            if any(float(n) != 1.0 for n in block.get("_atom_site_occupancy", [])):
                raise ConfigError("Resolve partial occupancies before importing a structure.")
            if any(str(v) not in (".", "0") for v in block.get("_atom_site_disorder_group", [])):
                raise ConfigError("Resolve site disorder before importing a structure.")
            atoms = block.get_unsymmetrized_structure()
            if atoms.has("masses"):
                raise ConfigError("Use standard element labels without isotope substitutions.")
            operators = block.get("_space_group_symop_operation_xyz") or block.get(
                "_symmetry_equiv_pos_as_xyz"
            )
            if operators:
                if isinstance(operators, str):
                    operators = [operators]
                if len(operators) > 192 or any(
                    op.count(",") != 2 or not re.fullmatch(r"[xyzXYZ0-9+., /-]{5,80}", op)
                    for op in operators
                ):
                    raise ValueError
                rotations, translations = parse_sitesym(operators)
                if not any(
                    np.array_equal(r, np.eye(3)) and np.allclose(t, np.rint(t))
                    for r, t in zip(rotations, translations, strict=True)
                ):
                    raise ConfigError("The CIF symmetry list omits the identity operation.")
                note = f"{len(operators)} listed operations"
            else:
                warnings.filterwarnings("ignore", message="crystal system .*is not interpreted.*")
                group = block.get_spacegroup(subtrans_included=True)
                rotations, translations = zip(*group.get_symop(), strict=True)
                note = "P1 (assumed if unspecified)" if group.no == 1 else f"Space group {group.no}"
            frac = atoms.get_scaled_positions(wrap=False)
            if not np.isfinite(frac).all() or np.max(np.abs(frac)) > 1e5:
                raise ValueError
            sites = _expand(frac, rotations, translations, cell, math.prod(request.repeat))
            expanded = Atoms(
                [symbols[k] for _, k in sites],
                cell=cell,
                scaled_positions=[p for p, _ in sites],
                pbc=True,
            ).repeat(request.repeat)
            structure = Structure(
                graph=sketch.Graph(
                    symbols=expanded.get_chemical_symbols(),
                    positions=[tuple(row) for row in expanded.positions.tolist()],
                    bonds=[],
                    connectivity="none",
                ),
                cell=cast(Cell, tuple(map(tuple, expanded.cell.tolist()))),
            )
    except (
        UserWarning,
        SpacegroupError,
        ArithmeticError,
        LookupError,
        AssertionError,
        TypeError,
        ValueError,
        RuntimeError,
        AttributeError,
        StopIteration,
    ) as exc:
        raise ConfigError(
            "Check CIF 1.x syntax, cell parameters, site symbols, coordinates and symmetry."
        ) from exc
    return structure, f"{note} · {len(expanded)} sites · site charges and bonds omitted."


def _expand(
    frac: Any, rotations: Any, translations: Any, cell: Any, repeat: int
) -> list[tuple[Any, int]]:
    """Check operator isometries and bound the expanded orbit before any repetition."""
    metric = np.asarray(cell) @ np.asarray(cell).T
    sites: list[tuple[Any, int]] = []
    if not np.isfinite(translations).all():
        raise ValueError
    for rot, shift in zip(rotations, translations, strict=True):
        if not np.allclose(rot.T @ metric @ rot, metric, atol=0.005, rtol=1e-4):
            raise ConfigError("A symmetry operation is inconsistent with the cell metric.")
        for k, p in enumerate((frac @ rot.T + shift) % 1.0):
            p[np.abs(p - 1) < 1e-10] = 0
            if sites:
                diffs = p - np.asarray([point for point, _ in sites])
                hits = np.flatnonzero(np.max(np.abs(diffs - diffs.round()), axis=1) < 1e-5)
                if len(hits):
                    if sites[hits[0]][1] != k:
                        raise ConfigError("Supply distinct, symmetry-inequivalent sites.")
                    continue
            sites.append((p, k))
            if len(sites) * repeat > 256:
                raise ConfigError("The selected supercell exceeds 256 sites. Reduce the repeats.")
    return sites


def crystal_cif(s: Structure) -> bytes:
    """Serialize the expanded sites in P1 without imposing the original symmetry."""
    if not s.cell:
        raise ConfigError("Import a crystal before exporting a periodic structure.")
    out = io.BytesIO()
    atoms = Atoms(s.graph.symbols, positions=s.graph.positions, cell=s.cell, pbc=True)
    write_cif(out, atoms)
    return out.getvalue()


def _vdw(symbol: str) -> float:
    """Use tabulated van der Waals radii with a documented fallback for missing values."""
    z = atomic_numbers[symbol]
    if z < len(vdw_radii) and math.isfinite(vdw_radii[z]):
        return float(vdw_radii[z])
    return max(1.5, 1.4 * float(covalent_radii[z]))


def contacts(s: Structure) -> Row:
    """Return severe overlaps and the nearest nonbonded conflicts, including cell images."""
    g = s.graph
    n = len(g.symbols)
    adjacent = np.zeros((n, n), dtype=bool)
    for i, j, _ in g.bonds:
        adjacent[i, j] = adjacent[j, i] = True
    for i, j in g.dative or []:
        adjacent[i, j] = adjacent[j, i] = True
    for face in g.haptic or []:
        adjacent[face.metal, face.atoms] = adjacent[face.atoms, face.metal] = True
    near = adjacent | (adjacent @ adjacent)
    a, b = np.triu_indices(n, k=0 if s.cell else 1)
    pos = np.asarray(g.positions)
    delta = pos[a] - pos[b]
    radii = np.asarray([_vdw(symbol) for symbol in g.symbols])
    distance = np.linalg.norm(delta, axis=1)
    if s.cell:
        _, distance = find_mic(delta, s.cell)
        reduced, _ = minkowski_reduce(s.cell)
        distance[a == b] = np.min(np.linalg.norm(reduced, axis=1))
    limits = np.where(near[a, b], 0.32, 0.7 * (radii[a] + radii[b]))
    conflicts = np.flatnonzero(distance < limits)
    ranks = conflicts[np.argsort((distance / limits)[conflicts])]
    return {
        "count": len(ranks),
        "pairs": [
            {
                "ids": [int(a[k]), int(b[k])],
                "distance": float(distance[k]),
                "limit": float(limits[k]),
            }
            for k in ranks[:20]
        ],
    }


class Solvent(Structure):
    """Add an explicit finite shell without modifying existing coordinates or bonding."""

    solvent: Literal["water", "acetonitrile"]
    count: int = Field(ge=1, le=64)
    seed: int = Field(ge=0, le=2147483647)
    thickness: float = Field(ge=1, le=15, allow_inf_nan=False)


def solvate(req: Solvent) -> sketch.Graph:
    """Pack rigid molecules near the solute with seeded orientations and overlap rejection."""
    g = req.molecule()
    if g.connectivity != "explicit":
        raise ConfigError("Review the solute connectivity before adding solvent molecules.")
    if req.solvent == "water":
        symbols = ["O", "H", "H"]
        half = math.radians(104.52 / 2)
        x, y = 0.9572 * math.cos(half), 0.9572 * math.sin(half)
        shape = np.array([[0, 0, 0], [x, y, 0], [x, -y, 0]])
        edges = [(0, 1, 1.0), (0, 2, 1.0)]
    else:
        symbols = ["C", "C", "N", "H", "H", "H"]
        ring = np.arange(3) * (2 * math.pi / 3)
        shape = np.array(
            [
                [0, 0, 0],
                [1.46, 0, 0],
                [2.62, 0, 0],
                *[[-0.363, 1.027 * math.cos(a), 1.027 * math.sin(a)] for a in ring],
            ]
        )
        edges = [(0, 1, 1.0), (1, 2, 3.0), (0, 3, 1.0), (0, 4, 1.0), (0, 5, 1.0)]
    extra = req.count * len(symbols)
    n = len(g.symbols)
    if n + extra > 256:
        raise ConfigError("The requested shell would exceed 256 atoms.")
    rng = np.random.default_rng(req.seed)
    positions = np.array(g.positions)
    radii = np.asarray([_vdw(s) for s in g.symbols + symbols * req.count])
    bonds = g.bonds.copy()
    for _ in range(req.count):
        start = len(positions)
        cutoff = 0.80 * (radii[:start, None] + radii[None, start : start + len(symbols)])
        for _trial in range(400):
            i = int(rng.integers(n))
            axis = rng.normal(size=3)
            origin = positions[i] + axis / np.linalg.norm(axis) * (
                cutoff[i, 0] + rng.random() * req.thickness
            )
            rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            rotation *= rng.choice([-1, 1], size=(3, 1))
            sample = origin + shape @ rotation
            if np.all(np.linalg.norm(sample - positions[:, None], axis=2) >= cutoff):
                positions = np.vstack([positions, sample])
                bonds.extend((start + i, start + j, order) for i, j, order in edges)
                break
        else:
            raise ConfigError(
                "No collision-free placement found. Widen the shell or reduce the count."
            )
    result = sketch.Graph(
        symbols=g.symbols + symbols * req.count,
        positions=[tuple(row) for row in positions.tolist()],
        charges=(g.charges or [0] * n) + [0] * extra,
        isotopes=(g.isotopes or [0] * n) + [0] * extra,
        bonds=bonds,
        dative=g.dative,
        haptic=g.haptic,
        multiplicity=g.multiplicity,
    )
    if g.hints:
        hints = sketch.portable(g).hints
        if not hints:
            raise ConfigError("Reinspect atom annotations before placing solvent.")
        result = sketch.reseal(result, hints.attributes + [(True, 0, 0, 0)] * extra)
    return result
