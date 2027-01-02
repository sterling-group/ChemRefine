"""Explicitly enumerated catalyst hypotheses, local measurements and reproducible export."""

from __future__ import annotations

import csv
import hmac
import io as streams
import math
import threading
from itertools import permutations, product
from typing import Annotated, Any, Literal

import numpy as np
from ase.data import atomic_numbers, covalent_radii
from flask import Blueprint, request
from pydantic import Field

from chemrefine import io
from chemrefine import remote_wire as wire
from chemrefine.catalog_models import canonical
from chemrefine.errors import ConfigError
from chemrefine.gui import coordination as co
from chemrefine.gui import ligands, screening_metrics, sketch, visuals
from chemrefine.gui.coordination_fit import fit_ligand
from chemrefine.gui.reaction_plot import figure_bytes, plot_style
from chemrefine.scientific.inputs import check_electrons

routes = Blueprint("screening", __name__, url_prefix="/api/screening")
Row = dict[str, Any]
_LOCK = threading.Lock()
_Group = Literal["keep", "F", "Cl", "Br", "Me", "CF3", "CN"]
_Site = Annotated[int, Field(ge=0, lt=8)]
_Mult = Annotated[int, Field(ge=1, le=21)]
_Code = Annotated[str, Field(min_length=1, max_length=20, pattern=r"^[A-Za-z0-9]+$")]


class Plan(wire.Record):
    """A batch of bounded, reproducible edits relative to one committed graph."""

    graph: sketch.Graph
    layout: co.Layout
    metals: list[_Code] = Field(default_factory=list, max_length=6)
    oxidation: int | None = Field(default=None, ge=-4, le=8)
    site: _Site | None = None
    ligands: list[_Code] = Field(default_factory=lambda: ["keep"], min_length=1, max_length=6)
    hydrogen: int | None = Field(default=None, ge=0, lt=256)
    groups: list[_Group] = Field(default=["keep"], min_length=1, max_length=7)
    spins: list[_Mult] = Field(default_factory=list, max_length=6)
    axis: _Site = 0
    mask: _Site | None = None
    radius: float = Field(default=3.5, ge=2, le=6, allow_inf_nan=False)
    scale: float = Field(default=1.0, ge=0.75, le=1.25, allow_inf_nan=False)
    include_h: bool = True
    pi_ratio: float = Field(default=0.0, ge=-0.5, le=0.5, allow_inf_nan=False)
    grid: Literal[48, 80, 120] = 80


class _Save(wire.Record):
    """The client cannot supply numerical results, destination filenames or coordinates alone."""

    plan: Plan
    approval: wire.Digest
    selected: int = Field(ge=0, lt=48)
    confirm: Literal[True]
    folder: str = Field(min_length=1, max_length=4096)


def _radius(el: str) -> float:
    """Use the same covalent-radius starting distances as Catalyst."""
    return float(covalent_radii[atomic_numbers[el]])


def _metal(plan: Plan, symbol: str) -> sketch.Graph:
    """Change only one metal and its assigned formal charge; do not move the host."""
    g = plan.graph
    i = co.metals(g)[plan.layout.focus]
    fields = g.model_dump(exclude={"hints"})
    fields["multiplicity"] = None
    fields["charges"] = (g.charges or [0] * len(g.symbols)).copy()
    attrs = co.attributes(g)
    if symbol != g.symbols[i]:
        if (g.isotopes or [0] * len(g.symbols))[i]:
            raise ConfigError("Do not substitute an isotope-labelled metal.")
        fields["symbols"][i] = symbol
        attrs[i] = (True, 0, 0, attrs[i][3])
    if plan.oxidation is not None:
        fields["charges"][i] = plan.oxidation
    return sketch.reseal(sketch.Graph.model_validate(fields), attrs)


def _fit_exchange(
    graph: sketch.Graph, layout: co.Layout, site: int, ligand: Row, poses: list[sketch.Graph]
) -> tuple[sketch.Graph, co.Layout, Row]:
    """Fit the replacement on the freed rays, retaining all other ligand coordinates."""
    group = next(g for g in co.analysis(graph, layout)["groups"] if site in g["sites"])
    base, frame, _ = co.drop(graph, layout, set(group["atoms"]))
    m = co.metals(base)[frame.focus]
    donors = ligand["donors"]
    targets = [_radius(base.symbols[m]) + _radius(poses[0].symbols[i]) for i in donors]
    best = None
    for model, order in product(poses, permutations(group["sites"])):
        fit = fit_ligand(base, m, model, donors, [frame.vectors[j] for j in order], targets)
        if best is None or (fit["clashes"], fit["score"]) < (best[2]["clashes"], best[2]["score"]):
            best = (model, order, fit)
    if best is None:
        raise ConfigError("No fit for the replacement ligand.")
    model, order, fit = best
    links = [(frame.focus, s, [atom]) for s, atom in zip(order, donors, strict=True)]
    candidate, updated = co.append_ligand(
        base, frame, model, fit["positions"], ligand["name"], links
    )
    return (
        candidate,
        updated,
        {"rmsd": fit["rmsd"], "clashes": fit["clashes"], "sites": list(order), "targets": targets},
    )


def _carbon(graph: sketch.Graph, idx: int) -> int:
    """Permit a hydrogen with exactly one C-H bond, no isotopic marker and no ligation."""
    if (
        idx >= len(graph.symbols)
        or graph.symbols[idx] != "H"
        or (graph.isotopes and graph.isotopes[idx])
        or (graph.charges and graph.charges[idx])
    ):
        raise ConfigError("Select an ordinary, neutral hydrogen on carbon.")
    neighbors = [(a + b - idx, o) for a, b, o in graph.bonds if idx in (a, b)]
    if (
        len(neighbors) != 1
        or neighbors[0][1] != 1
        or graph.symbols[neighbors[0][0]] != "C"
        or any(idx == d for d, _ in graph.dative or [])
    ):
        raise ConfigError("Only a terminal C-H bond can be functionalized.")
    return neighbors[0][0]


def _substitute(graph: sketch.Graph, idx: int, choice: str) -> sketch.Graph:
    """Replace H along its C-H ray. Place methyl caps at 109.47° with a clearance search."""
    carbon = _carbon(graph, idx)
    attrs = co.attributes(graph)
    if attrs[idx][3]:
        raise ConfigError("Do not substitute a mapped hydrogen.")
    xyz = np.array(graph.positions)
    axis = xyz[idx] - xyz[carbon]
    if np.linalg.norm(axis) < 0.32:
        raise ConfigError("The C-H direction is undefined.")
    axis /= np.linalg.norm(axis)
    root = choice if choice in ("F", "Cl", "Br") else "C"
    xyz[idx] = xyz[carbon] + axis * (_radius("C") + _radius(root))
    symbols = graph.symbols.copy()
    symbols[idx] = root
    bonds = graph.bonds.copy()
    attrs[idx] = (True, 0, 0, 0)
    if choice == "CN":
        symbols.append("N")
        bonds.append((idx, len(xyz), 3))
        xyz = np.vstack([xyz, xyz[idx] + axis * 1.16])
    elif choice in ("Me", "CF3"):
        side = "H" if choice == "Me" else "F"
        x = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
        x /= np.linalg.norm(x)
        y = np.cross(axis, x)
        t = (np.arange(0, 120, 5)[:, None] + np.array([0, 120, 240]))[:, :, None] * math.pi / 180
        dirs = (axis + math.sqrt(8) * (np.cos(t) * x + np.sin(t) * y)) / 3
        poses = xyz[idx] + (_radius("C") + _radius(side)) * dirs
        rest = [i for i in range(len(xyz)) if i not in (carbon, idx)]
        if rest:
            from scipy.spatial.distance import cdist

            gaps = cdist(poses.reshape(-1, 3), xyz[rest]).reshape(len(poses), 3, -1)
            selected = int(np.argmax(gaps.min(axis=(1, 2))))
        else:
            selected = 0
        symbols.extend([side] * 3)
        bonds.extend((idx, len(xyz) + i, 1.0) for i in range(3))
        xyz = np.vstack([xyz, poses[selected]])
    n = len(symbols) - len(graph.symbols)
    if len(symbols) > 256:
        raise ConfigError("The substituted structure exceeds 256 atoms.")
    fields = graph.model_dump(exclude={"hints"})
    fields.update(
        symbols=symbols,
        positions=[tuple(x) for x in xyz.tolist()],
        bonds=bonds,
        charges=(graph.charges or [0] * len(graph.symbols)) + [0] * n,
        isotopes=(graph.isotopes or [0] * len(graph.symbols)) + [0] * n,
    )
    return sketch.reseal(sketch.Graph.model_validate(fields), attrs + [(True, 0, 0, 0)] * n)


def _short_contacts(graph: sketch.Graph, info: Row) -> Row:
    """Flag close nonbonded pairs between distinct components, ignoring coordinated edges."""
    from rdkit import Chem
    from scipy.spatial.distance import pdist

    xyz = np.array(graph.positions)
    keys = np.arange(len(xyz))
    for group in info["components"]:
        keys[group["atoms"]] = group["atoms"][0]
    # Leave intraligand contact validation to the builder; include inter-ligand clashes.
    i, j = np.triu_indices(len(keys), 1)
    mask = keys[i] != keys[j]
    linked = {tuple(sorted((a, b))) for a, b, _ in graph.bonds}
    linked.update(tuple(sorted(edge)) for edge in graph.dative or [])
    linked.update(tuple(sorted((a, f.metal))) for f in graph.haptic or [] for a in f.atoms)
    for k, (a, b) in enumerate(zip(i, j, strict=True)):
        if (int(a), int(b)) in linked:
            mask[k] = False
    table = Chem.GetPeriodicTable()
    r = np.array([table.GetRvdw(atomic_numbers[s]) for s in graph.symbols])
    distances = pdist(xyz)
    fraction = (distances / (r[i] + r[j]))[mask]
    return {
        "count": int(np.count_nonzero(fraction < 0.65)),
        "minimum": float(fraction.min()) if fraction.size else None,
    }


def _options(p: Plan, info: Row) -> dict[str, Row]:
    """Restrict potentially combinatorial requests before conformer generation."""
    if p.axis >= len(p.layout.vectors):
        raise ConfigError("Choose a viewing axis on the focused metal.")
    if p.mask is not None and not any(p.mask in g["sites"] for g in info["groups"]):
        raise ConfigError("Choose an occupied site for the steric map.")
    for seq in (p.metals, p.ligands, p.spins, p.groups):
        if len(seq) != len(set(seq)):
            raise ConfigError("Remove duplicate values from the screening choices.")
    n = max(len(p.metals), 1) * len(p.ligands) * len(p.groups)
    if n > 12 or n * max(1, len(p.spins)) > 48:
        raise ConfigError("Limit the screen to 12 structures and 48 electronic hypotheses.")
    if any(not sketch.is_metal(m) for m in p.metals):
        raise ConfigError("Choose transition metals from the Catalyst library.")
    if p.hydrogen is not None:
        _carbon(p.graph, p.hydrogen)
    if p.groups != ["keep"] and p.hydrogen is None:
        raise ConfigError("Choose the carbon-bound hydrogen to replace.")
    if p.ligands == ["keep"]:
        return {}
    target = next((g for g in info["groups"] if p.site in g["sites"]), None)
    if (
        not target
        or len(target["nuclei"]) != 1
        or len(target["sites"]) > 2
        or any(c["kind"] != "sigma" for c in target["bindings"])
    ):
        raise ConfigError("Replace only a terminal one- or two-donor ligand.")
    if p.hydrogen in target["atoms"] and p.groups != ["keep"]:
        raise ConfigError("Select a C-H on a ligand you will keep.")
    choices = {r["id"]: r for r in ligands.library() if r["denticity"] == len(target["sites"])}
    if any(k != "keep" and k not in choices for k in p.ligands):
        raise ConfigError("Choose listed replacements of the same denticity.")
    return choices


def _analyze(p: Plan, graph: sketch.Graph, layout: co.Layout, fit: Row | None) -> Row:
    """Compute geometry descriptors once per structure, independent of trial spin."""
    report = sketch.report(graph, [])
    if not report["approval"] or report["implicit_h"]:
        raise ConfigError("The pose has an overlap, invalid valence or missing hydrogen positions.")
    info = co.analysis(graph, layout)
    values = screening_metrics.measurements(
        graph, layout, p.axis, p.mask, p.radius, p.scale, p.include_h, p.pi_ratio, p.grid
    )
    contacts = _short_contacts(graph, info)
    notices = values["warnings"]
    if graph.symbols[info["center"]] != p.graph.symbols[co.metals(p.graph)[p.layout.focus]]:
        notices.append("Metal changed at fixed retained coordinates. Reoptimize the structure.")
    if fit and (fit["clashes"] or fit["rmsd"] > 0.35):
        notices.append("Review the replacement fit and contact distances before optimization.")
    if contacts["count"]:
        notices.append("Short contacts between fragments. Inspect the structure carefully.")
    return {
        "formula": report["formula"],
        "graph": report["graph"],
        "layout": layout.model_dump(),
        "values": values,
        "fit": fit,
        "contacts": contacts,
    }


def preview(p: Plan) -> Row:
    """Enumerate a full product, retaining failed combinations as explicit diagnostic rows."""
    info = co.analysis(p.graph, p.layout)
    co.attributes(p.graph)
    options = _options(p, info)
    models: list[Row] = []
    rows: list[Row] = []
    poses = {}
    spins: list[int | None] = list(p.spins) or [p.graph.multiplicity]
    for metal, group, ligand in product(p.metals or [info["metal"]], p.groups, p.ligands):
        key = {"metal": metal, "substitution": group, "ligand": ligand}
        try:
            g = _metal(p, metal)
            layout = p.layout
            if group != "keep" and p.hydrogen is not None:
                g = _substitute(g, p.hydrogen, group)
            fit = None
            if ligand != "keep" and p.site is not None:
                if ligand not in poses:
                    poses[ligand] = ligands.prepare(ligand)
                g, layout, fit = _fit_exchange(g, layout, p.site, options[ligand], poses[ligand])
            model = _analyze(p, g, layout, fit)
        except ConfigError as exc:
            for mult in spins:
                rows.append({**key, "spin": mult, "model": None, "error": str(exc)})
            continue
        idx = len(models)
        models.append(model)
        for spin in spins:
            state: Row = {**key, "spin": spin, "model": idx, "error": "", "populations": []}
            if spin is not None:
                try:
                    check_electrons(tuple(g.symbols), sum(g.charges or []), spin)
                except ValueError:
                    state["error"] = "Charge and multiplicity fail the electron-parity check."
            if not state["error"] and model["values"]["field"]:
                state["populations"] = screening_metrics.populations(
                    model["values"]["ledger"]["d"], spin
                )
            rows.append(state)
    result = {"models": models, "rows": rows}
    return {**result, "approval": sketch.sign("screen-v1", [p.model_dump(), result])}


def _plot(values: Row, p: Plan) -> dict[str, bytes]:
    """Render a vector steric map with numerical orientation and explicit units."""
    from matplotlib.figure import Figure

    steric = values["steric"]
    with plot_style():
        fig = Figure(figsize=(5.8, 5.3))
        action = fig.add_axes((0.14, 0.19, 0.65, 0.71))
        r = p.radius
        m = np.asarray(steric["map"], dtype=float)
        edges = np.linspace(-r, r, p.grid + 1)
        # Use vector cells in SVG/PDF. The color ramp is shared by every candidate.
        levels = action.pcolormesh(
            edges,
            edges,
            m,
            cmap="viridis",
            vmin=0,
            vmax=100,
            shading="flat",
            edgecolors="face",
            linewidth=0.05,
        )
        action.set(aspect="equal", xlabel="Local x (Å)", ylabel="Local y (Å)")
        action.axhline(0, color="white", linewidth=0.8)
        action.axvline(0, color="white", linewidth=0.8)
        for label, number in steric["quadrants"].items():
            action.text(
                0.95 * r * (1 if label[1] == "E" else -1),
                0.92 * r * (1 if label[0] == "N" else -1),
                f"{label}\n{number:.1f}%",
                ha="right" if label[1] == "E" else "left",
                va="top" if label[0] == "N" else "bottom",
                color="#153c50",
                fontsize=7,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.92},
            )
        fig.colorbar(
            levels, cax=fig.add_axes((0.83, 0.22, 0.025, 0.64)), label="Occupied chord (%)"
        )
        fig.text(
            0.13,
            0.94,
            f"{values['metal']}{values['center'] + 1}  ·  buried volume {steric['percent']:.2f}%",
            weight="bold",
            size=13,
        )
        region = "bound ligands" if p.mask is None else "ligand at " + "ABCDEFGH"[p.mask]
        fig.text(
            0.13,
            0.065,
            f"R = {r:g} Å · RDKit vdW x {p.scale:g}"
            f" · {region} · {'with H' if p.include_h else 'without H'}",
        )
        fig.text(
            0.13,
            0.035,
            f"View from +z toward metal · +z along site {'ABCDEFGH'[p.axis]}"
            f" · grid {p.grid} x {p.grid}",
        )
        return {fmt: figure_bytes(fig, fmt) for fmt in ("svg", "pdf", "png")}


def _field_panel(values: Row, chosen: Row) -> dict[str, bytes]:
    """Export rank-separated levels, preserving even near-degenerate model splittings."""
    if not values["field"]:
        return {}
    from matplotlib.figure import Figure

    field = values["field"]
    levels = field["levels"]
    pop = chosen["populations"]
    table = streams.StringIO(newline="")
    writer = csv.writer(table)
    labels = list(levels[0]["mix"])
    writer.writerow(
        [
            "level",
            "relative_e_sigma",
            "degeneracy",
            "electrons_if_d_only",
            *["mean_fraction_" + label for label in labels],
        ]
    )
    lo, hi = levels[0]["energy"], levels[-1]["energy"]
    # Keep distinct x slots even when level separations are smaller than line width.
    span = max(0.5, hi - lo)
    with plot_style():
        fig = Figure(figsize=(6.2, 4.3))
        ax = fig.add_axes((0.15, 0.27, 0.79, 0.54))
        ax.set(
            xlim=(0.4, 5.6),
            ylim=(lo - 0.16 * span, hi + 0.21 * span),
            xticks=range(1, 6),
            ylabel="Relative level / e\u03c3",
            xlabel="Model orbital rank",
        )
        ax.spines[["top", "right"]].set_visible(False)
        ax.axhline(0, ls="--", lw=0.8, color="#7894a8", zorder=0)
        first = 0
        for k, level in enumerate(levels, 1):
            energy = level["energy"]
            count = level["count"]
            writer.writerow(
                [
                    k,
                    energy,
                    count,
                    sum(pop[first : first + count]) if pop else None,
                    *[level["mix"][name] for name in labels],
                ]
            )
            for idx in range(first, first + count):
                x = idx + 1
                ax.plot([x - 0.35, x + 0.35], [energy, energy], color="#097672", lw=2.1)
                if pop:
                    ax.text(
                        x,
                        energy + 0.02 * span,
                        ("", "↑", "↑↓")[pop[idx]],
                        ha="center",
                        va="bottom",
                        fontsize=12,
                        color="#17334b",
                    )
                ax.text(
                    x,
                    energy - 0.028 * span,
                    f"{energy:.4f}",
                    ha="center",
                    va="top",
                    fontsize=8,
                    color="#17334b",
                )
            first += count
        fig.text(
            0.13,
            0.93,
            f"{values['metal']}{values['center'] + 1}  ·  angular overlap model",
            size=13,
            weight="bold",
        )
        fig.text(
            0.13,
            0.865,
            f"Equal donors   ·   eπ / e\u03c3 = {field['pi_ratio']:g}"
            f"   ·   barycenter at zero   ·   spread {field['span']:.4f} e\u03c3",
        )
        if pop:
            note = f"Illustrative d-only filling at multiplicity {chosen['spin']}."
        else:
            note = "No d-only filling assigned."
        fig.text(0.13, 0.105, note + " Equal energies indicate tied ranks.")
        fig.text(
            0.13,
            0.055,
            "Dimensionless model. No physical gap, spin ordering or ground state inferred.",
        )
        return {"field." + fmt: figure_bytes(fig, fmt) for fmt in ("svg", "pdf", "png")} | {
            "field.csv": table.getvalue().encode()
        }


def _export(req: _Save) -> Row:
    """Regenerate the complete table and only save results tied to the approved input."""
    data = preview(req.plan)
    if not hmac.compare_digest(req.approval, data["approval"]) or req.selected >= len(data["rows"]):
        raise ConfigError("The screen changed. Generate and review the current set again.")
    chosen = data["rows"][req.selected]
    if chosen["error"]:
        raise ConfigError("Choose a valid row for the map export.")
    model = data["models"][chosen["model"]]
    table = streams.StringIO(newline="")
    writer = csv.writer(table)
    writer.writerow(
        [
            "candidate",
            "metal",
            "ligand",
            "substitution",
            "multiplicity",
            "status",
            "oxidation",
            "charge",
            "d_count",
            "valence_e",
            "buried_percent",
            "NW",
            "NE",
            "SW",
            "SE",
            "grid_change_pp",
            "fit_rmsd_angstrom",
            "short_contacts",
            "angle_rms_deg",
        ]
    )
    for n, row in enumerate(data["rows"], 1):
        line = [n, row["metal"], row["ligand"], row["substitution"], row["spin"]]
        detail = [None] * 13
        if row["model"] is not None:
            sample = data["models"][row["model"]]
            values = sample["values"]
            book = values["ledger"]
            s = values["steric"]
            detail = [
                book["oxidation"],
                book["charge"],
                book["d"],
                book["count"],
                s["percent"],
                *[s["quadrants"][k] for k in ("NW", "NE", "SW", "SE")],
                s["change_pp"],
                (sample["fit"] or {}).get("rmsd"),
                sample["contacts"]["count"],
                values["angle_rms"],
            ]
        writer.writerow([*line, "invalid" if row["error"] else "hypothesis", *detail])
    graph = model["graph"]
    xyz = io.plain_xyz_text(
        list(zip(graph["symbols"], *zip(*graph["positions"], strict=True), strict=True)),
        comment=f"screen {req.selected + 1} charge={model['values']['ledger']['charge']}"
        f" multiplicity={chosen['spin'] or 'unspecified'}",
    )
    payload = _plot(model["values"], req.plan)
    payload.update(_field_panel(model["values"], chosen))
    payload.update(csv=table.getvalue().encode(), xyz=xyz.encode())
    grid = streams.StringIO(newline="")
    cells = csv.writer(grid)
    cells.writerow(["x_angstrom", "y_angstrom", "chord_percent"])
    s = model["values"]["steric"]
    r = req.plan.radius
    for i, line in enumerate(s["map"]):
        for j, v in enumerate(line):
            if v is not None:
                cells.writerow([(j + 0.5) * s["step"] - r, (i + 0.5) * s["step"] - r, v])
    payload["map.csv"] = grid.getvalue().encode()
    for model in data["models"]:
        model["graph"].pop("hints", None)
    return visuals.save_capture(
        req.folder,
        "screening",
        {
            "version": "chemrefine.screening/1",
            "index_base": 0,
            "selected": req.selected,
            "plan": req.plan.model_dump(exclude={"graph": {"hints"}}),
            "models": data["models"],
            "rows": data["rows"],
            "units": {
                "distances": "Å",
                "steric_volume": "Å^3",
                "angles": "degree",
                "field": "e_sigma",
                "percent": "%",
            },
            "notes": [
                "Geometry-only starting structures. No energy or activity prediction.",
                "Ionic model assumes closed-shell ligands and 2 electrons per atom donor.",
                "Field uses equal sigma and isotropic pi parameters on measured donor directions.",
            ],
        },
        payload,
    )


@routes.post("/preview")
@routes.post("/export")
def screen() -> Row:
    """Authenticated desktop analysis. No credential, model endpoint or execution path."""
    from rdkit import rdBase

    body = visuals.desktop_body(512 * 1024)
    try:
        with _LOCK, rdBase.BlockLogs():
            if request.path.endswith("/export"):
                if body.get("confirm") is not True:
                    raise ConfigError("Review and confirm the selected export.")
                return _export(_Save.model_validate_json(canonical(body)))
            return preview(Plan.model_validate_json(canonical(body)))
    except (ValueError, RuntimeError, TypeError, IndexError, OverflowError, np.linalg.LinAlgError):
        raise ConfigError(
            "Check the structure, choices and numerical ranges of this screen."
        ) from None
