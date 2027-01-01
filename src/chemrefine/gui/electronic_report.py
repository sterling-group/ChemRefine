"""Offline scientific exports for desktop electronic calculations."""

from __future__ import annotations

import csv
from io import StringIO
from typing import Any

from chemrefine import io
from chemrefine.gui import visuals
from chemrefine.gui.reaction_plot import figure_bytes, plot_style
from chemrefine.quantities import HARTREE_TO_KCALMOL

Row = dict[str, Any]


def _plot(data: Row, fmt: str) -> bytes:
    """Render one labeled panel from converged data, keeping every plotted energy traceable."""
    from matplotlib.figure import Figure

    result = data["analysis"]
    spec = data["source"]["spec"]
    exchange = result["exchange"]
    with plot_style():
        fig = Figure(figsize=(7.2, 4.4))
        ax = fig.add_axes((0.16, 0.21, 0.79, 0.58))
        fig.text(
            0.056,
            0.90,
            "Magnetic exchange" if exchange else "Electronic states",
            fontsize=15,
            weight="bold",
            color="#183752",
        )
        label = f"{spec['method']} / {spec['basis']} · charge {spec['charge']:+d} · "
        label += "relaxed geometries" if spec["relax"] else "fixed geometry"
        fig.text(0.056, 0.84, label, fontsize=9, color="#425e72")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dfebef")
        ax.spines[["top", "right"]].set_visible(False)
        if exchange and exchange["pairs"]:
            pairs = exchange["pairs"]
            xs = [str(p["i"] + 1) + "-" + str(p["j"] + 1) for p in pairs]
            ax.bar(
                xs,
                [p["j_cm"] for p in pairs],
                width=0.50,
                color=["#117b7b" if p["j_cm"] > 0 else "#bf5f30" for p in pairs],
            )
            ax.axhline(0, color="#2b4257", linewidth=0.8)
            ax.set_ylabel("J (cm⁻¹)")
            ax.set_xlabel("Site pair · one-based atom numbers")
            footer = exchange["convention"]
        elif spec["relax"] and any(row["trajectory"] for row in data["rows"]):
            for r in data["rows"]:
                steps = r["trajectory"]
                if not steps:
                    continue
                ys = [(f["energy"] - steps[0]["energy"]) * HARTREE_TO_KCALMOL for f in steps]
                ax.plot(
                    range(len(ys)),
                    ys,
                    marker=".",
                    label=f"M={r['multiplicity']}" + ("" if r["converged"] else " (incomplete)"),
                )
            ax.set_ylabel("Change from own start (kcal/mol)")
            ax.set_xlabel("Accepted geometry step")
            ax.legend(fontsize=7, ncol=2)
            footer = "Each trace starts at its own zero. Compare final energies in the state table."
        else:
            points = [r for r in result["ranking"] if r["converged"]]
            for i, r in enumerate(points):
                ax.plot(
                    [i - 0.3, i + 0.3],
                    [r["delta_kcal"]] * 2,
                    color="#097d75" if r["eligible"] else "#b25825",
                    linewidth=3,
                )
            ax.set_xticks(
                range(len(points)),
                [str(r["row"] + 1 if exchange else r["multiplicity"]) for r in points],
            )
            ax.set_xlabel("Determinant number" if exchange else "Multiplicity (2S + 1)")
            ax.set_ylabel("Relative energy (kcal/mol)")
            footer = "Converged rows only. Orange indicates a failed diagnostic."
        fig.text(
            0.056, 0.03, result["status"].upper() + " · " + footer, fontsize=7.5, color="#415d72"
        )
        return figure_bytes(fig, fmt)


def _csv(rows: list[list[Any]]) -> bytes:
    """Encode numeric cells and fixed internal labels, never raw user input."""
    dest = StringIO(newline="")
    csv.writer(dest).writerows(rows)
    return dest.getvalue().encode()


def export_results(data: Row, folder: str) -> Row:
    """Write a new private record, raw energy tables and individual ordered XYZ trajectories."""
    source = data["source"]
    spec = source["spec"]
    result = data["analysis"]
    symbols = spec["symbols"]
    states: list[list[Any]] = [
        [
            "row",
            "multiplicity_or_2Ms_plus_1",
            "signs",
            "converged",
            "eligible",
            "energy_hartree",
            "delta_kcal_mol",
            "delta_eV",
            "s2",
            "s2_reference",
            "stable",
            "max_force_eV_angstrom",
        ]
    ]
    moments: list[list[Any]] = [["row", "atom", "symbol", "mulliken_spin"]]
    trajectory: list[list[Any]] = [["row", "step", "energy_hartree", "max_force_eV_angstrom"]]
    files = {}
    for entry in result["ranking"]:
        i = entry["row"] + 1
        row = data["rows"][i - 1]
        states.append(
            [
                i,
                row["multiplicity"],
                "".join("up " if s == 1 else "down " for s in row["pattern"]).strip(),
                entry["converged"],
                entry["eligible"],
                row["energy"],
                entry["delta_kcal"],
                entry["delta_ev"],
                row["s2"],
                entry["target_s2"],
                row["stable"],
                row["fmax"],
            ]
        )
        for k, v in enumerate(row["populations"]):
            moments.append([i, k + 1, symbols[k], v])
        xyz = []
        for j, step in enumerate(row["trajectory"]):
            trajectory.append([i, j, step["energy"], step["fmax"]])
            xyz.append(
                io.plain_xyz_text(
                    [(s, *p) for s, p in zip(symbols, step["positions"], strict=True)],
                    comment=(
                        f"row={i} step={j} charge={spec['charge']} "
                        f"multiplicity={row['multiplicity']} E_hartree={step['energy']:.12f}"
                    ),
                )
            )
        if xyz:
            files[f"row-{i}.xyz"] = "".join(xyz).encode()
        if row["table"]:
            files[f"row-{i}.orbitals.csv"] = row["table"].encode()
    files["csv"] = _csv(states)
    files["spins.csv"] = _csv(moments)
    if len(trajectory) > 1:
        files["trajectory.csv"] = _csv(trajectory)
    if ex := result["exchange"]:
        pairs: list[list[Any]] = [["atom_i", "atom_j", "J_cm-1", "J_kcal_mol", "character"]]
        for pair in ex["pairs"]:
            pairs.append([pair["i"] + 1, pair["j"] + 1, pair["j_cm"], pair["j_kcal"], pair["kind"]])
        files["exchange.csv"] = _csv(pairs)
        levels: list[list[Any]] = [
            ["spin", "multiplicity", "copies", "degeneracy", "delta_cm", "delta_kcal"]
        ]
        for v in ex["levels"]:
            levels.append([v[k] for k in levels[0]])
        files["levels.csv"] = _csv(levels)
    if any(r["converged"] for r in result["ranking"]):
        for fmt in ("svg", "pdf", "png"):
            files[fmt] = _plot(data, fmt)
    record = {
        **data,
        "version": "chemrefine.electronic/1",
        "atom_index_base": 0,
        "units": {
            "positions": "angstrom",
            "energy": "hartree",
            "fmax": "eV/angstrom",
            "j_cm": "cm^-1",
        },
    }
    return visuals.save_capture(folder, "electronic", record, files)
