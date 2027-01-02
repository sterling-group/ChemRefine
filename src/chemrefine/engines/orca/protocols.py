"""Reviewed ORCA 6.1 geometry, vibrational and electronic energy protocols."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from ase.data import atomic_numbers

from chemrefine.calculation_request import Molecule
from chemrefine.engines.orca import inspect
from chemrefine.engines.orca.engine import OrcaEngine
from chemrefine.engines.orca.input import render_input
from chemrefine.engines.orca.output.protocols import analyze
from chemrefine.engines.orca.resonance import spectroscopy_tables
from chemrefine.errors import ConfigError
from chemrefine.ids import StepTemplate

__all__ = ["analyze", "build", "catalog", "spectroscopy_tables"]

Row = dict[str, Any]
_DFT = {"PBE": "GGA", "PBE0": "Hybrid", "B3LYP": "Hybrid"}
_METHODS = {**_DFT, "RI-B2PLYP": "Double hybrid", "DLPNO-CCSD(T)": "Coupled cluster"}
_BASES = ["auto", "def2-SVP", "def2-TZVP", "def2-TZVPP", "def2-TZVPD", "def2-TZVPPD"]
_SOLVENTS = ["none", "water", "methanol", "ethanol", "acetonitrile", "toluene"]
_TITLES = {
    "opt": "Optimize geometry",
    "freq": "Vibrational frequencies",
    "sp": "Single-point energy",
    "shell": "Place explicit waters",
}
_MODES = {
    "composite": ["opt", "freq", "sp"],
    "opt-freq": ["opt", "freq"],
    "opt": ["opt"],
    "freq": ["freq"],
    "sp": ["sp"],
}


def catalog() -> Row:
    """Expose only predefined native methods and compatible derivative stages."""
    return {
        "id": "native",
        "title": OrcaEngine.label + " 6.1",
        "engine": OrcaEngine.name,
        "modes": list(_MODES),
        "geometry": list(_DFT),
        "methods": _METHODS,
        "bases": _BASES,
        "solvents": _SOLVENTS,
    }


def _core(z: int) -> int:
    """Count replaced electrons for a global def2 basis, ORCA 6.1 manual §2.7."""
    if z <= 36:
        return 0
    if z <= 54 or 58 <= z <= 71:
        return 28
    if z <= 57:
        return 46
    if z <= 86:
        return 60
    raise ConfigError("The built-in def2 protocols cover H through Rn.")


def _elements(mol: Molecule, waters: int) -> list[Row]:
    """Audit each distinct element including the planned neutral solvent molecules."""
    counts = Counter(mol.symbols)
    if waters:
        counts.update({"O": waters, "H": waters * 2})
    rows: list[Row] = []
    electrons = -mol.charge
    for el, n in sorted(counts.items(), key=lambda item: atomic_numbers[item[0]]):
        z = atomic_numbers[el]
        core = _core(z)
        rows.append(
            {
                "element": el,
                "count": n,
                "core": core,
                "ecp": "def2-ECP" if core else "All electron",
            }
        )
        if el in mol.symbols:
            electrons += (z - core) * mol.symbols.count(el)
    if electrons < max(1, mol.multiplicity - 1):
        raise ConfigError("Check charge and spin against the electron count after ECP selection.")
    return rows


def _stage(mol: Molecule, spec: Row, kind: str, index: int) -> Row:
    """Generate one reviewed template and a per-job illustration via the native writer."""
    rank = spec["cores"]
    memory = spec["maxcore"]
    solvent = spec["solvent"]
    method, basis = spec["method"], spec["basis"]
    aux = ""
    if kind == "shell":
        method, basis = "GFN2-xTB", ""
        text = f"! XTB ALPB(water)\n%solvator\n  nsolv {spec['waters']}\nend\n"
        inspect.assembly_settings(text)
    else:
        if kind == "sp":
            method, basis = spec["refinement"], spec["high_basis"]
        correlated = method not in _DFT
        if basis == "auto":
            if kind == "sp" or mol.charge < 0:
                basis = "def2-TZVPP" if correlated else "def2-TZVP"
                if mol.charge < 0:
                    basis += "D"
            else:
                basis = "def2-SVP"
        words = [method, basis, "def2/J", "RI" if method == "PBE" else "RIJCOSX"]
        if correlated:
            if mol.multiplicity != 1:
                raise ConfigError("Use a singlet for the reviewed correlated refinements.")
            if basis.endswith("D") and any(58 <= atomic_numbers[s] <= 71 for s in mol.symbols):
                raise ConfigError("Choose a non-diffuse correlation basis for Ce through Lu.")
            aux = basis + "/C"
            words.append(aux)
            if method == "DLPNO-CCSD(T)":
                words.append("TightPNO")
        if solvent != "none":
            words.append(f"CPCM({solvent})")
        words.extend(["TightSCF", {"opt": "TightOpt", "freq": "Freq", "sp": "SP"}[kind]])
        if spec["recovery"]:
            words.append("SlowConv")
        text = "! " + " ".join(words) + "\n"
        if spec["recovery"]:
            text += "%scf\n  MaxIter 500\nend\n"
    if rank > 1:
        text += f"%pal nprocs {rank} end\n"
    text += f"%maxcore {memory}\n"
    info = inspect.inspect_template(text)
    if info.has_freq != (kind == "freq") or info.pal != rank or info.maxcore != memory:
        raise ConfigError("The template does not match the selected protocol.")
    example = render_input(
        xyz_path=Path(f"step{index}_0_inp.xyz"),
        template=StepTemplate(path=Path(f"step{index}.inp"), text=text),
        charge=mol.charge,
        multiplicity=mol.multiplicity,
        max_pal=rank,
    )
    return {
        "title": _TITLES[kind],
        "kind": kind,
        "method": method,
        "basis": basis,
        "auxiliary": ("def2/J " + aux).strip() if basis else "",
        "operation": info.operation,
        "template": text,
        "example": example,
        "options": {},
    }


def build(mol: Molecule, spec: Row) -> Row:
    """Prepare an independent solvent assembly followed by the selected refinements."""
    mode = spec["mode"]
    waters = spec["waters"]
    if (
        mode not in _MODES
        or spec["method"] not in _DFT
        or spec["refinement"] not in _METHODS
        or spec["basis"] not in _BASES
        or spec["high_basis"] not in _BASES
        or spec["solvent"] not in _SOLVENTS
    ):
        raise ConfigError("Choose a listed method, basis, solvent and protocol.")
    if mode != "sp" and len(mol.symbols) + 3 * waters < 2:
        raise ConfigError("Provide at least two atoms for optimization or frequencies.")
    if waters and (spec["solvent"] not in {"none", "water"} or mode in {"freq", "sp"}):
        raise ConfigError("Optimize the explicit waters first, in vacuum or a water continuum.")
    basis = _elements(mol, waters)
    kinds = (["shell"] if waters else []) + _MODES[mode]
    stages = [_stage(mol, spec, kind, i) for i, kind in enumerate(kinds, 1)]
    notes = [
        "Check the charge, multiplicity, basis convergence and ECP assignments before running."
    ]
    if waters:
        notes.append(
            "SOLVATOR requires xTB support. Check the solvent arrangement and sample alternative "
            "clusters before interpreting energies."
        )
    if "freq" in kinds:
        notes.append(
            "Inspect the complete frequency table and displacement vectors before assigning a "
            "minimum. Imaginary modes do not stop later energy calculations."
        )
    if "sp" in kinds and spec["refinement"] not in _DFT:
        notes.append(
            "Review the single-reference assumption, available scratch space and memory for "
            "the correlated calculation."
        )
    if spec["recovery"]:
        notes.append(
            "Fresh inputs use SlowConv and up to 500 SCF cycles. Verify electronic state and "
            "orbital occupations. No orbitals or coordinates are reused from the log."
        )
    return {
        "stages": stages,
        "basis": basis,
        "warnings": notes,
        "solvation": {
            "continuum": "none" if spec["solvent"] == "none" else "CPCM(" + spec["solvent"] + ")",
            "waters": waters,
        },
        "allocation_mb": (4 * spec["cores"] * spec["maxcore"] + 2) // 3,
    }
