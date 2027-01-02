"""GPU-only density-fitted singlet DFT using the existing managed PySCF engine."""

from __future__ import annotations

from collections import Counter
from typing import Any

from chemrefine.calculation_request import Molecule
from chemrefine.engines.pyscf.engine import PyscfEngine
from chemrefine.errors import ConfigError

Row = dict[str, Any]
_METHODS = {"PBE": "GGA", "PBE0": "Hybrid", "B3LYP": "Hybrid"}
_BASES = ["auto", "def2-SVP", "def2-TZVP", "def2-TZVPP"]


def catalog() -> Row:
    """Expose only tested input shapes, independently of the current machine."""
    return {
        "id": "gpu",
        "title": "GPU4PySCF",
        "engine": PyscfEngine.name,
        "modes": ["sp"],
        "methods": _METHODS,
        "geometry": [],
        "bases": _BASES,
        "solvents": ["none"],
    }


def build(mol: Molecule, spec: Row) -> Row:
    """Adapt the direct engine's validated recipe, requesting a real CUDA allocation."""
    method, basis = spec["refinement"], spec["high_basis"]
    if (
        spec["mode"] != "sp"
        or spec["waters"]
        or spec["solvent"] != "none"
        or spec["recovery"]
        or method not in _METHODS
        or basis not in _BASES
        or mol.multiplicity != 1
    ):
        raise ConfigError("GPU4PySCF protocols require gas-phase singlet DFT single points.")
    if basis == "auto":
        basis = "def2-TZVP"
    options, template = PyscfEngine().study_recipe(
        method, basis, symbols=mol.symbols, dielectric=None
    )
    options.update(cores=spec["cores"], gpu=True, device="cuda", df=True)
    PyscfEngine.options_cls.from_raw(options)
    marker = "energy_hartree = mf.kernel()"
    if template.count(marker) != 1:
        raise ConfigError("Check the GPU single-point template before proceeding.")
    template = template.replace(
        marker,
        'if not (options["df"] and options["gpu"] and options["device"] == "cuda"):\n'
        '    raise RuntimeError("This protocol requires a density-fitted GPU calculation.")\n'
        "mf = mf.density_fit().to_gpu()\n"
        "energy_hartree = float(mf.kernel())",
    )
    return {
        "stages": [
            {
                "kind": "sp",
                "title": "GPU single-point energy",
                "operation": "sp",
                "method": method,
                "basis": basis,
                "options": options,
                "template": template,
                "auxiliary": "Automatic density fitting",
                "example": "",
            }
        ],
        "basis": [
            {"element": s, "count": n, "core": 0, "ecp": "All electron"}
            for s, n in Counter(mol.symbols).items()
        ],
        "warnings": [
            "Requires a compatible CUDA GPU and the managed pyscf-gpu backend. This script "
            "requires successful GPU conversion and SCF convergence. No CPU fallback.",
            "Review basis convergence and diffuse functions for anions.",
        ],
        "solvation": {"continuum": "none", "waters": 0},
        "allocation_mb": None,
    }
