"""Shared, finite-molecule operations for local workflow and potential-surface tools."""

from __future__ import annotations

import math
from itertools import combinations
from typing import Any

from chemrefine.errors import ConfigError
from chemrefine.gui import sketch


def seed_graph(smiles: str = "CCCCC") -> sketch.Graph:
    """Build the explicit-H reference used in the two independent local demonstrations."""
    from rdkit import Chem

    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    return sketch.graph(sketch.embed(mol), multiplicity=1)


def organic(graph: sketch.Graph) -> tuple[Any, str]:
    """Resolve a common parameter set and verify topology before any evaluation."""
    from rdkit import Chem
    from rdkit.Chem import rdForceFieldHelpers as ff

    if (
        len(graph.symbols) > 100
        or graph.multiplicity not in (None, 1)
        or graph.connectivity != "explicit"
        or graph.dative
        or graph.haptic
        or any(map(sketch.is_metal, graph.symbols))
    ):
        raise ConfigError("Use up to 100 closed-shell nonmetal atoms with explicit bonds.")
    warnings: list[str] = []
    mol = sketch.build(graph, warnings)
    if warnings or not sketch.valid(mol, warnings) or len(Chem.GetMolFrags(mol)) != 1:
        raise ConfigError("Check valence and use one connected molecule.")
    if any(a.GetNumRadicalElectrons() or a.GetTotalNumHs() for a in mol.GetAtoms()):
        raise ConfigError("Include every hydrogen position and check for radicals.")
    geometry(mol)
    if ff.MMFFHasAllMoleculeParams(mol):
        return mol, "MMFF94"
    if ff.UFFHasAllMoleculeParams(mol):
        return mol, "UFF"
    raise ConfigError("The local force fields do not cover these elements.")


def geometry(mol: Any) -> list[list[float]]:
    """Return the original atom order, rejecting coincident or invalid coordinates."""
    xyz = mol.GetConformer().GetPositions().tolist()
    if not all(math.isfinite(x) and abs(x) < 1e4 for row in xyz for x in row) or any(
        math.dist(a, b) < 0.32 for a, b in combinations(xyz, 2)
    ):
        raise ConfigError("Check for overlapping atoms or invalid coordinates.")
    return list(xyz)


def potential(mol: Any, method: str) -> Any:
    """Construct a fresh unrestrained field on the current conformer."""
    from rdkit.Chem import rdForceFieldHelpers as ff

    value = (
        ff.MMFFGetMoleculeForceField(mol, ff.MMFFGetMoleculeProperties(mol))
        if method == "MMFF94"
        else ff.UFFGetMoleculeForceField(mol)
    )
    if not value:
        raise ConfigError("Could not initialize the force field.")
    return value


def energy(mol: Any, method: str) -> float:
    """Evaluate potential energy without any restraint contributions in kJ per mole."""
    value = float(potential(mol, method).CalcEnergy()) * 4.184
    if not math.isfinite(value) or abs(value) > 1e8:
        raise ConfigError("The geometry is too strained.")
    return value
