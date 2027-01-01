"""Curated display metadata for the pinned Sterling study collection.

The labels summarize the actual input templates, including adaptations and controls.
VALIDATION.md records checks on individual outputs, not end-to-end reproduction.
Changing the source index requires reviewing both sets of labels against the new inputs.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

_INDEX = "dbda110e51b63e9d903552ebae273f1d2ac7939077a5755567157668f4d3528d"

_PAPERS = {
    "chemrefine": "ChemRefine for machine learning and quantum chemistry",
    "sulfur": "Iron carbene transfer in carbon-sulfur bond formation",
    "cyclopropanation": "Enzyme-catalyzed cyclopropanation of olefins",
    "nickel": "Nickel-catalyzed branched hydroalkylation of alkenes",
    "hydrogen": "Pauli exclusion and the hydrogen atom transfer barrier",
    "lewis": "Physical origins of Lewis acid-carbonyl catalysis",
}

_REDOX = "ωB97X-D4/ma-def2-TZVPP"
_IRON = "B3LYP-D4/def2-TZVP with def2-TZVPP on Fe and N"
_NICKEL = "ωB97X-D4/def2-SVP (CPCM) → def2-TZVP (SMD) in acetonitrile"

# Most cases use one protocol for many input species. List the exceptions by
# stable workflow ID before applying a shared label to the rest of a case.
_PROTOCOLS = {
    "C1": f"UMA-S-1 and {_REDOX} (AutoAux) on the same geometry",
    "C6": "ωB97X-D4/def2-SVP optimization and frequencies",
    "J5": "GOAT → r²SCAN-3c in n-hexane → ten ωB97X-D4/def2-TZVP excited states",
    "J6": _NICKEL,
    "EDA": "ωB97X-V/def2-SVP → ωB97M-V/def2-TZVPPD in water (SMD)",
}

_METHODS = {
    "c1-dma": f"xTB GOAT → ωB97X-D4/def2-SVP → UMA-S-1 and {_REDOX} (def2/J)",
    "c1-dft": f"{_REDOX} (AutoAux) for the anion, neutral and cation",
    "c2-heme": f"B3LYP-D4/def2-SVP (Fe def2-TZVP) → {_REDOX} and UMA-S-1",
    "c2-dft": f"{_REDOX} spin gaps at a fixed geometry",
    "c3-benzophenone": (
        "xTB GOAT → UMA-S-1 → PBE → ωB97X-D4 → B2PLYP-D4/ma-def2-TZVPP TDDFT in benzene"
    ),
    "c3-td-diffuse": "B2PLYP-D4/def2-TZVPPD TDDFT in benzene",
    "c4-click": f"B3LYP-D3(BJ)/def2-SVP scan and saddle search → {_REDOX}",
    "c4-si-score": "ωB97X-D3(BJ)/def2-TZVPPD with CPCM (ε = 4)",
    "c4-uma": "UMA-S-1 (OMol) two-coordinate scan",
    "c4-esen": "esen-md-direct-all-omol two-coordinate scan",
    "c4-mace-off": "MACE-OFF (medium) two-coordinate scan",
    "c4-mace-omol": "MACE-OMol (extra_large) two-coordinate scan",
    "c5-pd": "xTB GOAT → UMA-S-1 → PBE → ωB97X-D4 → B2PLYP-D4/def2-TZVP",
    "c5-fixed": "UMA-S-1 → PBE-D4 → ωB97X-D4 → B2PLYP-D4/def2-TZVP",
    "c5-double-hybrid": "B2PLYP-D4/def2-TZVP single points",
    "c6-dock": "DOCKER and SOLVATOR with external xTB, UMA-S-1 and ωB97X-D4/def2-SVP",
    "c7-prepare": "ωB97X-D4/def2-SVP optimization and frequencies in o-dichlorobenzene (SMD)",
    "c7-goat": "GOAT conformer search with native xTB",
    "c7-quick": "Native xTB energy and force labels → one epoch of MACE training on CPU",
    "j1-crossing": "ωB97X-D3(BJ)/def2-TZVPPD at a fixed crossing geometry (CPCM ε = 4)",
    "j3-radical-goat": "Native xTB GOAT → broken-symmetry r²SCAN-3c optimization and frequencies",
    "j3-radical-t-b3": f"{_IRON} optimization and single points with both basis choices",
    "j4-cross-2": f"Sextet and doublet energies at the same geometry with {_IRON}",
    "j4-cross-4": f"Sextet and quartet energies at the same geometry with {_IRON}",
    "j6-b-1": f"TightOpt and DefGrid3 · {_NICKEL}",
    "j6-bts-5-tight": f"Alternate torsion, TightOpt and DefGrid3 · {_NICKEL}",
    "j6-n2": f"{_NICKEL}, plus a gas-phase single point",
    "j6-screen": f"xTB GOAT → PBE-D4/def2-SVP → {_NICKEL}",
    "h3-pyscf": "ROHF → CASSCF(3,3) → singlet and triplet CASCI(2,3) with aug-cc-pVTZ",
    "h3-cas": "CASSCF(3,3)/aug-cc-pVTZ",
    "h3-dft": "ωB97M-V/aug-cc-pVTZ",
    "h3-ccsdt": "CCSDT/aug-cc-pVTZ",
    "h3-pino-singlet": "CASSCF(3,3) → fixed-orbital singlet CASCI(2,3) with aug-cc-pVTZ",
    "h3-pino-triplet": "CASSCF(3,3) → fixed-orbital triplet CASCI(2,3) with aug-cc-pVTZ",
}


def _method(key: str, case: str, formula: str) -> str:
    """Summarize each protocol, including the basis changes on iron complexes."""
    if key in _METHODS:
        return _METHODS[key]
    if case == "C7":
        fit = "MACE-OFF fine-tuning" if key.endswith("-tune") else "MACE training from scratch"
        return f"ωB97X-D4/def2-SVP energy and force labels → {fit}"
    if case in {"J1", "J2"}:
        fe = " (Fe def2-TZVP)" if "Fe" in formula else ""
        return f"B3LYP-D3(BJ)/def2-SVP{fe} → ωB97X-D3(BJ)/def2-TZVPPD (CPCM ε = 4)"
    if case in {"J3", "J4"}:
        if "Fe" in formula:
            return f"r²SCAN-3c → {_IRON}, then def2-TZVPP throughout"
        return "r²SCAN-3c → B3LYP-D4/def2-TZVP"
    return _PROTOCOLS[case]


# These are historical comparisons from VALIDATION.md. Deliberately attach
# the check to the measured quantity, never to every member of the reaction.
_CHECKS = {
    "c1-dft": "ORCA check of the panel geometry and AutoAux redox gaps.",
    "c1-panel-0": "ORCA check of the redox gaps only. UMA predictions remain unverified.",
    "c6-water": "ORCA check of the isolated water free energy.",
    "c7-quick": "CPU data flow checked through a one-epoch fit. Model accuracy remains unverified.",
    "j1-phsh": "ORCA single-point energy compared with the thiophenol reference.",
    "j6-b-1": "ORCA minimum checked after tightening convergence and adjusting methyl torsions.",
    "j6-bts-2": "Hydrometalation saddle mode and barrier checked with ORCA.",
    "j6-bts-5": "Carbene-first barrier checked with a soft methyl rotation retained.",
    "j6-bts-5-tight": "Tighter saddle check shifted the barrier to 11.03 from 11.53 kcal/mol.",
    "j6-mecn": "ORCA single-point energy compared with the acetonitrile reference.",
    "j6-n2": "ORCA gas-phase single point compared with the 1 atm reference.",
    "h3-pyscf": "Five points checked. The barrier was 71.65 kJ/mol against a 71.66 reference.",
}

_DRY = {
    "C5": "Dry run only. Large palladium calculations remain unverified.",
    "C7": "Dry run only. Original splits and trained checkpoints were unavailable.",
    "J5": "Dry run only. The spectrum and stereochemical assignment remain unverified.",
    "H3": "Dry run only. Check correlated energies directly in the Q-Chem output.",
    "EDA": "Dry run only. Full energy decomposition requires Q-Chem and separate PyA3EDA work.",
}


def metadata(root: Path) -> dict[str, dict[str, str | int]]:
    """Return display fields in the original index order, one entry per unique input."""
    content = (root / "index.json").read_bytes()
    if hashlib.sha256(content).hexdigest() != _INDEX:
        raise ValueError("Review the Sterling workflow metadata before changing source revisions.")
    source = json.loads(content)
    groups = source["groups"]
    catalog: dict[str, dict[str, str | int]] = {}
    for key, row in source["workflows"].items():
        case, paper = row["case"], row["paper"]
        group, article = groups[case], groups[paper]
        purpose = group["purpose"]
        if case == "J2":
            purpose += " This case also uses the j1-heme and j1-carbene-me reference workflows."
        catalog[key] = {
            "paper": paper,
            "paper_title": _PAPERS[paper],
            "publication": article["publication"],
            "case": case,
            "case_title": group["title"],
            "purpose": purpose,
            "formula": row["formula"],
            "method": _method(key, case, row["formula"]),
            "mode": row["mode"],
            "validation": _CHECKS.get(
                key, _DRY.get(case, "Dry run only. Numerical results unverified.")
            ),
            "data_doi": article["data_doi"],
            "authors": article["authors"],
            "doi": row["doi"],
            "title": row["title"],
            "system": row["seed"],
            "description": row["description"],
            "version": row["version"],
            "charge": row["charge"],
            "multiplicity": row["multiplicity"],
            "frames": row["frames"],
            "revision": row["revision"],
        }
    return catalog


# The submitted templates define these steps even where the YAML omits operation.
# These are display labels only. Never use them to infer or rewrite a role plan.
_STAGES = {
    "cd": "Circular dichroism spectrum",
    "cluster_g": "Cluster free energy",
    "complex": "Complex geometry",
    "conformers": "Conformer search",
    "dock": "Docking",
    "energy": "Single-point energy",
    "fit": "Model training",
    "gas": "Gas-phase energy",
    "geometry": "Geometry optimization",
    "goat": "GOAT conformer search",
    "hessian": "Hessian",
    "high": "B3LYP-D4 energy",
    "hybrid": "Double-hybrid energy",
    "hydrate": "Microsolvation",
    "ionize": "Ionization",
    "labels": "Energy and force labels",
    "loose": "Initial optimization",
    "low": "r²SCAN-3c energy",
    "lower": "Lower spin state",
    "methods_sp": "Single point with methods-section basis",
    "minima": "Optimize minima and compute frequencies",
    "neutral": "Neutral geometry",
    "oss": "Open-shell singlet",
    "pbe": "PBE",
    "pbe_d4": "PBE-D4",
    "pino": "Fixed-orbital ionization",
    "quintet": "Quintet",
    "range": "Range-separated hybrid",
    "refine": "Refinement",
    "relax": "Geometry optimization",
    "saddles": "Saddle search",
    "scan": "Energy surface scan",
    "sextet": "Sextet",
    "si_energy": "Reference single point",
    "singlet": "Singlet",
    "solution": "Solution-phase energy",
    "spectrum": "Excited-state spectrum",
    "stability": "Stability check",
    "surface": "Energy surface",
    "table_sp": "Single point with tabulated basis",
    "triplet": "Triplet",
    "uma": "UMA",
    "verify": "Frequency check",
    "water": "Water free energy",
}


def step_titles(config: str) -> list[str]:
    """Show the template authors' stages in the original order."""
    import yaml

    labels = []
    for step in yaml.safe_load(config)["steps"]:
        name = step["name"]
        if name.startswith(("dft_", "uma_")):
            method, state = name.split("_")
            labels.append(f"{method.upper()} {state}")
        else:
            labels.append(_STAGES[name])
    return labels
