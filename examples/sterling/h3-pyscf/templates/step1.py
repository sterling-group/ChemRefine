import json
from pathlib import Path

import numpy as np
from pyscf import fci, gto, mcscf, scf

mol = gto.M(
    atom="$XYZ_PATH",
    charge=int("$CHARGE"),
    spin=int("$MULTIPLICITY") - 1,
    basis="$BASIS",
    symmetry=False,
    verbose=3,
)
ref = scf.ROHF(mol)
ref.conv_tol = 1e-11
ref.kernel()
if not ref.converged:
    raise RuntimeError("ROHF did not converge")
mc = mcscf.CASSCF(ref, 3, (2, 1))
mc.natorb = True
mc.conv_tol = 1e-10
mc.max_cycle_macro = 100
mc.kernel()
if not mc.converged:
    raise RuntimeError("CASSCF did not converge")
energy_hartree = float(mc.e_tot)
kin = mol.intor_symmetric("int1e_kin")


def describe(task):
    occ = np.linalg.eigvalsh(task.fcisolver.make_rdm1(task.ci, task.ncas, task.nelecas))
    spin = task.fcisolver.spin_square(task.ci, task.ncas, task.nelecas)[0]
    return {
        "energy": float(task.e_tot),
        "spin_square": float(spin),
        "kinetic": float(np.einsum("ij,ji->", kin, task.make_rdm1())),
        "occupations": [float(x) for x in occ[::-1]],
    }


report = {"doublet": describe(mc)}
if abs(report["doublet"]["spin_square"] - 0.75) > 1e-5:
    raise RuntimeError("Wrong neutral spin state")
for state, spin, nelec in [("cation_singlet", 0, (1, 1)), ("cation_triplet", 2, (2, 0))]:
    ion = gto.M(atom="$XYZ_PATH", charge=1, spin=spin, basis="$BASIS", symmetry=False, verbose=2)
    # Construct but do not solve the cation mean field. Use the neutral orbitals.
    ci = mcscf.CASCI(scf.ROHF(ion), 3, nelec)
    ci.fcisolver = (fci.direct_spin0 if spin == 0 else fci.direct_spin1).FCI(ion)
    ci.canonicalization = False
    ci.kernel(mc.mo_coeff.copy())
    if not ci.converged:
        raise RuntimeError("Frozen-orbital CASCI did not converge")
    report[state] = describe(ci)
    if abs(report[state]["spin_square"] - spin * (spin + 2) / 4) > 1e-5:
        raise RuntimeError("Incorrect ion spin")
report["distances_A"] = [
    float(np.linalg.norm(d)) for d in np.diff(mol.atom_coords(unit="Angstrom"), axis=0)
]
Path("pino.json").write_text(json.dumps(report, indent=2, allow_nan=False))
