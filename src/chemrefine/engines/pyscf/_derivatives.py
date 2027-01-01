"""Portable CPU derivative template for the validated molecular calculation recipes."""

# This code runs on the worker after normal ChemRefine script substitution.
# Only an operation from the engine's closed vocabulary replaces @OPERATION@.
DERIVATIVE_TEMPLATE = """import json
import math

import numpy as np
import pyscf
from pyscf import dft, gto, scf

operation = "@OPERATION@"
options = json.loads("$OPTIONS_JSON")
extra = options["extra"]
symbols, xyz = zip(*extra["geometry_angstrom"], strict=True)
n = len(symbols)


def checked(value, shape):
    array = np.asarray(value)
    if array.shape != shape or not np.isrealobj(array) or not np.isfinite(array).all():
        raise RuntimeError("Invalid numerical result or shape.")
    return array.astype(float, copy=False)


def evaluate(coords, unit):
    atoms = list(zip(symbols, checked(coords, (n, 3)).tolist(), strict=True))
    mol = gto.M(atom=atoms, unit=unit, basis=options["basis"],
                charge=$CHARGE, spin=$MULTIPLICITY - 1)
    if options["method"] == "hf":
        mf = scf.UHF(mol) if mol.spin else scf.RHF(mol)
    else:
        mf = dft.KS(mol, xc=options["xc"])
    mf.conv_tol = 1e-11
    energy = float(mf.kernel())
    if not mf.converged or not math.isfinite(energy):
        raise RuntimeError("Expected a finite energy from a converged SCF calculation.")
    derivative = mf.nuc_grad_method()
    if options["method"] == "dft":
        derivative.grid_response = True
    gradient = checked(derivative.kernel(), (n, 3))
    return mf, energy, gradient


positions = checked(xyz, (n, 3))
details = {}
if operation == "optimize":
    from pyscf.lib import param
    from scipy.optimize import minimize

    tolerance = extra["gradient_tolerance"]
    max_steps = extra["max_steps"]
    if not math.isfinite(tolerance) or tolerance <= 0 or max_steps < 1:
        raise ValueError("Invalid optimization limits.")

    reported = 0

    def objective(x):
        global reported
        _, energy, gradient = evaluate(x.reshape(n, 3), "Bohr")
        # Flush bounded trial measurements into the existing runlog. A line search
        # can evaluate several trial geometries per accepted optimization step.
        if n <= 1500 and reported < 8 * 1024**2:
            try:
                metrics = dict(
                    symbols=symbols, positions_angstrom=(x.reshape(n, 3) * param.BOHR).tolist(),
                    energy_hartree=energy,
                    gradient_rms=math.hypot(*gradient.ravel()) / math.sqrt(3 * n),
                )
                sample = json.dumps(metrics, allow_nan=False, separators=(",", ":"))
                reported += len(sample) + 17
                print("CHEMREFINE_OPT " + sample, flush=True)
            except (OSError, ValueError):
                pass
        return energy, gradient.ravel()

    # The SCF gradient is dE/dx in hartree/bohr. Optimize in those same coordinates.
    fit = minimize(objective, (positions / param.BOHR).ravel(), method="BFGS", jac=True,
                   options={"maxiter": max_steps, "gtol": tolerance / math.sqrt(3)})
    if not fit.success or not 0 <= fit.nit <= max_steps:
        raise RuntimeError("BFGS did not converge within the requested steps.")
    final = checked(fit.x, (3 * n,)).reshape(n, 3)
    mf, energy_hartree, gradient = evaluate(final, "Bohr")
    if np.linalg.norm(gradient, axis=1).max() > tolerance:
        raise RuntimeError("Final atomic gradient exceeds the requested tolerance.")
    positions = final * param.BOHR
    details["steps"] = int(fit.nit)
else:
    mf, energy_hartree, gradient = evaluate(positions, "Angstrom")

if operation == "frequencies":
    from pyscf.hessian import thermo

    hessian = checked(mf.Hessian().kernel(), (n, n, 3, 3))
    modes = thermo.harmonic_analysis(mf.mol, hessian, imaginary_freq=False)
    count = len(modes["freq_wavenumber"])
    if count < 1 or count not in (3 * n - 5, 3 * n - 6):
        raise RuntimeError("Unexpected vibrational mode count.")
    details["frequencies_cm1"] = checked(modes["freq_wavenumber"], (count,)).tolist()
    details["normal_modes"] = checked(modes["norm_mode"], (count, n, 3)).tolist()

converged = True
positions_angstrom = positions.tolist()
gradient_hartree_per_bohr = gradient.tolist()
result = dict(operation=operation, symbols=symbols, positions_angstrom=positions_angstrom,
              energy_hartree=energy_hartree, converged=converged,
              gradient_hartree_per_bohr=gradient_hartree_per_bohr,
              engine_version=pyscf.__version__, **details)
with open("calculation.json", "w", encoding="utf-8") as stream:
    json.dump(result, stream, allow_nan=False, separators=(",", ":"))
"""
