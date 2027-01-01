from ase.io import read

from chemrefine.engines.mlip.calculator import MlipCalculator
from chemrefine.quantities import HARTREE_TO_EV

atoms = read("$XYZ_PATH")
calc = MlipCalculator(
    model_name="$MODEL_NAME",
    task_name="$TASK_NAME",
    charge=int("$CHARGE"),
    multiplicity=int("$MULTIPLICITY"),
    device="$DEVICE",
)
energy_ev, _ = calc.single_point(atoms)
energy_hartree = float(energy_ev) / HARTREE_TO_EV
positions_angstrom = atoms.get_positions()
