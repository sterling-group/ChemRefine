"""Compatibility imports for the original single-point interface."""

from chemrefine.calculation_result import CalculationResult as EnergyResult
from chemrefine.calculations import energy, plan_energy

__all__ = ["EnergyResult", "energy", "plan_energy"]
