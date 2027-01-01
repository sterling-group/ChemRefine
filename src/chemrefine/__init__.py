"""ChemRefine: automated computational-chemistry workflow manager."""

from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from chemrefine import calculation_sdk as calculation_sdk
    from chemrefine import providers as providers
    from chemrefine import resources as resources
    from chemrefine.calculation_request import Calculation as Calculation
    from chemrefine.calculation_request import Molecule as Molecule
    from chemrefine.calculation_request import calculation as calculation
    from chemrefine.calculation_result import CalculationResult as CalculationResult
    from chemrefine.calculations import calculate as calculate
    from chemrefine.calculations import energy as energy
    from chemrefine.calculations import frequencies as frequencies
    from chemrefine.calculations import gradient as gradient
    from chemrefine.calculations import optimize as optimize
    from chemrefine.calculations import plan_energy as plan_energy
    from chemrefine.calculations import submit as submit
    from chemrefine.portable import job as job
    from chemrefine.portable import jobs as jobs
    from chemrefine.portable import plan as plan
    from chemrefine.portable import water_reference as water_reference

try:
    __version__ = version("ChemRefine")
except PackageNotFoundError:
    __version__ = "0.0.0+unknown"

USER_AGENT = f"ChemRefine/{__version__} (+https://github.com/sterling-group/ChemRefine)"
"""The ``User-Agent`` ChemRefine sends on outbound HTTP requests.

Standard product-token form — name, version, and a URL identifying the project. It lives
beside :data:`__version__` because it is derived from it and is the same kind of fact: who
this package is when it speaks to something outside itself.

Applied by the callers that build requests with :mod:`urllib`, which otherwise sends the
interpreter's default token; clients that supply a product token of their own are
unaffected. Services commonly throttle or refuse requests that do not identify the caller,
and some APIs ask callers to identify themselves as a condition of use.
"""


def __getattr__(name: str) -> Any:
    """Load the portable API on demand, keeping basic imports and CLI startup light."""
    if name in {"resources", "providers", "calculation_sdk"}:
        return import_module(f"chemrefine.{name}")
    if name in {"Calculation", "Molecule", "calculation"}:
        return getattr(import_module("chemrefine.calculation_request"), name)
    if name in {"CalculationResult"}:
        return getattr(import_module("chemrefine.calculation_result"), name)
    if name in {
        "calculate",
        "submit",
        "energy",
        "gradient",
        "optimize",
        "frequencies",
        "plan_energy",
    }:
        return getattr(import_module("chemrefine.calculations"), name)
    if name in {"plan", "job", "jobs", "water_reference"}:
        from chemrefine import portable

        return getattr(portable, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
