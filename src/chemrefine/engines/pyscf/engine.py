"""Direct template-driven PySCF engine; registered under the YAML name ``"pyscf"``.

All lifecycle logic lives on
:class:`chemrefine.engines._script.ScriptEngine`; this
module binds the backend identity (``name`` + ``label``), the registry
entry, and the option placeholders the template can use.

The ORCA-driven PySCF flavor (``engine: pyscf-extopt``) is unrelated;
see :mod:`chemrefine.engines.pyscf.extopt_engine`.
"""

from __future__ import annotations

from typing import ClassVar

from ase.data import atomic_numbers

from chemrefine.config import StepConfig
from chemrefine.engines._script import ScriptEngine
from chemrefine.engines.api import register
from chemrefine.engines.pyscf._derivatives import DERIVATIVE_TEMPLATE
from chemrefine.engines.pyscf.backend import PyscfBackend
from chemrefine.engines.pyscf.options import PyscfOptions
from chemrefine.errors import ConfigError

_ENERGY_BASES = frozenset(
    [
        "sto-3g",
        "3-21g",
        "6-31g",
        "6-31g*",
        "6-31g**",
        "6-31g(d)",
        "6-31g(d,p)",
        "6-31+g*",
        "6-31++g**",
        "6-311g",
        "6-311g*",
        "6-311g**",
        "6-311++g**",
        "def2-svp",
        "def2-tzvp",
        "def2-tzvpp",
        "def2-qzvp",
        "cc-pvdz",
        "cc-pvtz",
        "cc-pvqz",
        "aug-cc-pvdz",
        "aug-cc-pvtz",
    ]
)

# The ordinary per-job XYZ rounds coordinates to six decimal places. Keep the
# composer's validated geometry at full precision through the escaped JSON field.
_ENERGY_TEMPLATE = """import json
import math

from pyscf import dft, gto, scf

options = json.loads("$OPTIONS_JSON")
mol = gto.M(
    atom=options["extra"]["geometry_angstrom"],
    unit="Angstrom",
    basis=options["basis"],
    charge=$CHARGE,
    spin=$MULTIPLICITY - 1,
)
mf = scf.HF(mol) if options["method"] == "hf" else dft.KS(mol, xc=options["xc"])
energy_hartree = mf.kernel()
converged = bool(mf.converged)
if not converged or not math.isfinite(energy_hartree):
    raise RuntimeError("Expected a finite energy from a converged SCF calculation.")
"""


@register("pyscf")
class PyscfEngine(PyscfBackend, ScriptEngine[PyscfOptions]):
    """Direct PySCF engine — runs the user's ``step{N}.py`` per structure."""

    name: ClassVar[str] = "pyscf"
    atomistic_module: ClassVar[str] = __package__ + ".atomistic"
    protocol_module: ClassVar[str] = __package__ + ".protocols"
    monitor_format: ClassVar[str] = "script"
    qualification_module: ClassVar[str] = __package__ + ".qualification"
    orbital_module: ClassVar[str] = __package__ + ".orbital"
    mechanism_module: ClassVar[str] = __package__ + ".mechanism"
    crossing_module: ClassVar[str] = __package__ + ".crossing"
    states_module: ClassVar[str] = __package__ + ".states"
    starter_operation: ClassVar[str] = "sp"
    label: ClassVar[str] = "PySCF"
    options_cls: ClassVar[type[PyscfOptions]] = PyscfOptions
    template_starter: ClassVar[str] = (
        "# PySCF starter. Rendered per structure: $XYZ_PATH / $CHARGE / $MULTIPLICITY come\n"
        "# from the pipeline, $METHOD / $XC / $BASIS / $DF from the step options.\n"
        "$OUTPUT_CONTRACT"
        "from pyscf import dft, gto, scf\n"
        "\n"
        "mol = gto.M(\n"
        '    atom="$XYZ_PATH",\n'
        '    basis="$BASIS",\n'
        "    charge=$CHARGE,\n"
        "    spin=$MULTIPLICITY - 1,\n"
        ")\n"
        "\n"
        'if "$METHOD" == "hf":\n'
        "    mf = scf.HF(mol)\n"
        "else:\n"
        '    mf = dft.KS(mol, xc="$XC")\n'
        "if $DF:\n"
        "    mf = mf.density_fit()\n"
        "\n"
        "energy_hartree = mf.kernel()\n"
        "# PySCF returns the last iterate rather than raising, so the verdict is reported here:\n"
        "# False is ledgered as a convergence failure instead of ranking as a result.\n"
        "converged = bool(mf.converged)\n"
    )
    """What ``chemrefine scaffold`` writes for a missing ``stepN.py`` — see
    :attr:`~chemrefine.engines.api.TemplateDriven.template_starter`; ``$OUTPUT_CONTRACT``
    becomes the comment naming this engine's output fields."""
    preflight_refuses: ClassVar[str] = (
        "a step naming no level of theory (`basis`, and `xc` under `method: dft`), the one "
        "engine that would otherwise compute at defaults nobody chose"
    )

    def energy_recipe(
        self, method: str, basis: str, *, symbols: tuple[str, ...] = ()
    ) -> tuple[dict[str, object], str]:
        """Build a CPU single point for a validated geometry in extra.geometry_angstrom.

        This convenience interface accepts named methods and bundled orbital bases.
        The caller supplies coordinates and thread count before rendering.
        """
        if type(method) is not str or method.lower() not in {"hf", "pbe", "pbe0", "b3lyp"}:
            raise ConfigError("Choose HF, PBE, PBE0 or B3LYP for a PySCF energy.")
        if type(basis) is not str or basis.lower() not in _ENERGY_BASES:
            raise ConfigError("Unsupported PySCF energy basis. Choose a bundled basis name.")
        # These def2 bases require a core potential beyond krypton. This
        # all-electron recipe must never silently omit that part of the model.
        if basis.lower().startswith("def2-") and any(atomic_numbers[s] > 36 for s in symbols):
            raise ConfigError("Use an explicit workflow with a core potential for this def2 basis.")
        name = method.lower()
        options: dict[str, object] = {
            "method": "hf" if name == "hf" else "dft",
            "basis": basis.lower(),
            "device": "cpu",
            "gpu": False,
            "df": False,
        }
        if name != "hf":
            options["xc"] = name
        return self.options_cls.from_raw(options).model_dump(exclude_unset=True), _ENERGY_TEMPLATE

    def study_recipe(
        self, method: str, basis: str, *, symbols: tuple[str, ...], dielectric: float | None
    ) -> tuple[dict[str, object], str]:
        """Generate one fixed-geometry CPU study with an optional ddCOSMO dielectric."""
        options, template = self.energy_recipe(method, basis, symbols=symbols)
        # A saved study can be edited before launch. Its actual per-job geometry
        # must follow the chosen XYZ, never a second copy embedded in the YAML.
        geometry = 'atom=options["extra"]["geometry_angstrom"]'
        if template.count(geometry) != 1:
            raise ConfigError("The solvent study needs a verified geometry template.")
        template = template.replace(geometry, 'atom="$XYZ_PATH"')
        if dielectric is None:
            return options, template
        if type(dielectric) not in (int, float) or not 1.0 < dielectric <= 1e6:
            raise ConfigError("Use a finite relative permittivity above one and at most 1,000,000.")
        marker = "energy_hartree = mf.kernel()"
        if template.count(marker) != 1:
            raise ConfigError("The single-point template cannot apply the solvent model.")
        setup = (
            "from pyscf import solvent\n"
            "mf = solvent.ddCOSMO(mf)\n"
            'mf.with_solvent.eps = options["extra"]["dielectric"]\n'
        )
        return {**options, "extra": {"dielectric": dielectric}}, template.replace(
            marker, setup + marker
        )

    calculation_operations: ClassVar[tuple[str, ...]] = (
        "energy",
        "gradient",
        "optimize",
        "frequencies",
    )

    def calculation_recipe(
        self,
        operation: str,
        method: str,
        basis: str,
        *,
        symbols: tuple[str, ...],
        multiplicity: int,
    ) -> tuple[dict[str, object], str]:
        """Build one CPU recipe for a validated, isolated molecular geometry."""
        if type(operation) is not str or operation not in self.calculation_operations:
            raise ConfigError("Unknown PySCF calculation operation.")
        if type(multiplicity) is not int or multiplicity < 1:
            raise ConfigError("A positive integer spin multiplicity is required.")
        if not symbols or any(not atomic_numbers.get(s) for s in symbols):
            raise ConfigError("Expected a nonempty sequence of chemical symbols.")
        if operation in ("optimize", "frequencies") and len(symbols) < 2:
            raise ConfigError("Optimization and frequencies need at least two atoms.")
        options, template = self.energy_recipe(method, basis, symbols=symbols)
        if operation == "energy":
            return options, template
        return options, DERIVATIVE_TEMPLATE.replace("@OPERATION@", operation)

    def check_step(self, step_cfg: StepConfig, *, charge: int, multiplicity: int) -> None:
        """Refuse a step that names no level of theory, before anything runs.

        A direct pyscf step names its level of theory in its options, so one that omits
        ``basis`` (or ``xc`` under ``method: dft``) is refused rather than rendered with
        defaults into ``$BASIS``/``$XC`` — a level the user never chose. The rule is
        :meth:`~chemrefine.engines.pyscf.options.PyscfOptions.require_level_of_theory`,
        shared with the ExtOpt engine's strict read; asked through the preflight hook
        rather than a strict validation because the script engines read leniently by
        documented design — a ``step{N}.py`` may carry knobs no model declares, and
        rendering must not fail over them. ``charge`` / ``multiplicity`` are unread —
        the signature is the capability's.
        """
        self.options_cls.require_level_of_theory(step_cfg.options)
