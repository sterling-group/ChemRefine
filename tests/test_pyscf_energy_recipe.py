"""Single-point recipes exercise the real script renderer and a synthetic SCF solver."""

import json
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from chemrefine.config import StepConfig
from chemrefine.engines.api import get_engine
from chemrefine.engines.pyscf import PyscfEngine
from chemrefine.errors import ConfigError
from chemrefine.ids import StepTemplate
from chemrefine.state import PipelineState, StepContext

_ATOMS = [["H", [0.0, 0.0, -0.123456789012345]], ["H", [0.0, 0.0, 0.61728462535689]]]


@pytest.mark.parametrize(
    "method,basis",
    [
        ("HF", "STO-3G"),
        ("PBE", "def2-SVP"),
        ("Pbe0", "def2-TZVP"),
        ("B3LYP", "cc-pVDZ"),
        ("HF", "6-31G(d,p)"),
        ("PBE0", "aug-cc-pVTZ"),
    ],
)
def test_normalized_level_of_theory_and_explicit_cpu_options(method, basis):
    engine = get_engine("pyscf")
    assert isinstance(engine, PyscfEngine)
    options, template = engine.energy_recipe(method, basis)
    assert engine.energy_recipe(method.lower(), basis.lower()) == (options, template)
    expected = {"basis": basis.lower(), "gpu": False, "df": False, "device": "cpu", "method": "hf"}
    if method != "HF":
        expected.update(method="dft", xc=method.lower())
    assert options == expected and engine.backend_requirement(options).extra == "pyscf"
    assert template == engine.energy_recipe("PBE", "def2-svp")[1]
    assert "$XYZ_PATH" not in template and "$OUTPUT_CONTRACT" not in template


@pytest.mark.parametrize("basis", ["def2-SVP", "def2-TZVP"])
def test_all_electron_recipe_checks_every_atom_at_the_def2_boundary(basis):
    recipe = PyscfEngine().energy_recipe
    options, _ = recipe("HF", basis, symbols=("H", "Kr"))
    assert options["basis"] == basis.lower()
    with pytest.raises(ConfigError, match="core potential"):
        recipe("HF", basis, symbols=("H", "Rb"))


@pytest.mark.parametrize("field", ["method", "basis"])
@pytest.mark.parametrize(
    "value",
    [
        "",
        None,
        [],
        42,
        "../def2-svp",
        "basis.dat",
        "HF\n",
        'pbe";print(0)#',
        "$BASIS",
        "PBE0+HF",
        "custom",
    ],
)
def test_refuses_free_text_paths_and_non_string_keys(field, value):
    inputs = {"method": "hf", "basis": "sto-3g"}
    inputs[field] = value
    with pytest.raises(ConfigError):
        PyscfEngine().energy_recipe(**inputs)


@pytest.fixture
def render(tmp_path, monkeypatch):
    """Render one script through PySCF's normal option and output contracts."""
    monkeypatch.chdir(tmp_path)
    solver = Mock(converged=True)
    solver.kernel.return_value = -1.234
    package = SimpleNamespace(
        gto=SimpleNamespace(M=Mock()),
        scf=SimpleNamespace(HF=Mock(return_value=solver)),
        dft=SimpleNamespace(KS=Mock(return_value=solver)),
    )
    monkeypatch.setitem(sys.modules, "pyscf", package)
    engine = PyscfEngine()

    def prepare(method):
        options, template = engine.energy_recipe(method, "def2-SVP")
        options.update(cores=2, extra={"geometry_angstrom": _ATOMS})
        ctx = StepContext(
            step_cfg=StepConfig(step=1, engine="pyscf", operation="sp", options=options),
            step_dir=tmp_path,
            template_dir=tmp_path,
            template=tmp_path / "step1.py",
            operation="sp",
            scratch_dir=None,
            prev_state=PipelineState(),
            charge=1,
            multiplicity=2,
            max_cores=2,
            slurm_template="cpu.slurm.header",
        )
        script = tmp_path / "input.py"
        engine.build_input(
            xyz_path=tmp_path / "never-read.xyz",
            template=StepTemplate(tmp_path / "step1.py", template),
            input_path=script,
            output_path=tmp_path / "answer.json",
            ctx=ctx,
        )
        assert "never-read" not in script.read_text()
        return str(script)

    return SimpleNamespace(
        prepare=prepare, solver=solver, package=package, answer=tmp_path / "answer.json"
    )


@pytest.mark.parametrize("method", ["HF", "PBE", "PBE0", "B3LYP"])
def test_rendered_recipe_preserves_full_precision_and_reports_convergence(render, method):
    runpy.run_path(render.prepare(method))
    package = render.package
    package.gto.M.assert_called_once_with(
        atom=_ATOMS, unit="Angstrom", basis="def2-svp", charge=1, spin=1
    )
    mol = package.gto.M.return_value
    if method == "HF":
        package.scf.HF.assert_called_once_with(mol)
        package.dft.KS.assert_not_called()
    else:
        package.dft.KS.assert_called_once_with(mol, xc=method.lower())
        package.scf.HF.assert_not_called()
    render.solver.density_fit.assert_not_called()
    assert json.loads(render.answer.read_bytes()) == {"energy_hartree": -1.234, "converged": True}


@pytest.mark.parametrize("converged,energy", [(False, -1.0), (True, float("nan"))])
def test_last_iterate_or_nonfinite_energy_never_reaches_footer(render, converged, energy):
    render.solver.converged = converged
    render.solver.kernel.return_value = energy
    with pytest.raises(RuntimeError, match="converged SCF"):
        runpy.run_path(render.prepare("PBE0"))
    assert not render.answer.exists()
