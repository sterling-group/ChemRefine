"""Exercise the generated worker scripts with synthetic SCF, Hessian and BFGS replies."""

import json
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from chemrefine.engines._script import render
from chemrefine.engines.api import get_engine
from chemrefine.engines.pyscf import PyscfEngine
from chemrefine.engines.pyscf.options import PyscfOptions
from chemrefine.errors import ConfigError

_SYMBOLS = ("H", "H")
_XYZ = [[0.0, 0.0, -0.37123456789123], [0.0, 0.0, 0.37123456789123]]
_GRAD = [[0.0, 0.0, -0.01], [0.0, 0.0, 0.01]]
_BOHR = 0.52917721092


def test_energy_keeps_the_original_recipe():
    engine = get_engine("pyscf")
    assert isinstance(engine, PyscfEngine)
    assert engine.calculation_operations == ("energy", "gradient", "optimize", "frequencies")
    assert engine.calculation_recipe(
        "energy", "HF", "STO-3G", symbols=_SYMBOLS, multiplicity=1
    ) == engine.energy_recipe("HF", "STO-3G", symbols=_SYMBOLS)


@pytest.mark.parametrize(
    "operation, symbols, multiplicity",
    [
        ("optimize", ("He",), 1),
        ("frequencies", ("H",), 2),
        ("gradient", (), 1),
        ("gradient", ("fake",), 1),
        ("gradient", ("Rb",), 2),
        ("gradient", _SYMBOLS, 0),
        ("gradient", _SYMBOLS, True),
        ('gradient" + user_code()', _SYMBOLS, 1),
    ],
)
def test_unusable_calculations_refused_before_rendering(operation, symbols, multiplicity):
    with pytest.raises(ConfigError):
        PyscfEngine().calculation_recipe(
            operation, "PBE0", "def2-SVP", symbols=symbols, multiplicity=multiplicity
        )


@pytest.fixture
def worker(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    state = SimpleNamespace()
    state.molecule = Mock()
    state.molecule.side_effect = lambda **kw: SimpleNamespace(**kw)
    state.solver = Mock(converged=True)
    state.solver.kernel.return_value = -1.12
    state.grad = state.solver.nuc_grad_method.return_value
    state.grad.kernel.return_value = _GRAD
    state.solver.Hessian.return_value.kernel.return_value = np.zeros((2, 2, 3, 3))

    def factory(mol, **kw):
        state.solver.mol = mol
        return state.solver

    package = SimpleNamespace(
        __version__="2.15.1",
        gto=SimpleNamespace(M=state.molecule),
        scf=SimpleNamespace(RHF=Mock(side_effect=factory), UHF=Mock(side_effect=factory)),
        dft=SimpleNamespace(KS=Mock(side_effect=factory)),
    )
    state.backend = package
    state.analysis = Mock()
    state.minimize = Mock()
    monkeypatch.setitem(sys.modules, "pyscf", package)
    monkeypatch.setitem(
        sys.modules, "pyscf.lib", SimpleNamespace(param=SimpleNamespace(BOHR=_BOHR))
    )
    monkeypatch.setitem(
        sys.modules,
        "pyscf.hessian",
        SimpleNamespace(thermo=SimpleNamespace(harmonic_analysis=state.analysis)),
    )
    monkeypatch.setitem(sys.modules, "scipy.optimize", SimpleNamespace(minimize=state.minimize))

    def calculate(operation, method="HF", multiplicity=1):
        options, template = PyscfEngine().calculation_recipe(
            operation, method, "def2-SVP", symbols=_SYMBOLS, multiplicity=multiplicity
        )
        extra: dict[str, object] = {"geometry_angstrom": list(zip(_SYMBOLS, _XYZ, strict=True))}
        if operation == "optimize":
            extra.update(max_steps=10, gradient_tolerance=1e-4)
        opts = PyscfOptions.from_raw({**options, "extra": extra})
        script = render.build_input(
            xyz_path=tmp_path / "rounded.xyz",
            template_text=template,
            output_path=tmp_path / "script.py",
            output_json_path=tmp_path / "footer.json",
            charge=multiplicity - 1,
            multiplicity=multiplicity,
            extra_vars=render.model_placeholders(opts),
        )
        assert "rounded.xyz" not in script.read_text()
        runpy.run_path(str(script))
        output = json.loads((tmp_path / "calculation.json").read_bytes())
        footer = json.loads((tmp_path / "footer.json").read_bytes())
        assert set(footer) == {
            "converged",
            "energy_hartree",
            "gradient_hartree_per_bohr",
            "positions_angstrom",
        }
        assert footer == {key: output[key] for key in footer}
        assert output["engine_version"] == "2.15.1" and output["operation"] == operation
        assert output["symbols"] == list(_SYMBOLS) and output["converged"] is True
        return output

    state.calculate = calculate
    return state


def test_full_precision_dft_gradient(worker):
    result = worker.calculate("gradient", method="PBE0")
    assert result["gradient_hartree_per_bohr"] == _GRAD
    assert result["positions_angstrom"] == _XYZ and result["energy_hartree"] == -1.12
    assert "steps" not in result and "normal_modes" not in result
    assert worker.grad.grid_response is True
    worker.backend.dft.KS.assert_called_once_with(worker.solver.mol, xc="pbe0")
    assert worker.solver.mol.unit == "Angstrom"
    assert worker.solver.mol.atom == list(zip(_SYMBOLS, _XYZ, strict=True))
    worker.minimize.assert_not_called()


def test_bfgs_uses_bohr_and_checks_the_gradient_at_the_returned_geometry(worker):
    final = np.array([0.0, 0.0, -0.7, 0.0, 0.0, 0.7])

    def optimize(objective, initial, *, method, jac, options):
        np.testing.assert_allclose(initial, np.ravel(_XYZ) / _BOHR)
        assert method == "BFGS" and jac is True and options["maxiter"] == 10
        value, gradient = objective(initial)
        assert value == -1.12
        np.testing.assert_array_equal(gradient, np.ravel(_GRAD))
        return SimpleNamespace(success=True, nit=4, x=final)

    worker.minimize.side_effect = optimize
    worker.solver.kernel.side_effect = [-1.12, -1.13]
    worker.grad.kernel.side_effect = [_GRAD, np.zeros((2, 3))]
    result = worker.calculate("optimize")
    assert result["steps"] == 4 and result["energy_hartree"] == -1.13
    assert all(call.kwargs["unit"] == "Bohr" for call in worker.molecule.call_args_list)
    np.testing.assert_allclose(result["positions_angstrom"], final.reshape(2, 3) * _BOHR)
    np.testing.assert_array_equal(result["gradient_hartree_per_bohr"], np.zeros((2, 3)))


def test_harmonic_analysis_preserves_negative_frequency_and_signed_displacements(worker):
    modes = np.array([[[0.0, 0.0, 0.7], [0.0, 0.0, -0.7]]])
    worker.analysis.return_value = {"freq_wavenumber": np.array([-58.5]), "norm_mode": modes}
    result = worker.calculate("frequencies", multiplicity=2)
    worker.backend.scf.UHF.assert_called_once_with(worker.solver.mol)
    assert worker.solver.mol.charge == worker.solver.mol.spin == 1
    assert worker.analysis.call_args.kwargs["imaginary_freq"] is False
    assert result["frequencies_cm1"] == [-58.5]
    assert result["normal_modes"] == modes.tolist()
    assert result["positions_angstrom"] == _XYZ and result["gradient_hartree_per_bohr"] == _GRAD


@pytest.mark.parametrize(
    "failure",
    ["scf", "energy", "gradient", "optimizer", "tolerance", "hessian", "frequency", "shape"],
)
def test_invalid_worker_results_never_reach_either_output(worker, failure, tmp_path):
    operation = "gradient"
    if failure == "scf":
        worker.solver.converged = False
    elif failure == "energy":
        worker.solver.kernel.return_value = float("nan")
    elif failure == "gradient":
        worker.grad.kernel.return_value = np.full((2, 3), np.inf)
    elif failure in ("optimizer", "tolerance"):
        operation = "optimize"
        worker.minimize.return_value = SimpleNamespace(
            success=failure != "optimizer", nit=3, x=np.ravel(_XYZ)
        )
        worker.grad.kernel.return_value = [[8e-5, 8e-5, 0.0], [-8e-5, -8e-5, 0.0]]
    else:
        operation = "frequencies"
        if failure == "hessian":
            worker.solver.Hessian.return_value.kernel.return_value = np.full((2, 2, 3, 3), np.nan)
        worker.analysis.return_value = {
            "freq_wavenumber": [] if failure == "frequency" else [12.0],
            "norm_mode": np.zeros((1, 6)),
        }
    with pytest.raises(RuntimeError):
        worker.calculate(operation)
    assert not (tmp_path / "calculation.json").exists()
    assert not (tmp_path / "footer.json").exists()
