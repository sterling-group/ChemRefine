"""Numerical result validation, using synthetic calculations and no engines."""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import yaml
from pydantic import ValidationError

from chemrefine import calculation_data as data
from chemrefine.errors import ConfigError

_PATH = Path("outputs/step1/0/calculation.json")
_SYMBOLS = ("H", "H")
_POS = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.7401234567891234))
_ZERO = (0.0, 0.0, 0.0)
_ENERGY = -1.123456789012345
_MODE = ((0.0, 0.0, -0.7), (0.0, 0.0, 0.7))


def _report(operation="gradient", positions=_POS, symbols=_SYMBOLS):
    row = {
        "operation": operation,
        "symbols": symbols,
        "positions_angstrom": positions,
        "energy_hartree": _ENERGY,
        "converged": True,
        "gradient_hartree_per_bohr": [_ZERO] * len(symbols),
        "engine_version": "2.15.1",
    }
    if operation == "optimize":
        row["steps"] = 7
    if operation == "frequencies":
        row.update(frequencies_cm1=[-480.0], normal_modes=[_MODE])
    return row


def _write(folder, row):
    path = folder / _PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(row))
    return path


def _load(folder, operation="gradient", **overrides):
    options = {"symbols": _SYMBOLS, "positions_angstrom": _POS, "energy_hartree": _ENERGY}
    return data.load_data(folder, operation=operation, **{**options, **overrides})


@pytest.mark.parametrize("operation", ["gradient", "optimize", "frequencies"])
def test_immutable_numeric_rows_roundtrip(tmp_path, operation):
    row = _report(operation)
    if operation == "optimize":
        row["positions_angstrom"] = (_ZERO, (0.0, 0.0, 0.79))
    _write(tmp_path, row)
    result = _load(tmp_path, operation)
    assert result.operation == operation and result.symbols == _SYMBOLS
    assert result.positions_angstrom == row["positions_angstrom"]
    assert result.gradient_hartree_per_bohr == (_ZERO, _ZERO)
    assert result.model_dump(mode="json") == json.loads(json.dumps(row))
    assert data.CalculationData.model_validate_json(result.model_dump_json()) == result
    with pytest.raises(ValidationError):
        result.converged = False
    if operation == "frequencies":
        assert result.frequencies_cm1 == (-480.0,) and result.normal_modes == (_MODE,)


@pytest.mark.parametrize(
    "change",
    [
        {"operation": "frequencies"},
        {"operation": "unexpected"},
        {"symbols": ["H", "He"]},
        {"symbols": ["X", "X"]},
        {"positions_angstrom": [_ZERO]},
        {"positions_angstrom": [_ZERO, _ZERO]},
        {"positions_angstrom": [_ZERO, (0.0, 0.0, 0.74)]},
        {"energy_hartree": _ENERGY + 1e-9},
        {"energy_hartree": "-1.1"},
        {"converged": False},
        {"converged": 1},
        {"steps": None},
        {"engine_version": "path/private"},
        {"details": {}},
        {"gradient_hartree_per_bohr": [_ZERO]},
        {"gradient_hartree_per_bohr": [[0, 1], _ZERO]},
        {"gradient_hartree_per_bohr": [_ZERO, [1, 2, 3, 4]]},
        {"gradient_hartree_per_bohr": [[True, 0, 0], _ZERO]},
        {"gradient_hartree_per_bohr": [[0, 0, float("inf")], _ZERO]},
        {"positions_angstrom": [[0, 0, float("nan")], _ZERO]},
    ],
)
def test_conflicting_or_nonfinite_records_are_rejected(tmp_path, change):
    _write(tmp_path, {**_report(), **change})
    with pytest.raises(ConfigError):
        _load(tmp_path)


def test_gradient_preserves_mixed_atom_order_sign_and_axes(tmp_path):
    symbols = ("H", "F")
    positions = ((-0.12, 0.23, 0.37), (0.78, -0.04, 0.19))
    gradient = ((0.03, -0.009, -0.006), (-0.03, 0.009, 0.006))
    report = _report(symbols=symbols, positions=positions)
    report["gradient_hartree_per_bohr"] = gradient
    _write(tmp_path, report)
    result = _load(tmp_path, symbols=symbols, positions_angstrom=positions)
    assert result.symbols == symbols and result.positions_angstrom == positions
    assert result.gradient_hartree_per_bohr == gradient
    encoded = result.model_dump_json()
    assert json.loads(encoded)["gradient_hartree_per_bohr"] == [list(row) for row in gradient]
    assert data.CalculationData.model_validate_json(encoded) == result
    for change in ({"symbols": symbols[::-1]}, {"positions_angstrom": positions[::-1]}):
        _write(tmp_path, {**report, **change})
        with pytest.raises(ConfigError):
            _load(tmp_path, symbols=symbols, positions_angstrom=positions)


def test_identity_and_operation_must_match_even_for_valid_reports(tmp_path):
    _write(tmp_path, _report("gradient", symbols=("C", "H")))
    with pytest.raises(ConfigError):
        _load(tmp_path, symbols=("H", "C"))
    _write(tmp_path, _report())
    with pytest.raises(ConfigError):
        _load(tmp_path, "optimize")
    assert _load(tmp_path, energy_hartree=_ENERGY + 1e-12).converged


@pytest.mark.parametrize("steps", [-1, 101, 1.5, None, False])
def test_invalid_optimization_step_count(tmp_path, steps):
    _write(tmp_path, {**_report("optimize"), "steps": steps})
    with pytest.raises(ConfigError):
        _load(tmp_path, "optimize")


def test_checks_atomic_gradient_norm_and_requested_limits(tmp_path):
    report = _report("optimize")
    report["gradient_hartree_per_bohr"] = [_ZERO, (0.00025, 0.00025, 0.0)]
    _write(tmp_path, report)
    with pytest.raises(ConfigError):
        _load(tmp_path, "optimize")
    assert _load(tmp_path, "optimize", max_steps=7, gradient_tolerance=0.0004).steps == 7
    with pytest.raises(ConfigError):
        _load(tmp_path, "optimize", max_steps=6, gradient_tolerance=0.0004)
    _write(tmp_path, {**_report("optimize"), "steps": 0})
    assert _load(tmp_path, "optimize").steps == 0
    for bad in (0, True, float("nan"), float("inf")):
        with pytest.raises(ConfigError):
            _load(tmp_path, "optimize", gradient_tolerance=bad)


@pytest.mark.parametrize(
    "changes",
    [
        {"frequencies_cm1": None},
        {"normal_modes": None},
        {"frequencies_cm1": [1.0, 2.0]},
        {"normal_modes": [(_ZERO, _ZERO)]},
        {"normal_modes": [(_ZERO,)]},
        {"normal_modes": [_MODE, _MODE]},
        {"frequencies_cm1": [float("nan")]},
        {"normal_modes": [(_ZERO, (float("inf"), 0, 0))]},
    ],
)
def test_inconsistent_vibrational_evidence(tmp_path, changes):
    _write(tmp_path, {**_report("frequencies"), **changes})
    with pytest.raises(ConfigError):
        _load(tmp_path, "frequencies")


@pytest.mark.parametrize("offset,count", [(0.0, 4), (1e-6, 4), (0.7, 3)])
def test_linear_and_bent_triatomics_have_different_counts(tmp_path, offset, count):
    positions = ((1.0, 2.0, 3.0), (2.0, 3.0, 4.0), (3.0, 4.0, 5.0 + offset))
    symbols = ("O", "C", "O")
    report = _report("frequencies", positions, symbols)
    for n in (count, 7 - count):
        report.update(frequencies_cm1=[-23.0] * n, normal_modes=[(*_MODE, _ZERO)] * n)
        _write(tmp_path, report)
        if n == count:
            assert _load(tmp_path, "frequencies", symbols=symbols, positions_angstrom=positions)
        else:
            with pytest.raises(ConfigError):
                _load(tmp_path, "frequencies", symbols=symbols, positions_angstrom=positions)


def test_monoatomic_vibrations_are_invalid(tmp_path):
    _write(tmp_path, _report("frequencies", (_ZERO,), ("He",)))
    with pytest.raises(ConfigError):
        _load(tmp_path, "frequencies", symbols=("He",), positions_angstrom=(_ZERO,))


def test_size_limit_is_checked_before_decoding_the_report(tmp_path, monkeypatch):
    raw = json.dumps(_report()).encode()
    path = _write(tmp_path, _report())
    decoder = Mock(wraps=data.compute.decode_object)
    monkeypatch.setattr(data.compute, "decode_object", decoder)
    path.write_bytes(raw.ljust(1024**2))
    assert _load(tmp_path).energy_hartree == _ENERGY
    assert decoder.call_count == 1
    path.write_bytes(raw.ljust(1024**2 + 1))
    with pytest.raises(ConfigError):
        _load(tmp_path)
    assert decoder.call_count == 1


def test_requires_bounded_unique_regular_file_and_safe_parents(tmp_path):
    with pytest.raises(ConfigError):
        _load(tmp_path)
    path = _write(tmp_path, _report())
    body = path.read_bytes()
    for invalid in (b'{"converged":true,' + body[1:], body + b" " * 1024**2, b"[]", b"\xff"):
        path.write_bytes(invalid)
        with pytest.raises(ConfigError):
            _load(tmp_path)
    path.write_bytes(body)
    link = tmp_path / "linked"
    link.hardlink_to(path)
    with pytest.raises(ConfigError):
        _load(tmp_path)
    link.unlink()
    path.parent.rename(tmp_path / "elsewhere")
    path.parent.symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    with pytest.raises(ConfigError):
        _load(tmp_path)


def test_read_rejects_file_length_change(tmp_path, monkeypatch):
    path = _write(tmp_path, _report())
    original = data.input_tree.file

    @contextmanager
    def shortened(parent, name):
        with original(parent, name) as stream:
            yield SimpleNamespace(fileno=stream.fileno, read=lambda n: path.read_bytes()[:-1])

    monkeypatch.setattr(data.input_tree, "file", shortened)
    with pytest.raises(ConfigError):
        _load(tmp_path)


def _study(folder, operation):
    _write(folder, _report(operation))
    extra: dict[str, Any] = {"geometry_angstrom": list(zip(_SYMBOLS, _POS, strict=True))}
    if operation == "optimize":
        extra.update(max_steps=7, gradient_tolerance=0.0003)
    step = {"step": 1, "operation": operation, "engine": "pyscf", "options": {"extra": extra}}
    raw = {"input": "step1.xyz", "dispatch": "local", "steps": [step]}
    (folder / "input.yaml").write_text(yaml.safe_dump(raw))
    (folder / "step1.xyz").write_text(f"2\n\nH 0 0 0\nH 0 0 {_POS[1][2]}\n")
    return raw


@pytest.mark.parametrize("operation", ["gradient", "optimize", "frequencies"])
def test_study_matches_exact_geometry_and_settings(tmp_path, operation):
    _study(tmp_path, operation)
    assert data.load_study_data(tmp_path, energy_hartree=_ENERGY) == _load(tmp_path, operation)
    (tmp_path / "step1.xyz").write_text("2\n\nH 0 0 0\nH 0 0 0.74\n")
    with pytest.raises(ConfigError):
        data.load_study_data(tmp_path, energy_hartree=_ENERGY)


def test_invalid_or_ambiguous_configuration(tmp_path):
    raw = _study(tmp_path, "optimize")
    path = tmp_path / "input.yaml"
    config = path.read_text()
    for body in (
        "input: step1.xyz\n" + config,
        "v: &x 1\nk: *x\n" + config,
        config.replace("step1.xyz", "other.xyz"),
        config.replace("max_steps: 7", "max_steps: 6"),
        config.replace("max_steps: 7", "other: 7"),
        config.replace("H", "He"),
        yaml.safe_dump({**raw, "steps": raw["steps"] * 2}),
    ):
        path.write_text(body)
        with pytest.raises(ConfigError):
            data.load_study_data(tmp_path, energy_hartree=_ENERGY)
