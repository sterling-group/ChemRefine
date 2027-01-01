"""Portable result checks use synthetic reports and the bundled geometry only."""

import os
from types import SimpleNamespace

import pytest

from chemrefine import _portable_result, workflows
from chemrefine._portable_result import read_result
from chemrefine.errors import ConfigError

_HEADER = "Step,Energy type,Energy (Hartree)\n"
_ROW = "1,electronic,-76.27200096\n"


@pytest.fixture
def study(tmp_path):
    """One collected reference result rounded to eight decimal places."""
    (tmp_path / "step1.xyz").write_bytes(workflows.water_inputs()["step1.xyz"].encode())
    (tmp_path / "outputs").mkdir()
    (tmp_path / "outputs/steps.csv").write_text(_HEADER + _ROW, encoding="utf-8")
    return tmp_path


def test_water_matches_energy_without_claiming_convergence(study):
    report = read_result(study, water=True)
    assert report.folder == study and report.rows == 1
    assert report.energy_hartree == -76.27200096
    assert report.reference_hartree == -76.27200096169335
    error = abs(report.energy_hartree - report.reference_hartree)
    assert report.absolute_difference_hartree == error
    assert report.tolerance_hartree == 1e-6
    assert report.agrees is True and report.converged is None


def test_water_accepts_scientific_notation(study):
    (study / "outputs/steps.csv").write_text(_HEADER + "1,electronic, -7.627200096E+1 \n")
    assert read_result(study, water=True).agrees is True


def test_water_disagreement_is_preserved(study):
    (study / "outputs/steps.csv").write_text(_HEADER + "1,electronic,-75\n")
    report = read_result(study, water=True)
    assert report.energy_hartree == -75 and report.agrees is False


def test_changed_water_geometry_is_rejected(study):
    shape = study / "step1.xyz"
    shape.write_bytes(shape.read_bytes().replace(b"0.1173", b"0.1174"))
    with pytest.raises(ConfigError, match="geometry"):
        read_result(study, water=True)


def test_generic_workflow_never_implies_reference_or_selects_last_row(study):
    (study / "step1.xyz").unlink()
    report = read_result(study, water=False)
    assert report.energy_hartree == -76.27200096
    assert report.agrees is report.reference_hartree is report.converged is None
    table = study / "outputs/steps.csv"
    table.write_text(_HEADER + _ROW + "2,gibbs,-99\n")
    report = read_result(study, water=False)
    assert report.rows == 2 and report.energy_hartree is None


@pytest.mark.parametrize(
    "table",
    [
        _HEADER,
        _HEADER + _ROW * 2,
        _HEADER + "2,electronic,-76\n",
        _HEADER + "1,gibbs,-76\n",
        _HEADER + "1,electronic,nan\n",
        _HEADER + "1,electronic,-7_6.27200096\n",
        _HEADER + "1,electronic,inf\n",
        _HEADER + "1,electronic,1e999\n",
        _HEADER + "1,electronic,\n",
        _HEADER + "1,electronic\n",
        _HEADER + '1,electronic,"-76\n',
        _HEADER + "1,electronic,-76,extra\n",
        "Wrong,Energy type,Energy (Hartree)\n" + _ROW,
        "Step,Step,Energy type,Energy (Hartree)\n0,1,electronic,-76\n",
    ],
)
def test_invalid_reference_table(study, table):
    (study / "outputs/steps.csv").write_text(table)
    with pytest.raises(ConfigError, match=r"steps\.csv"):
        read_result(study, water=True)


def test_unavailable_and_oversized_table(study):
    table = study / "outputs/steps.csv"
    table.unlink()
    with pytest.raises(ConfigError, match=r"steps\.csv"):
        read_result(study, water=False)
    with table.open("wb") as stream:
        stream.truncate(16 * 1024**2 + 1)
    with pytest.raises(ConfigError, match="16 MiB"):
        read_result(study, water=False)


def test_table_size_changed_during_read(study, monkeypatch):
    original = os.fstat

    def shortened(fd):
        info = original(fd)
        return SimpleNamespace(st_size=info.st_size - 1, st_mode=info.st_mode, st_nlink=1)

    monkeypatch.setattr(_portable_result.os, "fstat", shortened)
    with pytest.raises(ConfigError, match=r"steps\.csv"):
        read_result(study, water=False)


def _runlog(study, text):
    """Create only the canonical reference runlog."""
    path = study / "outputs/step1/0/step1_0.runlog"
    path.parent.mkdir(parents=True)
    path.write_text(text, encoding="utf-8")


def test_only_sealed_water_uses_matching_runlog(study):
    _runlog(study, "Start\nconverged SCF energy = -76.2720009616933\nEnd\n")
    assert read_result(study, water=True).converged is True
    assert read_result(study, water=False).converged is None


def test_embedded_text_is_not_a_verdict(study):
    _runlog(study, "example: converged SCF energy = -76.27200096\n")
    assert read_result(study, water=True).converged is None


@pytest.mark.parametrize(
    "text",
    [
        "SCF not converged.\n",
        "converged SCF energy = -76.27200093\n",
        "converged SCF energy = nan\n",
        "converged SCF energy = -76.27200096\n" * 2,
        "converged SCF energy = -76.27200096\nSCF not converged.\n",
    ],
)
def test_unusable_or_conflicting_water_verdict(study, text):
    _runlog(study, text)
    with pytest.raises(ConfigError, match="SCF"):
        read_result(study, water=True)
