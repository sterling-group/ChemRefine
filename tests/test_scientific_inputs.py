"""The scientific reader retains per-row evidence before any job serialization."""

from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from chemrefine import io
from chemrefine.scientific.inputs import Frame, read_frames, source_digests

_WATER = "3\nwater\nO 0.000000069 0 0\nH 0 0 1\nH 0 1 0\n"
_PROPS = "Properties=species:S:1:pos:R:3"
_CELL = 'Lattice="5.6 0 0 0.2 5.6 0 0 0 18"'
_LABELS = (
    f"3\n{_PROPS}:atom_id:S:1:isotope:I:1:origin_group:I:1 "
    f'{_CELL} pbc="T T F" source_tag="frame-A" net_charge=0 multiplicity=1\n'
    "O 0.000000069 0 0 001 16 1\nH 0 0 1 hB 2 1\nH 0 1 0 hC 1 1\n"
)


def _input(path: Path, text: str) -> Path:
    path.write_bytes(text.encode())
    return path


def test_extended_xyz_preserves_declared_rows_and_boundary(tmp_path: Path):
    raw = _LABELS.replace("\n", "\r\n")
    source = _input(tmp_path / "hdo.extxyz", raw)
    (frame,) = read_frames(source)
    assert frame.source == "hdo.extxyz"
    assert frame.source_format == "extxyz"
    assert frame.source_digest == hashlib.sha256(raw.encode()).hexdigest()
    assert frame.source_index == 0
    assert frame.authored_atom_ids
    assert frame.atom_ids == ("001", "hB", "hC")
    assert frame.symbols == ("O", "H", "H")
    assert frame.positions_angstrom[0][0] == 0.000000069
    assert frame.comment == raw.splitlines()[1]
    assert frame.isotopes == (16, 2, 1)
    assert frame.origin_groups == ("1", "1", "1")
    assert frame.pbc == (True, True, False)
    assert frame.cell_angstrom == ((5.6, 0, 0), (0.2, 5.6, 0), (0, 0, 18))
    assert (frame.charge, frame.multiplicity) == (0, 1)
    atoms = frame.as_atoms()
    assert atoms.arrays["atom_id"].tolist() == list(frame.atom_ids)
    assert atoms.arrays["isotope"].tolist() == [16, 2, 1]
    assert atoms.arrays["origin_group"].tolist() == ["1"] * 3
    assert atoms.pbc.tolist() == [True, True, False]
    np.testing.assert_equal(atoms.cell.array, np.asarray(frame.cell_angstrom))
    atoms.positions[:] = 0
    atoms.arrays["atom_id"][:] = "x"
    assert frame.as_atoms().arrays["atom_id"][1] == "hB"
    assert frame.as_atoms().positions[0, 0] == 0.000000069
    assert Frame.model_validate_json(frame.model_dump_json()) == frame
    with pytest.raises(ValueError, match="periodic"):
        frame.require_isolated(charge=0, multiplicity=1)


def test_isolated_ids_in_alternative_column_order(tmp_path: Path):
    text = (
        "2\nProperties=id:I:1:pos:R:3:species:S:1 units=Å charge=0 multiplicity=1 "
        f'{_CELL} pbc="F F F"\n'
        "0002 0 0 0 H\n4294967310 0 0 0.7 H\n"
    )
    (frame,) = read_frames(_input(tmp_path / "test.xyz", text))
    assert frame.atom_ids == ("0002", "4294967310")
    assert frame.positions_angstrom[1] == (0, 0, 0.7)
    frame.require_isolated(charge=0, multiplicity=1)
    with pytest.raises(ValueError, match="source charge"):
        frame.require_isolated(charge=1, multiplicity=2)
    with pytest.raises(ValueError, match="source 1"):
        frame.require_isolated(charge=0, multiplicity=3)


def test_quoted_atom_id_retains_the_full_label(tmp_path: Path):
    text = f'1\n{_PROPS}:atom_id:S:1\nO 0 0 0 "site 001"\n'
    (frame,) = read_frames(_input(tmp_path / "quoted.extxyz", text))
    assert frame.atom_ids == ("site 001",)


def test_coincident_after_rendering_even_for_different_elements(tmp_path: Path):
    text = "2\nnear\nC -0.0000001 0 0\nO 0.0000001 0 0\n"
    (frame,) = read_frames(_input(tmp_path / "overlap.xyz", text))
    assert frame.positions_angstrom[0] != frame.positions_angstrom[1]
    with pytest.raises(ValueError, match="coincident"):
        frame.require_isolated(charge=0, multiplicity=1)


def test_directory_ordinals_and_relocation(tmp_path: Path):
    d = tmp_path / "before"
    d.mkdir()
    _input(d / "x10.xyz", _WATER)
    _input(d / "x2.xyz", _WATER + "\n" + _WATER + "\n")
    _input(d / "x1.xyz", _WATER)
    _input(d / "ignore.txt", "")
    frames = read_frames(d)
    assert [f.source for f in frames] == ["x1.xyz", "x2.xyz", "x2.xyz", "x10.xyz"]
    assert [f.source_index for f in frames] == [0, 0, 1, 0]
    assert [f.structure_id for f in frames] == ["0", "1", "2", "3"]
    assert all(not f.authored_atom_ids for f in frames)
    assert len({i for f in frames for i in f.atom_ids}) == 12
    assert frames[0].charge is frames[0].multiplicity is None
    assert frames[0].pbc == (False, False, False)
    assert frames[0].cell_angstrom is None
    frames[0].require_isolated(charge=0, multiplicity=1)
    with pytest.raises(ValueError, match="electron count"):
        frames[0].require_isolated(charge=0, multiplicity=2)
    with pytest.raises(ValueError, match="integers"):
        frames[0].require_isolated(charge=False, multiplicity=1)
    digests = source_digests(d)
    assert digests == {f.source: f.source_digest for f in frames}
    moved = d.rename(tmp_path / "after")
    assert frames == read_frames(moved)
    assert digests == source_digests(moved)
    _input(moved / "x1.xyz", _WATER.replace("water", "new comment"))
    assert source_digests(moved) != digests
    assert read_frames(moved)[1:] == frames[1:]


def test_smiles_captures_maps_charge_isotopes_before_rounding(tmp_path: Path, monkeypatch):
    raw = "\ufeffname,smiles\nwater,O\n\nblank, \nion,[NH4+:5]\nlabel,[2H]O[H]\n"
    source = _input(tmp_path / "molecules.csv", raw)
    water, ion, hdo = read_frames(source)
    assert (water.source_index, ion.source_index, hdo.source_index) == (0, 3, 4)
    assert (water.structure_id, ion.structure_id, hdo.structure_id) == ("0", "1", "2")
    assert water.source_format == "smiles" and water.smiles == "O"
    assert len(set(water.atom_ids)) == 3
    assert not water.authored_atom_ids
    assert water.symbols == ("O", "H", "H")
    assert water.added_hydrogens == (False, True, True)
    assert water.origin_groups == ("0", "0", "0")
    legacy = io.embed_smiles("O")
    assert water.positions_angstrom == tuple(row[1:] for row in legacy)
    assert io.plain_xyz_text(water.as_atoms()) == io.plain_xyz_text(legacy)
    assert ion.charge == 1 and ion.multiplicity is None
    assert ion.atom_maps == (5, 0, 0, 0, 0)
    assert ion.formal_charges == (1, 0, 0, 0, 0)
    assert ion.as_atoms().arrays["atom_map"].tolist() == [5, 0, 0, 0, 0]
    ion.require_isolated(charge=1, multiplicity=1)
    with pytest.raises(ValueError, match="charge"):
        ion.require_isolated(charge=0, multiplicity=1)
    assert hdo.isotopes == (2, 0, 0)
    assert hdo.added_hydrogens == (False, False, False)
    with pytest.raises(ValueError, match="isotope"):
        hdo.require_isolated(charge=0, multiplicity=1)
    monkeypatch.setattr(io, "embed_smiles_molecule", lambda *_a, **_kw: pytest.fail("re-embedded"))
    assert source_digests(source) == {source.name: water.source_digest}
    assert list(tmp_path.iterdir()) == [source]


def test_explicit_h_maps_are_from_the_one_unrounded_conformer(tmp_path: Path):
    from rdkit import Chem

    source = _input(tmp_path / "mapped.csv", "smiles\n[H:5][O:12][H:8]\n")
    with (
        patch.object(Chem, "MolFromSmiles", wraps=Chem.MolFromSmiles) as parse,
        patch.object(io, "plain_xyz_text", side_effect=AssertionError("premature XYZ rendering")),
    ):
        (frame,) = read_frames(source)
    assert parse.call_count == 1
    assert frame.symbols == ("H", "O", "H")
    assert frame.atom_maps == (5, 12, 8)
    assert frame.added_hydrogens == (False, False, False)
    assert any(c != round(c, 6) for row in frame.positions_angstrom for c in row)
    assert Frame.model_validate_json(frame.model_dump_json()) == frame
    # The coordinate-only API still uses the original parser's hydrogen folding.
    assert [s for s, *_ in io.embed_smiles("[H:5][O:12][H:8]")] == ["O", "H", "H"]


@pytest.mark.parametrize("column", ["charge", "net_charge", " Charge "])
def test_csv_state_is_checked_and_retained(tmp_path: Path, column):
    path = _input(
        tmp_path / "states.csv",
        f"smiles,{column},multiplicity\n[NH4+],+1,1\nO,,\n[Cl-],-1,1\n",
    )
    ammonium, water, chloride = read_frames(path)
    assert (ammonium.charge, ammonium.multiplicity) == (1, 1)
    assert (water.charge, water.multiplicity) == (0, None)
    assert (chloride.charge, chloride.multiplicity) == (-1, 1)
    ammonium.require_isolated(charge=1, multiplicity=1)
    with pytest.raises(ValueError, match="multiplicity conflicts"):
        ammonium.require_isolated(charge=1, multiplicity=3)


def test_mass_is_independent_of_isotope_and_prevents_plain_render(tmp_path: Path):
    text = f"1\n{_PROPS}:mass:R:1\nH 0 0 0 2.014\n"
    (frame,) = read_frames(_input(tmp_path / "mass.xyz", text))
    assert frame.isotopes is None
    assert frame.as_atoms().get_masses().tolist() == [2.014]
    with pytest.raises(ValueError, match="masses"):
        frame.require_isolated(charge=0, multiplicity=2)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "no molecular frames"),
        ("1\ncomment\n", "incomplete"),
        ("0\nempty\n", "empty XYZ"),
        ("1\n\nX 0 0 0\n", "element"),
        ("1\n\nH nan 0 0\n", "finite"),
        ("1\nunits=bohr\nH 0 0 0\n", "units"),
        ("1\nUnits=bohr\nH 0 0 0\n", "unrecognized"),
        ("1\ncharge=1 charge=0\nH 0 0 0\n", "ambiguous"),
        ("1\npbc=T pbc=F\nH 0 0 0\n", "ambiguous"),
        ("1\ncharge=1 net_charge=0\nH 0 0 0\n", "ambiguous"),
        ("1\ncharge=0.5\nH 0 0 0\n", "invalid charge"),
        ("1\npbc=T\nH 0 0 0\n", "independent cell"),
        ('1\nLattice="1 0 0 2 0 0 0 0 3"\nH 0 0 0\n', "independent cell"),
        ("1\nProperties=species:S:1:pos:R\nH 0 0 0\n", "declaration"),
        ("1\n\nH 0 0 0 hidden\n", "declared columns"),
        (f"1\n{_PROPS}:id:S:1:atom_id:S:1\nH 0 0 0 x y\n", "ambiguous"),
        (f'1\n{_PROPS}:id:S:1\nH 0 0 0 ""\n', "nonblank"),
        (f'2\n{_PROPS}:id:S:1\nH 0 0 0 "001"\nH 0 0 1 001\n', "unique"),
        (f"1\n{_PROPS}:atom_id:S:2\nH 0 0 0 x y\n", "unsupported"),
        (f"1\n{_PROPS}:mass:R:1\nH 0 0 0 0\n", "positive"),
        (f"1\n{_PROPS}:isotope:I:1\nH 0 0 0 -1\n", "isotope"),
        (_LABELS.replace("hC", "hB"), "unique"),
    ],
)
def test_malformed_or_ambiguous_xyz(tmp_path: Path, text, message):
    with pytest.raises(ValueError, match=message):
        read_frames(_input(tmp_path / "bad.xyz", text))


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("name\nO\n", "smiles column"),
        ("smiles,smiles\nO,O\n", "smiles column"),
        ("smiles\nO,O\n", "column count"),
        ('smiles\n"O\n', "unexpected end"),
        ("smiles\nO\nnot_a_molecule\n", "row 1"),
        ("smiles\n[CH3:7][CH3:7]\n", "unique"),
        ("smiles,charge\n[NH4+],0\n", "charge conflicts"),
        ("smiles,net_charge\nO,1\n", "charge conflicts"),
        ("smiles,charge,net_charge\nO,0,1\n", "ambiguous"),
        ("smiles,multiplicity,Multiplicity\nO,1,3\n", "ambiguous"),
        ("smiles,charge\nO,0.0\n", "integer charge"),
        ("smiles,multiplicity\nO,true\n", "integer multiplicity"),
        ("smiles,multiplicity\nO,0\n", "multiplicity"),
        ("smiles,multiplicity\nO,2\n", "electron count"),
    ],
)
def test_malformed_or_ambiguous_csv(tmp_path: Path, text, message):
    with pytest.raises(ValueError, match=message):
        read_frames(_input(tmp_path / "bad.csv", text))


def test_empty_directory_or_unsupported_input(tmp_path: Path):
    with pytest.raises(ValueError, match=r"no \.xyz"):
        read_frames(tmp_path)
    with pytest.raises(ValueError, match="expected XYZ"):
        read_frames(tmp_path / "geometry.sdf")


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"source": "../wrong.xyz"}, "basename"),
        ({"atom_ids": ("a", "b")}, "one entry"),
        ({"formal_charges": (1, 0, 0), "charge": 0}, "sum"),
        ({"added_hydrogens": (True, False, False)}, "only a hydrogen"),
        ({"positions_angstrom": ((0, 0, 0),)}, "one entry"),
        ({"charge": True}, "integer"),
        ({"atom_ids": ("a", "b", " ")}, "nonblank"),
        ({"atom_ids": ("O", "H", "H\x00")}, "NUL"),
        ({"origin_groups": ("host", "guest", "guest\x00")}, "NUL"),
    ],
)
def test_recheck_loaded_frame(tmp_path: Path, changes, message):
    (frame,) = read_frames(_input(tmp_path / "water.xyz", _WATER))
    with pytest.raises(ValueError, match=message):
        Frame.model_validate({**frame.model_dump(), **changes})


def test_incomplete_second_xyz_frame_after_blank_lines():
    from chemrefine.scientific.inputs import iter_frames

    frames = iter_frames("partial.xyz", b"1\nfirst\nH 0 0 0\n\n\n2\nsecond\nH 0 0 0\n")
    assert next(frames).source_index == 0
    with pytest.raises(ValueError, match="incomplete or empty XYZ frame 1"):
        next(frames)


@pytest.mark.parametrize("label", ["unit", "units"])
def test_xyz_units_are_checked_even_for_a_single_atom(label):
    from chemrefine.scientific.inputs import iter_frames

    def parse(value):
        return next(iter_frames("seed.xyz", f"1\n{label}={value}\nH 1.5 -2.25 0.75\n".encode()))

    for unit in ("angstrom", "Å"):
        assert parse(unit).positions_angstrom == ((1.5, -2.25, 0.75),)
    with pytest.raises(ValueError, match="unsupported XYZ units"):
        parse("bohr")
    other = "units" if label == "unit" else "unit"
    with pytest.raises(ValueError, match="ambiguous XYZ header"):
        parse(f"angstrom {other}=angstrom")
