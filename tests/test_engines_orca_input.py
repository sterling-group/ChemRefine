"""Tests for ORCA input file generation."""

from __future__ import annotations

from pathlib import Path

import pytest

from chemrefine.engines.orca.input import WHITESPACE_PATH_REASON, build_input, clamp_pal
from chemrefine.engines.orca.inspect import inspect_template
from chemrefine.errors import ConfigError
from chemrefine.ids import StepTemplate, require_template


def _template(tmp_path: Path, body: str) -> StepTemplate:
    """A template written and read as a step reads it (:func:`require_template`)."""
    path = tmp_path / "template.inp"
    path.write_text(body, encoding="utf-8")
    return require_template(path, label="ORCA")


def test_build_input_appends_xyzfile_directive(tmp_path: Path):
    template = _template(tmp_path, "! B3LYP def2-SVP\n%pal\n  nprocs 4\nend\n")
    out = tmp_path / "step1_structure_0.inp"
    xyz = tmp_path / "step1_structure_0.xyz"
    build_input(
        xyz_path=xyz,
        template=template,
        output_path=out,
        charge=0,
        multiplicity=1,
    )
    text = out.read_text(encoding="utf-8")
    assert "! B3LYP def2-SVP" in text
    assert "%pal" in text
    assert "%base" not in text  # ORCA defaults base to the .inp stem
    assert f"* xyzfile 0 1 {xyz}" in text


@pytest.mark.parametrize("directive", ["* xyzfile", "   * XYZFILE", "*xyzfile", "*\tXyzFile"])
def test_build_input_strips_existing_xyzfile_line(tmp_path: Path, directive: str):
    template = _template(
        tmp_path,
        f"! B3LYP def2-SVP\n{directive} 0 1 stale.xyz\n",
    )
    out = tmp_path / "step1.inp"
    xyz = tmp_path / "step1.xyz"
    build_input(
        xyz_path=xyz,
        template=template,
        output_path=out,
        charge=-1,
        multiplicity=2,
    )
    text = out.read_text(encoding="utf-8")
    assert "stale.xyz" not in text
    assert f"* xyzfile -1 2 {xyz}" in text


def test_build_input_inserts_extra_blocks_before_xyzfile(tmp_path: Path):
    template = _template(tmp_path, "! B3LYP\n")
    out = tmp_path / "step1.inp"
    xyz = tmp_path / "step1.xyz"
    extra = '%method\n  ProgExt "/path/to/wrapper.sh"\nend'
    build_input(
        xyz_path=xyz,
        template=template,
        output_path=out,
        charge=0,
        multiplicity=1,
        extra_blocks=extra,
    )
    text = out.read_text(encoding="utf-8")
    assert "ProgExt" in text
    # extra blocks must appear before the xyzfile directive
    assert text.index("ProgExt") < text.index("* xyzfile")


def test_build_input_omits_base_directive(tmp_path: Path):
    """No explicit %base — ORCA defaults the base to the .inp stem."""
    template = _template(tmp_path, "! B3LYP\n")
    out = tmp_path / "step3_0-1.inp"
    xyz = tmp_path / "step3_0-1_inp.xyz"
    build_input(
        xyz_path=xyz,
        template=template,
        output_path=out,
        charge=0,
        multiplicity=1,
    )
    assert "%base" not in out.read_text(encoding="utf-8")


def test_the_xyzfile_path_is_emitted_bare_which_is_why_whitespace_is_refused(tmp_path: Path):
    """The geometry path is the last, unquoted, whitespace-delimited token of the directive.

    This is *why* ORCA declares a whitespace reason, pinned where the emission happens: ORCA
    reads `* xyzfile` by splitting on whitespace and does not treat the filename as
    quotable, so a path with a space in it is truncated there (verified against ORCA 6.1.1 —
    `CANNOT OPEN FILE`, naming the prefix — with and without quotes around the value).

    The refusal and this line are one decision. If anyone ever changes the emission —
    quotes it, or moves to a directive that *is* quotable — this test fails and the refusal
    should be re-examined rather than left standing for a format that no longer needs it.
    """
    template = _template(tmp_path, "! B3LYP\n")
    out = tmp_path / "step1_0.inp"
    xyz = tmp_path / "step1_0_inp.xyz"
    build_input(xyz_path=xyz, template=template, output_path=out, charge=0, multiplicity=1)
    directive = next(
        line
        for line in out.read_text(encoding="utf-8").splitlines()
        if line.startswith("* xyzfile")
    )
    assert directive == f"* xyzfile 0 1 {xyz}"
    assert '"' not in directive


def test_build_input_asks_the_whitespace_rule_of_the_path_it_writes(tmp_path: Path):
    """The writer asks the rule again of the geometry path, with ORCA's own reason.

    The run asks it of the step's directory before any step runs; asked again here, at the
    moment of writing, the same rule holds for any path this writer is handed — as a
    template's rules are asked at run start and again at prepare.
    """
    spaced = tmp_path / "my outputs"
    spaced.mkdir()
    with pytest.raises(ConfigError) as refused:
        build_input(
            xyz_path=spaced / "step1_0_inp.xyz",
            template=_template(tmp_path, "! B3LYP\n"),
            output_path=tmp_path / "step1_0.inp",
            charge=0,
            multiplicity=1,
        )
    message = str(refused.value)
    assert message.startswith("the ORCA geometry path contains whitespace")
    assert WHITESPACE_PATH_REASON in message


# ---------------------------------------------------------------------------
# PAL parsing (via inspect_template — the one reader)
# ---------------------------------------------------------------------------


def test_inspect_template_reads_nprocs():
    assert inspect_template("! B3LYP def2-SVP\n%pal\n  nprocs 8\nend\n").pal == 8


def test_inspect_template_reads_inline_pal_directive():
    assert inspect_template("! B3LYP PAL4\n").pal == 4


def test_inspect_template_pal_defaults_to_one():
    assert inspect_template("! B3LYP def2-SVP\n").pal == 1


# ---------------------------------------------------------------------------
# clamp_pal
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("%pal\n  nprocs 16\nend\n", "nprocs 8"),
        ("! B3LYP PAL16\n", "PAL8"),
        ("! b3lyp pal16\n", "pal8"),  # keyword case is preserved
        ("%pal\nPAL 16\nend\n", "PAL 8"),
    ],
)
def test_clamp_pal_rewrites_every_declaration_shape(body: str, expected: str):
    """All three PAL spellings are clamped down to the budget."""
    assert expected in clamp_pal(body, 8)


def test_clamp_pal_keeps_declarations_at_or_below_budget():
    assert "nprocs 4" in clamp_pal("%pal\n  nprocs 4\nend\n", 8)
    assert "PAL8" in clamp_pal("! B3LYP PAL8\n", 8)


def test_clamp_and_inspect_agree_across_templates_with_quoted_paths_and_comments(tmp_path):
    aux = tmp_path / "PAL16.gbw"
    aux.touch()
    body = '! HF PAL3  # PAL32\n%moinp "PAL16.gbw"\n%pal nprocs 6 end\n'
    assert inspect_template(body).pal == 6
    assert inspect_template('%moinp "PAL16.gbw"\n# nprocs 24\n').pal == 1
    clamped = clamp_pal(body, 4)
    assert clamped == body.replace("nprocs 6", "nprocs 4")
    assert clamp_pal(clamped, 4) == clamped
    out = tmp_path / "job.inp"
    build_input(
        template=_template(tmp_path, body),
        xyz_path=tmp_path / "input.xyz",
        output_path=out,
        charge=0,
        multiplicity=1,
        max_pal=4,
    )
    rendered = out.read_text(encoding="utf-8")
    assert f'%moinp "{aux}"' in rendered
    assert inspect_template(rendered).pal == 4


def test_pal_ignores_quoted_hashes_and_preserves_original_line_endings():
    body = '%base "x#nprocs 99"\r\n%pal nprocs 8 end # nprocs 42\r\n! PAL12\r\n'
    assert inspect_template(body).pal == 12
    assert clamp_pal(body, 6) == (
        '%base "x#nprocs 99"\r\n%pal nprocs 6 end # nprocs 42\r\n! PAL6\r\n'
    )


def test_build_input_clamps_template_pal_to_max_pal(tmp_path: Path):
    """A template asking for more ranks than ``max_cores`` is clamped in the ``.inp``.

    The SLURM allocation and the ``%pal`` block must be clamped together; if only the first is,
    copied verbatim, so ORCA launched more MPI ranks than the job owned.
    """
    template = _template(tmp_path, "! B3LYP def2-SVP\n%pal\n  nprocs 16\nend\n")
    out = tmp_path / "step1_structure_0.inp"
    build_input(
        xyz_path=tmp_path / "step1_structure_0.xyz",
        template=template,
        output_path=out,
        charge=0,
        multiplicity=1,
        max_pal=8,
    )
    text = out.read_text(encoding="utf-8")
    assert "nprocs 8" in text
    assert "nprocs 16" not in text
    assert inspect_template(text).pal == 8


def test_build_input_absolutizes_relative_template_paths(tmp_path: Path):
    """A quoted path that exists relative to the template dir is pinned absolute.

    A ``%DOCKER GUEST "../templates/cl.xyz"`` path resolves against the
    scratch work dir at run time, so ORCA died with CANNOT OPEN FILE.
    """
    templates = tmp_path / "templates"
    templates.mkdir()
    guest = templates / "cl.xyz"
    guest.write_text("1\nchloride\nCl 0.0 0.0 0.0\n", encoding="utf-8")
    template = templates / "step1.inp"
    template.write_text(
        '! XTB\n%DOCKER\n\tGUEST "../templates/cl.xyz"\n\tGuestCharge -1\nEND\n',
        encoding="utf-8",
    )
    out = tmp_path / "step1_0.inp"
    build_input(
        xyz_path=tmp_path / "step1_0.xyz",
        template=require_template(template, label="ORCA"),
        output_path=out,
        charge=0,
        multiplicity=1,
    )
    text = out.read_text(encoding="utf-8")
    assert f'GUEST "{guest.resolve()}"' in text
    assert '"../templates/cl.xyz"' not in text


def test_build_input_leaves_absolute_and_unresolvable_paths_alone(tmp_path: Path):
    """Absolute paths and quoted strings that match no file pass through untouched."""
    template = _template(
        tmp_path,
        '! XTB\n%DOCKER\n\tGUEST "/abs/cl.xyz"\nEND\n%foo BAR "not-a-file.xyz" end\n',
    )
    out = tmp_path / "step1_0.inp"
    build_input(
        xyz_path=tmp_path / "step1_0.xyz",
        template=template,
        output_path=out,
        charge=0,
        multiplicity=1,
    )
    text = out.read_text(encoding="utf-8")
    assert 'GUEST "/abs/cl.xyz"' in text
    assert '"not-a-file.xyz"' in text


def test_referenced_aux_files_enumerates_what_the_rewriter_pins(tmp_path: Path):
    """The cache-key enumeration answers by the rewriter's own rule, plus absolutes.

    Keys are the references as the template writes them (the relocation-stable
    spelling); values the files jobs read — relative references resolved, absolute ones
    as written even though the rewriter leaves them alone, since ORCA reads them all
    the same. Quoted strings naming no existing file contribute nothing.
    """
    from chemrefine.engines.orca.input import referenced_aux_files

    templates = tmp_path / "templates"
    templates.mkdir()
    guest = templates / "cl.xyz"
    guest.write_text("1\nchloride\nCl 0.0 0.0 0.0\n", encoding="utf-8")
    charges = tmp_path / "field.pc"
    charges.write_text("1\n0.1 0.0 0.0 0.0\n", encoding="utf-8")
    template = templates / "step1.inp"
    template.write_text(
        "! XTB\n"
        '%DOCKER\n\tGUEST "../templates/cl.xyz"\nEND\n'
        f'%pointcharges "{charges}"\n'
        '%foo BAR "not-a-file.xyz" end\n'
        '%again GUEST "cl.xyz"\n',
        encoding="utf-8",
    )
    assert referenced_aux_files(template) == {
        "../templates/cl.xyz": guest.resolve(),
        str(charges): charges,
        "cl.xyz": guest.resolve(),
    }


def test_referenced_aux_files_of_an_unreadable_template_is_empty(tmp_path: Path):
    """A missing template contributes no aux files — its error belongs to the renderer.

    ``template_digest`` already turns the absence into a fingerprint change, and
    ``require_template`` owns the actionable message; an exception from the
    enumeration would front-run both from the wrong module.
    """
    from chemrefine.engines.orca.input import referenced_aux_files

    assert referenced_aux_files(tmp_path / "never-written.inp") == {}


def test_a_quoted_string_the_filesystem_will_not_answer_for_is_no_reference(
    tmp_path: Path, unsearchable
):
    """A file behind a directory this account cannot search, a string too long for a name.

    Every quoted string of a template is asked whether it names a file. ``Path.is_file``
    raises for both of these on Python 3.11 to 3.13 — ``PermissionError``, and ``OSError``
    for the name — so a template quoting either was a traceback out of the step's key; on
    3.14 it answers ``False``. Neither can be digested or pinned from here, so neither is a
    reference, and the ones that can be still are.
    """
    from chemrefine.engines.orca.input import referenced_aux_files

    private = tmp_path / "private"
    private.mkdir()
    (private / "field.pc").write_text("1\n0.1 0.0 0.0 0.0\n", encoding="utf-8")
    unsearchable(private)
    templates = tmp_path / "templates"
    templates.mkdir()
    guest = templates / "cl.xyz"
    guest.write_text("1\nchloride\nCl 0.0 0.0 0.0\n", encoding="utf-8")
    template = templates / "step1.inp"
    template.write_text(
        "! XTB\n"
        f'%pointcharges "{private / "field.pc"}"\n'
        f'%base "{"x" * 300}"\n'
        '%DOCKER\n\tGUEST "cl.xyz"\nEND\n',
        encoding="utf-8",
    )

    assert referenced_aux_files(template) == {"cl.xyz": guest.resolve()}


def test_referenced_aux_files_of_a_template_that_is_not_utf8_is_empty(tmp_path: Path):
    """A latin-1 template contributes no aux files, for the reason a missing one doesn't.

    The template's read refuses it by name (``require_template``'s "not UTF-8"); an enumeration that
    raised first would front-run that message from the wrong module with a bare codec
    error. The file it references is really there, so a decoder that replaced the byte
    and carried on would have found it — ``{}`` is the decode arm, not a missing file.
    """
    from chemrefine.engines.orca.input import referenced_aux_files

    template = tmp_path / "step1.inp"
    template.write_bytes('! B3LYP  # Ångström\n%pointcharges "charges.pc"\n'.encode("latin-1"))
    (tmp_path / "charges.pc").write_text("0\n", encoding="utf-8")
    assert referenced_aux_files(template) == {}


def test_build_input_requests_orca_property_json(tmp_path: Path):
    """Generated inputs ask ORCA (>= 6) for its native property.json artifact."""
    template = _template(tmp_path, "! B3LYP def2-SVP\n")
    out = tmp_path / "step1_0.inp"
    build_input(
        xyz_path=tmp_path / "step1_0.xyz",
        template=template,
        output_path=out,
        charge=0,
        multiplicity=1,
    )
    assert "JSONPropFile True" in out.read_text(encoding="utf-8")


def test_build_input_respects_template_jsonpropfile_override(tmp_path: Path):
    """A template that already sets JSONPropFile wins — no second %output block."""
    template = _template(tmp_path, "! B3LYP def2-SVP\n%output\n  JSONPropFile False\nend\n")
    out = tmp_path / "step1_0.inp"
    build_input(
        xyz_path=tmp_path / "step1_0.xyz",
        template=template,
        output_path=out,
        charge=0,
        multiplicity=1,
    )
    text = out.read_text(encoding="utf-8")
    assert "JSONPropFile False" in text
    assert "JSONPropFile True" not in text
