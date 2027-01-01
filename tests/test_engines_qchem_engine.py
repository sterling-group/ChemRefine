"""Tests for ``QchemEngine`` — run block, layout, memory, NMS hook, and the submission proof."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from ase import Atoms

from chemrefine import pipeline
from chemrefine.config import Config, StepConfig
from chemrefine.engines.api import (
    NmsCapableEngine,
    get_engine,
    operation_notice,
    preflight_steps,
    resolve_operation,
)
from chemrefine.engines.qchem.options import QchemOptions
from chemrefine.errors import ConfigError
from chemrefine.ids import require_template
from chemrefine.io import write_single_xyz
from chemrefine.state import PipelineState, StepContext, Structure

DATA = Path(__file__).resolve().parent / "data" / "engines" / "qchem"

_SP_TEMPLATE = "$rem\n  jobtype sp\n$end\n"


def _ctx(
    tmp_path: Path,
    *,
    options: dict[str, object] | None = None,
    executables: dict[str, str] | None = None,
    max_cores: int = 8,
    template: str = _SP_TEMPLATE,
) -> StepContext:
    """A StepContext with a real template on disk, shaped like the ORCA test helper's.

    The operation is resolved as the run resolves it, from the step and this template.
    """
    template_dir = tmp_path / "templates"
    template_dir.mkdir(parents=True, exist_ok=True)
    (template_dir / "step1.in").write_text(template, encoding="utf-8")
    step_cfg = StepConfig(step=1, engine="qchem", options=options or {})
    return StepContext(
        step_cfg=step_cfg,
        step_dir=tmp_path / "outputs" / "step1",
        template_dir=template_dir,
        template=template_dir / "step1.in",
        operation=resolve_operation(get_engine("qchem"), step_cfg, template_dir / "step1.in"),
        scratch_dir=None,
        prev_state=PipelineState(
            structures=(Structure(id="0", atoms=Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])),)
        ),
        charge=0,
        multiplicity=1,
        max_cores=max_cores,
        slurm_template="cpu.slurm.header",
        executables=executables or {},
    )


def _body(tmp_path: Path, **kwargs):
    """The run block body for a step shaped by ``kwargs`` (passed to ``_ctx``)."""
    ctx = _ctx(tmp_path, **kwargs)
    return get_engine("qchem").run_block(ctx, Path("step1_0.in"), Path("step1_0.out")).body


# ---------------------------------------------------------------------------
# The run block
# ---------------------------------------------------------------------------


def test_the_default_run_block_is_serial_threads(tmp_path: Path):
    """No options: bare ``qchem -nt 1``, QCSCRATCH on the work dir, savename derived."""
    body = _body(tmp_path)
    assert 'export QCSCRATCH="$WORK_DIR"' in body
    assert "export OMP_NUM_THREADS=1" in body
    assert "export QC_THREADS=1" in body
    assert 'QCSAVE="step1_0.in"; QCSAVE="${QCSAVE%.*}"' in body
    assert 'qchem -nt 1 step1_0.in "$OUTPUT_DIR/step1_0.out" "$QCSAVE"' in body
    exported = {
        line.removeprefix("export ").partition("=")[0]
        for line in body.splitlines()
        if line.startswith("export ")
    }
    assert not exported & {"QC", "QCAUX"}, "no QC/QCAUX exports without the executables keys"


def test_cores_clamp_to_the_budget_in_every_spelling(tmp_path: Path):
    """``-nt``, both thread exports and the layout all carry min(cores, max_cores)."""
    body = _body(tmp_path, options={"cores": 16}, max_cores=8)
    assert "-nt 8 " in body
    assert "export OMP_NUM_THREADS=8" in body and "export QC_THREADS=8" in body
    assert get_engine("qchem").slurm_layout(_ctx(tmp_path, options={"cores": 16})) == (1, 8)


def test_qc_root_exports_env_and_derives_the_default_qcaux(tmp_path: Path):
    """``qc`` alone exports QC, PATH, and the manual's own ``$QC/qcaux`` default, visibly."""
    body = _body(tmp_path, executables={"qc": "/inst/qchem700"})
    assert "export QC=/inst/qchem700" in body
    assert 'export QCAUX="$QC/qcaux"' in body
    assert 'export PATH="$PATH:$QC/bin:$QC/bin/perl"' in body
    assert '"$QC/bin/qchem" -nt 1' in body


def test_an_explicit_qcaux_beats_the_derived_default(tmp_path: Path):
    """Sibling-layout installs (qcaux beside the QC root) name theirs and it wins."""
    body = _body(tmp_path, executables={"qc": "/inst/qchem700", "qcaux": "/inst/qcaux"})
    assert "export QCAUX=/inst/qcaux" in body
    assert '"$QC/qcaux"' not in body


def test_qcaux_alone_is_exported_without_inventing_qc(tmp_path: Path):
    """A module-provided qchem with an odd qcaux exports only what was configured."""
    body = _body(tmp_path, executables={"qcaux": "/inst/qcaux"})
    assert "export QCAUX=/inst/qcaux" in body
    assert "export QC=" not in body.replace("export QCAUX", "")
    assert body.splitlines()[-1].startswith("qchem ")


def test_an_explicit_executable_with_spaces_stays_one_word(tmp_path: Path):
    """The config-supplied path is shlex-quoted at the one place it is rendered."""
    body = _body(tmp_path, executables={"qchem": "/opt/my qchem/qchem"})
    assert "'/opt/my qchem/qchem' -nt 1" in body


def test_mpi_is_opt_in_and_emits_qqchems_flags(tmp_path: Path):
    """``nprocs`` set: ``-mpi -np P -nt N`` with threads, ``-mpi -np P`` without."""
    body = _body(tmp_path, options={"nprocs": 4, "cores": 2})
    assert "-mpi -np 4 -nt 2 " in body
    serial_threads = _body(tmp_path, options={"nprocs": 4})
    assert "-mpi -np 4 step1_0.in" in serial_threads and "-nt" not in serial_threads


def test_save_toggles_the_cleanup_copy(tmp_path: Path):
    """``save: true`` copies the savename dir home inside the script's one EXIT trap.

    Every expansion is nounset-proof (``${…:-}``) and the copy is gated on QCSAVE being
    set at all: the trap is armed *before* the body runs under ``set -u``, so a job dying
    in that window reaches this cleanup with the body's variables unset — a bare
    ``$QCSAVE`` there aborted the whole handler, copy-back and footer included, and an
    unguarded empty expansion would have made the source a bare scratch root.
    """
    engine = get_engine("qchem")
    kept = engine.run_block(
        _ctx(tmp_path, options={"save": True}), Path("step1_0.in"), Path("step1_0.out")
    )
    assert kept.cleanup == (
        'if [ -n "${QCSAVE:-}" ] && [ -e "${QCSCRATCH:-}/${QCSAVE:-}" ]; then '
        'cp -r -- "${QCSCRATCH:-}/${QCSAVE:-}" "$OUTPUT_DIR/" || scratch_kept=true; fi'
    )
    assert engine.run_block(_ctx(tmp_path), Path("step1_0.in"), Path("step1_0.out")).cleanup == ""


# ---------------------------------------------------------------------------
# Layout, memory, NMS
# ---------------------------------------------------------------------------


def test_single_rank_mpi_is_an_explicit_opt_in_even_after_serialization(tmp_path: Path):
    for ranks, command in [(None, "qchem -nt 3"), (1, "qchem -mpi -np 1 -nt 3")]:
        raw = {"cores": 3, "save": True}
        if ranks is not None:
            raw["nprocs"] = ranks
        options = QchemOptions.from_raw(raw)
        restored = QchemOptions.model_validate_json(options.model_dump_json())
        assert restored.nprocs == ranks
        assert restored.save
        assert command in _body(tmp_path, options=restored.model_dump(exclude_unset=True))


@pytest.mark.parametrize("ranks", [0, -1, True, False])
def test_mpi_ranks_require_a_positive_count(ranks):
    with pytest.raises(ConfigError, match="nprocs"):
        QchemOptions.from_raw({"nprocs": ranks})


def test_mpi_layout_is_ranks_by_threads(tmp_path: Path):
    """MPI spells ``(nprocs, cores)`` and charges the product against the budget."""
    engine = get_engine("qchem")
    ctx = _ctx(tmp_path, options={"nprocs": 4, "cores": 2})
    assert engine.slurm_layout(ctx) == (4, 2)
    assert engine.pal(ctx) == 8


def test_an_mpi_product_over_the_budget_is_refused(tmp_path: Path):
    """The factorization is the job's shape — over budget errors instead of reshaping."""
    from chemrefine.engines import _execution

    ctx = _ctx(tmp_path, options={"nprocs": 4, "cores": 4}, max_cores=8)
    (tmp_path / "templates" / "cpu.slurm.header").write_text("#!/bin/bash\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="16 cores, more than max_cores=8"):
        _execution.check_batch(get_engine("qchem"), ctx, local=True, gpu_budget=None)


def test_memory_mb_is_the_templates_mem_total(tmp_path: Path):
    """``mem_total`` is the whole-job declaration; no headroom factor, per qqchem."""
    engine = get_engine("qchem")
    with_mem = _ctx(tmp_path, template="$rem\n  jobtype sp\n  mem_total 8000\n$end\n")
    assert engine.memory_mb(with_mem) == 8000
    assert engine.memory_mb(_ctx(tmp_path)) is None


def test_the_engine_is_nms_capable(tmp_path: Path):
    """The hook + JobEngine's artifact_paths satisfy the NMS protocol."""
    engine = get_engine("qchem")
    assert isinstance(engine, NmsCapableEngine)
    chained = _ctx(
        tmp_path,
        template=(
            "$rem\n  jobtype opt\n$end\n\n@@@\n\n$molecule\nread\n$end\n"
            "$rem\n  jobtype freq\n$end\n"
        ),
    )
    info = engine.nms_input_info(chained)
    assert info.computes_frequencies and not info.is_transition_state
    ts = engine.nms_input_info(_ctx(tmp_path, template="$rem\n  jobtype ts\n$end\n"))
    assert ts.is_transition_state
    one_job = _ctx(
        tmp_path,
        template="$rem\n  jobtype opt\n$end\n$geom_opt\n  final_vibrational_analysis true\n$end\n",
    )
    assert engine.nms_input_info(one_job).computes_frequencies


def test_an_inferred_operation_without_a_reader_still_runs_and_reads_the_final_structure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A scan runs today, read as its final structure, and the run says so once when it
    starts; it fans out once the dispatch has a reader for ``pes`` — with no edit to the
    engine.

    A job type is never refused for want of a reader: the template names a feature the
    program has, and the step has to run. The word is inferred, the notice the run's t=0
    walk logs says the final structure is all that will be read, and the same step fans out
    the day the reader joins the dispatch.
    """
    from chemrefine.engines.qchem.output import coordinator

    engine = get_engine("qchem")
    ctx = _ctx(tmp_path, template="$rem\n  jobtype pes_scan\n$end\n")
    assert ctx.operation == "pes" and ctx.template is not None
    assert len(engine.prepare(ctx).files) == 1  # not refused
    out = tmp_path / "step1_0.out"
    shutil.copy(DATA / "sp" / "step1_0.out", out)
    parsed = engine.parse_one(out, "0", ctx)
    assert len(parsed) == 1 and parsed[0].energy_hartree == -721.7792413729
    template = require_template(ctx.template, label="Q-Chem")
    notice = operation_notice(engine, ctx.step_cfg, template)
    assert notice is not None and "'pes'" in notice and "final structure" in notice

    monkeypatch.setattr(coordinator, "_QCHEM_OPERATIONS", coordinator._QCHEM_OPERATIONS | {"pes"})
    monkeypatch.setattr(type(engine), "operations", (*engine.operations, "pes"))
    assert len(engine.parse_one(out, "0", ctx)) == 1
    assert operation_notice(engine, ctx.step_cfg, template) is None


def test_a_failure_reason_names_its_output_relative_to_its_step(tmp_path: Path):
    """The ledgered reason must still point at the output once the tree is moved.

    Spelled absolute, it named the directory the step ran in, so a tree copied off a
    cluster reported a location that is not there.
    """
    from chemrefine import lifecycle
    from chemrefine.state import FailureKind, StepInputs

    ctx = _ctx(tmp_path)
    out = ctx.step_dir / "0" / "step1_0.out"
    out.parent.mkdir(parents=True)
    out.write_text("Q-Chem wrote nothing it could be read by\n", encoding="utf-8")
    inputs = StepInputs(files=((out.with_suffix(".in"), out, "0"),))

    _, [failure] = lifecycle.parse_with_failures(get_engine("qchem"), inputs, ctx)

    assert failure.kind is FailureKind.UNPARSEABLE
    assert failure.detail.endswith(" in 0/step1_0.out")
    assert str(tmp_path) not in failure.detail


@pytest.mark.parametrize("jobtype", ["sp", "force", "opt", "ts", "freq", "nmr"])
def test_a_single_structure_jobtype_prepares(tmp_path: Path, jobtype: str):
    """Every job type whose output is one structure keeps running as before."""
    inputs = get_engine("qchem").prepare(
        _ctx(tmp_path, template=f"$rem\n  jobtype {jobtype}\n$end\n")
    )
    assert len(inputs.files) == 1


def test_prepare_without_its_template_names_the_file_to_create(tmp_path: Path):
    ctx = _ctx(tmp_path)
    missing = ctx.template_dir / "step1.in"
    missing.unlink()
    with pytest.raises(ConfigError, match="Q-Chem template not found") as refused:
        get_engine("qchem").prepare(ctx)
    assert str(missing) in str(refused.value)


@pytest.mark.parametrize(
    ("template", "refusal"),
    [
        ("$rem\n  jobtype sp\n  input_bohr true\n$end\n", "input_bohr"),
        (
            "$molecule\n0 1\n--\n0 1\nHe 0.0 0.0 0.0\n--\n0 1\nNe 3.0 0.0 0.0\n$end\n"
            "$rem\n  jobtype sp\n$end\n",
            "fragments",
        ),
    ],
    ids=["input-bohr", "fragments"],
)
def test_a_template_the_engine_cannot_fill_is_refused_when_the_run_starts(
    tmp_path: Path, template: str, refusal: str
):
    """Decided by the template alone, so the walk refuses it before anything runs — and
    ``prepare`` again, on its own read, before it writes a file."""
    from chemrefine.step import preflight_batches

    ctx = _ctx(tmp_path, template=template)
    cfg = Config(
        template_dir=ctx.template_dir, output_dir=tmp_path / "outputs", steps=[ctx.step_cfg]
    )
    with pytest.raises(ConfigError, match=refusal):
        preflight_batches(cfg, cfg.steps, local=True)
    with pytest.raises(ConfigError, match=refusal):
        get_engine("qchem").prepare(ctx)
    assert not ctx.step_dir.exists()


# ---------------------------------------------------------------------------
# The submission proof: the whole pipeline, a stub binary, no licence
# ---------------------------------------------------------------------------


def test_a_qchem_step_runs_end_to_end_through_local_dispatch(tmp_path: Path):
    """prepare → generated script → local background run → parse → cache, argv asserted.

    The stub stands where the real ``qchem`` wrapper would: it checks the argv shape the
    run block promises (``-nt N input output savename``) and writes the trimmed real
    fixture output to the outfile argument — so everything else in the chain is the real
    thing, including the throttler, the script's EXIT trap, and the cache write.
    """
    stub = tmp_path / "fake-qchem"
    stub.write_text(
        "#!/bin/bash\n"
        '[ "$1" = "-nt" ] || { echo "expected -nt, got: $*" >&2; exit 64; }\n'
        '[ "$2" = "2" ] || { echo "expected -nt 2, got: $*" >&2; exit 65; }\n'
        '[ -f "$3" ] || { echo "input $3 missing" >&2; exit 66; }\n'
        '[ -n "$5" ] || { echo "savename missing" >&2; exit 67; }\n'
        f'cp "{DATA / "sp" / "step1_0.out"}" "$4"\n',
        encoding="utf-8",
    )
    stub.chmod(0o755)
    template_dir = tmp_path / "templates"
    template_dir.mkdir()
    (template_dir / "step1.in").write_text(_SP_TEMPLATE, encoding="utf-8")
    (template_dir / "cpu.slurm.header").write_text("#!/bin/bash\n", encoding="utf-8")
    seed = write_single_xyz([("H", 0.0, 0.0, 0.0), ("H", 0.0, 0.0, 0.74)], tmp_path / "input.xyz")
    config = Config(
        template_dir=template_dir,
        output_dir=tmp_path / "outputs",
        input=seed,
        max_cores=2,
        dispatch="local",
        executables={"qchem": str(stub)},
        steps=[StepConfig(step=1, engine="qchem", options={"cores": 2})],
    )

    outcomes = pipeline.run(config)

    assert len(outcomes) == 1 and not outcomes[0].cache_hit
    survivors = outcomes[0].state.structures
    assert [s.id for s in survivors] == ["0"]
    assert survivors[0].energy_hartree == -721.7792413729  # the fixture's last energy
    step_dir = config.output_dir / "step1"
    script = (step_dir / "0" / "step1_0.slurm").read_text(encoding="utf-8")
    assert "#SBATCH --ntasks=1" in script and "#SBATCH --cpus-per-task=2" in script
    assert (step_dir / "_cache" / "step.json").is_file(), "the step must cache"
    assert (step_dir / "step1_ensemble.xyz").is_file()
    # A second run is a pure cache hit — no submission, same survivors.
    rerun = pipeline.run(config)
    assert rerun[0].cache_hit


def test_a_qchem_job_that_died_after_printing_a_result_halts_its_step(tmp_path: Path):
    """A job whose program exits non-zero is a failure, however complete its output reads.

    The stub writes the whole fixture output, an energy and a geometry any reader accepts,
    and then exits 1 as a ``qchem`` wrapper does when the program under it dies. The parse
    reads no verdict off that output, so the job's own word decides: its runlog ends with
    ``exit_code=1``, the structure is ledgered ``did not terminate normally`` and the step
    halts — where the energy of a dead job was cached, ranked and handed on with exit 0.
    Once the program works, ``resume`` runs the structure again and keeps the failed
    attempt.
    """
    from chemrefine import cache
    from chemrefine.errors import ChemRefineError
    from chemrefine.recovery import Action, execute
    from chemrefine.state import FailureKind

    stub = tmp_path / "fake-qchem"

    def program(status: int) -> None:
        stub.write_text(
            f'#!/bin/bash\ncp "{DATA / "sp" / "step1_0.out"}" "$4"\nexit {status}\n',
            encoding="utf-8",
        )
        stub.chmod(0o755)

    program(1)
    template_dir = tmp_path / "templates"
    template_dir.mkdir()
    (template_dir / "step1.in").write_text(_SP_TEMPLATE, encoding="utf-8")
    (template_dir / "cpu.slurm.header").write_text("#!/bin/bash\n", encoding="utf-8")
    seed = write_single_xyz([("H", 0.0, 0.0, 0.0), ("H", 0.0, 0.0, 0.74)], tmp_path / "input.xyz")
    config = Config(
        template_dir=template_dir,
        output_dir=tmp_path / "outputs",
        input=seed,
        max_cores=2,
        dispatch="local",
        executables={"qchem": str(stub)},
        steps=[StepConfig(step=1, engine="qchem", options={"cores": 1})],
    )
    step_dir = config.output_dir / "step1"

    with pytest.raises(ChemRefineError, match="step 1 halted"):
        pipeline.run(config)

    assert (step_dir / "0" / "step1_0.out").is_file(), "the dead job's output did come home"
    [failed] = cache.load_failure_records(step_dir)
    assert (failed.structure_id, failed.kind) == ("0", FailureKind.NOT_TERMINATED_NORMALLY)
    assert failed.reason == "did not terminate normally: 0/step1_0.runlog ends with exit_code=1"
    cached = cache.load(step_dir)
    assert cached is not None and cached.results.structures == ()

    program(0)
    assert execute(config, Action.RESUME) == 0
    assert cache.load_failure_records(step_dir) == []
    survivors = cache.load(step_dir)
    assert survivors is not None and [s.id for s in survivors.results.structures] == ["0"]
    archived = (step_dir / "0" / "attempt1" / "step1_0.runlog").read_text(encoding="utf-8")
    assert "exit_code=1" in archived


def test_the_header_records_the_binary_as_text_never_as_a_shell_reference(tmp_path: Path):
    """The runlog row is raw path text, derived by `_executable`'s precedence — no `$QC`.

    The row used to be the quoted invocation, `"$QC/bin/qchem"` included, on the belief
    that the heredoc would expand `$QC` "when set" — but the header runs *before* the run
    block that exports it, under `set -euo pipefail`, where an unset `$QC` in a heredoc
    is fatal. Recording text keeps the fact and drops the expansion; the emission check
    in `job_log.bash_header` refuses any `$`-carrying value, so this cannot regress.
    """
    engine = get_engine("qchem")
    qc_only = _ctx(tmp_path, executables={"qc": "/opt/qchem700"})
    assert engine.extra_header_fields(qc_only) == (("qchem_executable", "/opt/qchem700/bin/qchem"),)
    explicit_wins = _ctx(tmp_path, executables={"qchem": "/mods/qchem", "qc": "/opt/qchem700"})
    assert engine.extra_header_fields(explicit_wins) == (("qchem_executable", "/mods/qchem"),)
    bare = _ctx(tmp_path)
    assert engine.extra_header_fields(bare) == (("qchem_executable", "qchem"),)


def test_a_qc_configured_step_survives_its_own_runlog_header(tmp_path: Path):
    """Regression: every ``executables.qc`` job died at its header, before the trap armed.

    The docs' primary Q-Chem configuration sets the install root (`qc`) and no explicit
    `qchem` — and that exact shape put a bare `$QC` into the runlog heredoc, which runs
    before the run block's `export QC=…`, so `set -u` killed the script with
    "QC: unbound variable": no footer, no copy-back, the step ledgered `output missing`.
    The e2e sibling above never saw it because its stub rides `executables.qchem`. This
    one drives the whole pipeline with the stub at `<qc>/bin/qchem` and requires the
    runlog to carry the recorded path — proof the header rendered and the job ran.
    """
    qc_root = tmp_path / "qchem700"
    stub = qc_root / "bin" / "qchem"
    stub.parent.mkdir(parents=True)
    stub.write_text(
        f'#!/bin/bash\ncp "{DATA / "sp" / "step1_0.out"}" "$4"\n',
        encoding="utf-8",
    )
    stub.chmod(0o755)
    template_dir = tmp_path / "templates"
    template_dir.mkdir()
    (template_dir / "step1.in").write_text(_SP_TEMPLATE, encoding="utf-8")
    (template_dir / "cpu.slurm.header").write_text("#!/bin/bash\n", encoding="utf-8")
    seed = write_single_xyz([("H", 0.0, 0.0, 0.0), ("H", 0.0, 0.0, 0.74)], tmp_path / "input.xyz")
    config = Config(
        template_dir=template_dir,
        output_dir=tmp_path / "outputs",
        input=seed,
        max_cores=2,
        dispatch="local",
        executables={"qc": str(qc_root)},
        steps=[StepConfig(step=1, engine="qchem", options={"cores": 1})],
    )

    outcomes = pipeline.run(config)

    survivors = outcomes[0].state.structures
    assert [s.id for s in survivors] == ["0"]
    runlog = (config.output_dir / "step1" / "0" / "step1_0.runlog").read_text(encoding="utf-8")
    assert f"qchem_executable={qc_root}/bin/qchem" in runlog
    assert "finished" in runlog, "the footer must have fired — the trap outlived the header"


# ---------------------------------------------------------------------------
# The operation vocabulary — declared, refused up front, resolved before parsing
# ---------------------------------------------------------------------------


def test_a_misspelled_knob_is_refused_up_front():
    """``core: 8`` (for ``cores``) is a refusal, not a job on one thread.

    Every Q-Chem knob reaches the command line and the SLURM layout, and no template can
    consume a stranger — read leniently, the typo was dropped and the job ran at 1/8 of
    the parallelism it was written for, at full wall-clock cost. The NMS knobs stay out of
    the strict read through ``engine_options()``, like the ExtOpt family's.
    """
    engine = get_engine("qchem")
    bad = StepConfig(step=1, engine="qchem", options={"nprocs": 4, "core": 8})
    with pytest.raises(ConfigError, match="core"):
        engine.check_step(bad, charge=0, multiplicity=1)
    nms = StepConfig(step=1, engine="qchem", nms=True, options={"cores": 8, "target": "ts"})
    engine.check_step(nms, charge=0, multiplicity=1)


def test_an_unknown_operation_is_refused_up_front():
    """A typo'd ``operation:`` fails at the run's t=0 walk, not after every job ran.

    ``operation`` only picks the parser, so left to run it costs the whole step and
    ledgers every output UNPARSEABLE.
    """
    bad = StepConfig(step=1, engine="qchem", operation="goat")
    with pytest.raises(ConfigError) as excinfo:
        preflight_steps([bad], charge=0, multiplicity=1)
    assert str(excinfo.value) == (
        "step 1: unknown operation 'goat' for engine 'qchem', which reads freq, opt_sp, sp. "
        "Correct it, or omit `operation:`."
    )


@pytest.mark.parametrize(
    ("options", "knob"),
    [({"device": "cuda"}, "device"), ({"backend_python": "/env/bin/python"}, "backend_python")],
)
def test_an_inherited_knob_the_engine_never_reads_is_refused_up_front(
    options: dict[str, object], knob: str
):
    """``device: cuda`` and ``backend_python`` are accepted by the shared model, read by nothing.

    Left alone, ``device: cuda`` charged a GPU against ``max_gpus`` and picked the cuda
    header for a job that launches the same command either way — a footgun the docs
    could only warn about — and ``backend_python`` was silently ignored. Both are
    decidable from the config alone, so the preflight hook refuses them by name.
    """
    engine = get_engine("qchem")
    with pytest.raises(ConfigError, match=knob):
        engine.check_step(
            StepConfig(step=1, engine="qchem", options=options), charge=0, multiplicity=1
        )


def test_the_knobs_the_engine_does_read_pass_preflight():
    """``cpu`` (explicit or the default) and the engine's own knobs are not refused."""
    engine = get_engine("qchem")
    for options in ({}, {"device": "cpu"}, {"cores": 4, "nprocs": 2, "save": True}):
        engine.check_step(
            StepConfig(step=1, engine="qchem", options=options), charge=0, multiplicity=1
        )


def test_known_and_absent_operations_pass_preflight():
    """Every declared operation, in any spelling the config folds, and ``None`` pass."""
    for operation in (None, "sp", "opt_sp", "OPT+SP", "freq"):
        step_cfg = StepConfig(step=1, engine="qchem", operation=operation)
        preflight_steps([step_cfg], charge=0, multiplicity=1)
