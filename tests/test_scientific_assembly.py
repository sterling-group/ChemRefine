"""End-to-end identity tests using ORCA docking, solvation and an ordinary downstream job."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from replay import ReplaySubmitter, extract_case, forbid_run_batch, recording
from test_scientific_multistep import _evaluation
from test_scientific_workflow import _journal_summary

from chemrefine import cache, execution, ids, io, pipeline, scientific
from chemrefine.config import BoltzmannSample, MinSample, StepConfig, load_config
from chemrefine.engines import api
from chemrefine.engines.orca.engine import OrcaEngine
from chemrefine.scientific.assembly import prepare_fragment
from chemrefine.state import JobBatch, StepResults

_BATCH = "chemrefine.engines._execution.run_batch"
_WATER = """3
Properties=species:S:1:pos:R:3:atom_id:S:1:origin_group:S:1:atom_map:I:1
O   0.000000  0.000000   0.117300 O host 8
H   0.000000  0.757200  -0.469200 H1 host 11
H   0.000000 -0.757200  -0.469200 H2 host 12
"""


@pytest.fixture
def host(tmp_path, monkeypatch):
    case = extract_case(recording("host_guest"), tmp_path / "project")
    config = load_config(case.config_path)
    config.input.write_text(_WATER)
    submit = ReplaySubmitter(case)
    monkeypatch.setattr(_BATCH, submit)
    return config, submit


def _digest_tree(directory):
    return {
        file.relative_to(directory): (
            file.stat().st_mtime_ns,
            hashlib.sha256(file.read_bytes()).digest(),
        )
        for file in directory.rglob("*")
        if file.is_file()
    }


def test_chloride_poses_and_sequential_solvation(host, tmp_path, monkeypatch):
    cfg, submit = host
    run = scientific.run(cfg)
    submit.assert_replayed()
    dock, water = run.steps
    assert run.frames[0].atom_ids == ("O", "H1", "H2")
    assert [s.kind for s in run.steps] == ["docker", "solvator"]
    assert (dock.charge, water.charge, run.charge) == (-1, -1, -1)
    assert len(dock.evaluations) == 2
    assert len(water.evaluations) == 4 and len(water.selected) == 2
    assert [r.inventory.additions[0].ordinal for r in dock.evaluations] == [2, 1]
    all_new: set[str] = set()
    for pose in dock.evaluations:
        assert pose.atom_ids[:3] == run.frames[0].atom_ids
        assert pose.source_rows == (0, 1, 2, None)
        assert pose.inventory.root_id == "0" and pose.inventory.parent_id == "0"
        (guest,) = pose.inventory.additions
        assert guest.role == "guest" and guest.step == 1
        assert guest.source == "cl.xyz"
        assert guest.atom_ids == pose.atom_ids[3:] and guest.symbols == ("Cl",)
        assert (
            guest.source_digest
            == hashlib.sha256((cfg.template_dir / "cl.xyz").read_bytes()).hexdigest()
        )
        first, second = [e for e in water.evaluations if e.inventory.parent_id == pose.structure_id]
        assert first.inventory.additions[0] == guest == second.inventory.additions[0]
        assert first.inventory.additions[1] == second.inventory.additions[1]
        assert [f.ordinal for f in second.inventory.additions[1:]] == [1, 2]
        assert [f.role for f in second.inventory.additions] == ["guest", "solvent", "solvent"]
        assert first.atom_ids[:4] == pose.atom_ids
        assert second.atom_ids[:7] == first.atom_ids
        assert first.positions_angstrom[4:] != second.positions_angstrom[4:7]
        assert second.source_rows == (0, 1, 2, None, None, None, None, None, None, None)
        assert len(set(second.atom_ids)) == 10 and second.forces_ev_per_a is None
        assert all_new.isdisjoint(second.atom_ids[3:])
        all_new.update(second.atom_ids[3:])
    assert len(all_new) == 14 and all_new.isdisjoint(run.frames[0].atom_ids)
    for value, structure in zip(run.selected, run.as_state().structures, strict=True):
        assert structure.id == value.structure_id
        assert structure.parent_id == value.inventory.parent_id
        assert structure.converged is None and structure.terminated_normally
        arrays = structure.atoms.arrays
        assert tuple(arrays["atom_id"]) == value.atom_ids
        assert list(arrays["origin_group"][:3]) == ["host"] * 3
        assert len(set(arrays["origin_group"])) == 4
        assert list(arrays["atom_map"]) == [8, 11, 12, 0, 0, 0, 0, 0, 0, 0]
    document = json.loads((cfg.output_dir / "scientific.json").read_text())
    assert document["version"] == "chemrefine.scientific/3"
    assert document["status"] == "verified"
    assert document["steps"][1]["parents"] == [r.evaluation_id for r in dock.selected]
    moved = tmp_path / "relocated"
    cfg.output_dir.parent.rename(moved)
    fresh = load_config(moved / "input.yaml")
    monkeypatch.setattr(_BATCH, forbid_run_batch)
    before = _digest_tree(moved)
    assert scientific.load(fresh).steps == run.steps
    assert _digest_tree(moved) == before
    assert scientific.run(fresh).steps == run.steps


def _shuffle(path):
    """Place the appended atoms among existing ones, differently at every stage."""
    lines = path.read_text().splitlines()
    result = []
    while lines:
        n = int(lines[0])
        result.extend(lines[:2])
        rows = lines[2 : n + 2]
        result.extend(rows[1::2] + rows[::2])
        lines = lines[n + 2 :]
    path.write_text("\n".join(result) + "\n")


def _gradient(ctx, inp, out, sid):
    # Simulate a gradient evaluation in reverse coordinate order.
    atoms = io.read_xyz_frames(ids.input_geometry_path(ctx.step_dir, ctx.step_cfg.step, sid))[0]
    rows = [*inp.read_text().splitlines(), "****END OF INPUT****"]
    text = "".join(f"| {i}> {line}\n" for i, line in enumerate(rows, 1))
    text += "* Energy+Gradient Calculation *\n"
    text += _evaluation(
        atoms[::-1], -100.0, gradient=True, charge=ctx.charge, multiplicity=ctx.multiplicity
    )
    out.write_text(text + "****ORCA TERMINATED NORMALLY****\n")


def _with_gradient(cfg):
    (cfg.template_dir / "step3.inp").write_text("! HF STO-3G EnGrad\n")
    final = StepConfig(step=3, engine="orca", charge=-1, name="labels")
    return cfg.model_copy(update={"steps": [*cfg.steps, final]})


def test_reorder_each_assembly_and_feed_evaluated_rows_into_next_engine(host, monkeypatch):
    cfg, submit = host
    cfg = _with_gradient(cfg)
    received = {}
    prepare = OrcaEngine.prepare

    def capture(self, ctx):
        for seed in ctx.prev_state.structures:
            received[ctx.step_cfg.step, seed.id] = tuple(seed.atoms.arrays["atom_id"])
        return prepare(self, ctx)

    def shifted(engine, inputs, ctx, *, sink):
        if ctx.step_cfg.step < 3:
            submit._satisfy(inputs)
            for _, out, _ in inputs.files:
                (sidecar,) = out.parent.glob(
                    "*.docker.*xyz" if ctx.step_cfg.step == 1 else "*.solvator.*xyz"
                )
                _shuffle(sidecar)
        else:
            for inp, out, sid in inputs.files:
                _gradient(ctx, inp, out, sid)
        assert not api.sweep(inputs, sink)
        return JobBatch(jobs={})

    monkeypatch.setattr(OrcaEngine, "prepare", capture)
    monkeypatch.setattr(_BATCH, shifted)
    run = scientific.run(cfg)
    dock, solv, labels = run.steps
    for pose in dock.selected:
        assert pose.atom_ids == received[2, pose.structure_id]
        assert pose.source_rows == (1, None, 0, 2)
    for first, second in zip(solv.evaluations[::2], solv.evaluations[1::2], strict=True):
        assert set(first.atom_ids) < set(second.atom_ids)
        assert set(first.inventory.additions[-1].atom_ids) <= set(second.atom_ids)
        assert second.atom_ids == received[3, second.structure_id]
    for value, result, s in zip(
        solv.selected, labels.selected, run.as_state().structures, strict=True
    ):
        assert result.atom_ids == value.atom_ids[::-1]
        assert result.source_rows == value.source_rows[::-1]
        assert result.inventory.root_id == "0"
        assert result.inventory.parent_id == value.inventory.parent_id == s.parent_id
        assert tuple(s.atoms.arrays["atom_id"]) == result.atom_ids
        assert result.forces_ev_per_a is not None and len(result.forces_ev_per_a) == 10
        assert s.converged is True
        assert [
            s.atoms.arrays["atom_map"][result.atom_ids.index(x)] for x in ("O", "H1", "H2")
        ] == [8, 11, 12]
    assert scientific.load(cfg).steps == run.steps


def test_docking_only_and_resume_interrupted_solvation(host, monkeypatch):
    cfg, submit = host

    def interrupted(engine, inputs, ctx, *, sink):
        if ctx.step_cfg.step == 2:
            raise RuntimeError("interrupted")
        return submit(engine, inputs, ctx, sink=sink)

    monkeypatch.setattr(_BATCH, interrupted)
    with pytest.raises(RuntimeError, match="interrupted"):
        scientific.run(cfg)
    pending = json.loads((cfg.output_dir / "scientific.json").read_text())
    assert pending["status"] == "prepared"
    guests = [r["atom_ids"][-1] for r in pending["steps"][0]["evaluations"]]
    assert len(set(guests)) == 2
    monkeypatch.setattr(_BATCH, submit)
    completed = scientific.run(cfg)
    assert completed.steps[0].cache_hit
    assert guests == [r.atom_ids[-1] for r in completed.steps[0].evaluations]
    assert submit.submissions() == ["0", "0-0", "0-1"]


def test_old_host_guest_outputs_are_unchanged(host, monkeypatch):
    cfg, submit = host
    pipeline.run(cfg)
    journal = _journal_summary(cfg)
    before = {p: v[1] for p, v in _digest_tree(cfg.output_dir).items()}
    assert Path("scientific.json") not in before
    submit.served.clear()
    shutil.rmtree(cfg.output_dir)
    scientific.run(cfg)
    after = {p: v[1] for p, v in _digest_tree(cfg.output_dir).items()}
    del after[Path("scientific.json")]
    assert _journal_summary(cfg) == journal
    del before[Path(execution.DATABASE)], after[Path(execution.DATABASE)]
    assert before == after
    monkeypatch.setattr(_BATCH, forbid_run_batch)
    assert all(s.cache_hit for s in pipeline.run(cfg))


@pytest.mark.parametrize("target", ["guest", "filtered", "sidecar", "inventory", "native"])
def test_changed_assembly_evidence_blocks_reuse(host, monkeypatch, target):
    cfg, _ = host
    scientific.run(cfg)
    monkeypatch.setattr(_BATCH, forbid_run_batch)
    if target == "guest":
        path = cfg.template_dir / "cl.xyz"
        path.write_bytes(path.read_bytes() + b"\n")
    elif target == "inventory":
        path = cfg.output_dir / "scientific.json"
        doc = json.loads(path.read_text())
        doc["steps"][0]["evaluations"][0]["inventory"]["additions"][0]["atom_ids"] = ["forged"]
        path.write_text(json.dumps(doc))
    elif target == "native":
        path = cfg.step_dir(cfg.steps[0]) / "0/step1_0.out"
        path.write_bytes(path.read_bytes() + b"\n")
    else:
        path = next(cfg.step_dir(cfg.steps[1]).glob("*/*.solventbuild.xyz"))
        if target == "sidecar":
            path.write_text(path.read_text() + "\n")
        else:
            # The first insertion is filtered out but still provides ancestry.
            rows = path.read_text().splitlines()
            rows[2] = "O 11.0 12.0 13.0"
            path.write_text("\n".join(rows) + "\n")
    for action in (scientific.run, scientific.load):
        with pytest.raises(ValueError):
            action(cfg)


@pytest.mark.parametrize(
    "damage", ["extra", "lost", "parent", "energy", "forces", "converged", "renamed"]
)
def test_cache_must_hold_each_job_frame_exactly_once(host, monkeypatch, damage):
    cfg, _ = host
    scientific.run(cfg)
    original = cache.load
    directory = cfg.step_dir(cfg.steps[0])
    record = original(directory)
    assert record is not None
    a, b = record.results.structures
    altered = {
        "extra": (a, b, b),
        "lost": (a,),
        "parent": (replace(a, parent_id="unrelated"), b),
        "energy": (replace(a, energy_hartree=b.energy_hartree), b),
        "forces": (replace(a, forces_ev_per_a=np.zeros((4, 3))), b),
        "converged": (replace(a, converged=True), b),
        "renamed": (a, replace(b, id="foreign")),
    }[damage]
    monkeypatch.setattr(
        cache,
        "load",
        lambda path: (
            replace(record, results=StepResults(altered)) if path == directory else original(path)
        ),
    )
    with pytest.raises(ValueError, match=r"Cached assembly|Unmatched"):
        scientific.load(cfg)


def test_docked_charge_and_template_ids_are_scoped_to_the_guest_instance(host):
    cfg, _ = host
    path = cfg.template_dir / "cl.xyz"
    path.write_text("1\nProperties=species:S:1:pos:R:3:atom_id:S:1\nCl 0 0 0 O\n")
    cfg = cfg.model_copy(update={"steps": cfg.steps[:1]})
    result = scientific.run(cfg)
    assert result.charge == -1 and cfg.charge == 0
    first, second = result.selected
    original = first.inventory.additions[0]
    assert original.template_atom_ids == ("O",)
    assert original.template_symbols == ("Cl",)
    assert first.atom_ids[0] == "O"
    assert first.atom_ids[-1] not in {"O", second.atom_ids[-1]}
    assert scientific.load(cfg).steps == result.steps


@pytest.mark.parametrize(
    "change,reason",
    [
        ("pal", "during rendering"),
        ("multi", "one guest"),
        ("position", "coordinates first"),
        ("state", "Conflicting fragment"),
        ("spin", "two open-shell"),
        ("charge", "explicitly"),
        ("boltzmann", "population"),
        ("window", "population"),
        ("isotopes", "isotope"),
    ],
)
def test_bad_external_inputs_and_incompatible_populations_stop_before_dispatch(
    host, change, reason, monkeypatch
):
    cfg, submit = host
    guest = cfg.template_dir / "cl.xyz"
    template = cfg.template_dir / "step1.inp"
    if change == "pal":
        from chemrefine.engines.orca import input as orca_input

        original = guest.rename(cfg.template_dir / "guest-PAL8.xyz")
        substitute = cfg.template_dir / "guest-PAL1.xyz"
        shutil.copy(original, substitute)
        template.write_text(template.read_text().replace("cl.xyz", original.name))
        render = orca_input.render_input

        def redirect_guest(**kwargs):
            # Real PAL clamping must preserve the quoted name. Inject a wrong
            # path explicitly to exercise the independent pre-dispatch guard.
            text = render(**kwargs)
            assert f'"{original.resolve()}"' in text
            return text.replace(original.name, substitute.name)

        monkeypatch.setattr(orca_input, "render_input", redirect_guest)
    elif change == "multi":
        guest.write_text(guest.read_text() * 2)
    elif change == "position":
        guest.write_text("1\nProperties=species:S:1:atom_id:I:1:pos:R:3\nCl 42 0 0 1\n")
    elif change == "state":
        guest.write_text("1\n0 2\nCl 0 0 0\n")
    elif change == "spin":
        cfg.input.write_text("1\nH\nH 0 0 0\n")
        cfg = cfg.model_copy(update={"multiplicity": 2})
        guest.write_text("1\n0 2\nCl 0 0 0\n")
        template.write_text(template.read_text().replace("GuestCharge -1", "GuestMult 2"))
    elif change == "charge":
        # A missing +2 override can pass parity yet describe the wrong system.
        guest.write_text("1\nCa\nCa 0 0 0\n")
        template.write_text(template.read_text().replace("GuestCharge -1", "GuestCharge 2"))
        second = cfg.steps[1].model_copy(update={"charge": None})
        cfg = cfg.model_copy(update={"steps": [cfg.steps[0], second]})
    elif change == "isotopes":
        guest.write_text("1\nProperties=species:S:1:pos:R:3:isotope:I:1\nCl 0 0 0 37\n")
    else:
        sample = (
            BoltzmannSample(method="boltzmann")
            if change == "boltzmann"
            else MinSample(method="min", window_kcalmol=3.0)
        )
        second = cfg.steps[1].model_copy(update={"sample": sample})
        cfg = cfg.model_copy(update={"steps": [cfg.steps[0], second]})
    with pytest.raises(ValueError, match=reason):
        scientific.run(cfg)
    assert submit.submissions() == []
    assert not (cfg.output_dir / "scientific.json").exists()


def test_population_filter_after_unequal_insertions_cannot_launch_later_step(host):
    cfg, submit = host
    cfg = _with_gradient(cfg)
    cfg = cfg.model_copy(
        update={
            "steps": [
                cfg.steps[0],
                cfg.steps[1].model_copy(update={"sample": None}),
                cfg.steps[2].model_copy(update={"sample": BoltzmannSample(method="boltzmann")}),
            ]
        }
    )
    with pytest.raises(ValueError, match="equal inventories"):
        scientific.run(cfg)
    assert submit.submissions() == ["0", "0-0", "0-1"]


def test_the_assembly_reader_must_prove_the_declared_fragment(host, monkeypatch):
    cfg, _ = host
    cfg = cfg.model_copy(update={"steps": cfg.steps[:1]})
    from chemrefine.engines.orca.output import assembly

    verify = assembly.verify_assembly
    scientific.run(cfg)
    for bad, match in [
        ({"guest_multiplicity": 3}, "guest spin"),
        ({"charge": 0}, "charge or multiplicity"),
        ({"count": 2}, "number of guest"),
    ]:
        with monkeypatch.context() as patch:
            patch.setattr(
                assembly,
                "verify_assembly",
                lambda changes=bad, **kw: replace(verify(**kw), **changes),
            )
            with pytest.raises(ValueError, match=match):
                scientific.load(cfg)


def test_matching_energy_and_atom_count_do_not_prove_the_guest_elements(host):
    cfg, submit = host
    (cfg.template_dir / "cl.xyz").write_text("1\nfluoride\nF 0 0 0\n")
    with pytest.raises(ValueError, match="guest inventory"):
        scientific.run(cfg)
    assert submit.submissions() == ["0"]


def test_solvent_template_state_and_file_requirements(tmp_path):
    def route(path):
        return api.AssemblyRoute("solvent", 1, path, None, None, lambda *_: pytest.fail("no read"))

    missing = tmp_path / "missing.xyz"
    with pytest.raises(ValueError, match="existing"):
        prepare_fragment(route(missing), 0, 1)
    path = tmp_path / "solvent.xyz"
    path.write_text("1\n-1 1\nCl 0 0 0\n")
    with pytest.raises(ValueError, match="neutral singlet"):
        prepare_fragment(route(path), 0, 1)
    path.write_text("3\n0 1\nO 0 0 0\nH 0 1 0\nH 1 0 0\n")
    assert prepare_fragment(route(path), -1, 1).charge == -1


def test_intrinsic_source_labels_cannot_collide_with_inserted_ids(host, monkeypatch):
    from chemrefine.scientific import assembly

    cfg, _ = host
    cfg = cfg.model_copy(update={"steps": cfg.steps[:1]})
    (first, *_) = scientific.run(cfg).evaluations
    original = assembly.place

    def collide(*, inherited, **kw):
        changed = replace(inherited, atom_ids=(first.atom_ids[-1], *inherited.atom_ids[1:]))
        return original(inherited=changed, **kw)

    monkeypatch.setattr("chemrefine.scientific.workflow.place", collide)
    with pytest.raises(ValueError, match="collide"):
        scientific.load(cfg)


def test_single_water_inherits_pose_lineage(host, monkeypatch):
    """A single result keeps the existing structure ID and its older pipeline parent."""
    cfg, submit = host
    template = cfg.template_dir / "step2.inp"
    template.write_text(template.read_text().replace("nsolv 2", "nsolv 1"))
    cfg = cfg.model_copy(
        update={
            "steps": [
                cfg.steps[0].model_copy(update={"sample": MinSample(method="min", count=1)}),
                cfg.steps[1].model_copy(update={"sample": None}),
            ]
        }
    )

    def one(engine, inputs, ctx, *, sink):
        submit._satisfy(inputs)
        if ctx.step_cfg.step == 2:
            for _, out, _ in inputs.files:
                raw = (
                    out.read_text()
                    .replace("nsolv 2", "nsolv 1")
                    .replace(".... 2 molecules", ".... 1 molecules")
                )
                raw = raw.replace(
                    "         2    -20.162164    -1.376426      1.634188      0.07", ""
                )
                raw = raw.replace("1, 5, 8", "1, 5").replace("2, 3, 6, 7, 9, 10", "2-3, 6-7")
                out.write_text(raw)
                path = next(out.parent.glob("*.solventbuild.xyz"))
                path.write_text(path.read_text().partition("\n10\n")[0] + "\n")
        assert not api.sweep(inputs, sink)
        return JobBatch(jobs={})

    monkeypatch.setattr(_BATCH, one)
    result = scientific.run(cfg)
    value = result.selected[0]
    assert value.structure_id == "0-0"
    assert value.inventory.parent_id == "0"
    assert value.inventory.additions[-1].input_id == "0-0"
    assert len(set(value.atom_ids)) == 7
    assert scientific.load(cfg).steps == result.steps


def test_mismatched_external_solvent_is_not_verified(host, monkeypatch):
    from chemrefine.scientific import assembly

    cfg, _ = host
    result = scientific.run(cfg)
    candidate = result.steps[1].evaluations[0]
    frame = result.frames[0].model_copy(update={"symbols": ("S", "H", "H")})
    real = assembly.place

    def bad_solvent(*, route, fragment, **kw):
        if route.role == "solvent":
            fragment = replace(fragment, template=frame)
        return real(route=route, fragment=fragment, **kw)

    monkeypatch.setattr("chemrefine.scientific.workflow.place", bad_solvent)
    assert candidate.inventory.additions[-1].role == "solvent"
    with pytest.raises(ValueError, match="composition"):
        scientific.load(cfg)


def test_equal_inventory_pose_population_remains_available(host):
    cfg, _ = host
    step = cfg.steps[0].model_copy(update={"sample": BoltzmannSample(method="boltzmann")})
    result = scientific.run(cfg.model_copy(update={"steps": [step]}))
    assert len(result.selected) == 2


def _assembly_binary():
    from test_e2e_live import _real_orca

    orca = _real_orca()
    if orca is None:
        pytest.skip("Requires the ORCA quantum chemistry package")
    binary = Path(orca).resolve()
    if not os.environ.get("XTBEXE") and not any(
        (binary.parent / x).is_file() for x in ("otool_xtb", "xtb")
    ):
        pytest.skip("Requires xTB for ORCA assembly")
    return str(binary)


@pytest.mark.integration
@pytest.mark.parametrize("custom", [False, True])
def test_live_explicit_solvation_with_and_without_docking(tmp_path, monkeypatch, custom):
    binary = _assembly_binary()
    root = tmp_path / "live"
    shutil.copytree(Path(__file__).parent / "data/e2e/cases/host_guest", root)
    cfg = load_config(root / "input.yaml")
    overrides: dict[str, object] = {"dispatch": "local", "executables": {"orca": binary}}
    if custom:
        # A single result keeps the solute structure ID. A second call to
        # solvation creates another distinguishable copy of the same template.
        (cfg.template_dir / "water.xyz").write_text(cfg.input.read_text())
        cfg.input.write_text("1\nProperties=species:S:1:pos:R:3:atom_id:S:1\nCl 0 0 0 X\n")
        for i in [1, 2]:
            (cfg.template_dir / f"step{i}.inp").write_text(
                '! XTB ALPB(WATER)\n%solvator nsolv 1 solventfile "water.xyz" end\n'
            )
        overrides.update(
            charge=-1,
            steps=[StepConfig(step=i, engine="orca") for i in [1, 2]],
        )
    else:
        cfg.input.write_text(_WATER)
        dock = cfg.template_dir / "step1.inp"
        dock.write_text(
            dock.read_text().replace("DOCKLEVEL QUICK", "DOCKLEVEL QUICK\n  FIXHOST TRUE")
        )
        cfg = _with_gradient(cfg)
    cfg = cfg.model_copy(update=overrides)
    run = scientific.run(cfg)
    if custom:
        one, two = [s.selected[0] for s in run.steps]
        assert one.structure_id == two.structure_id == "0"
        assert one.atom_ids[0] == two.atom_ids[0] == "X"
        assert set(one.atom_ids) < set(two.atom_ids)
        assert len(set(two.atom_ids)) == 7
        assert two.inventory.additions[0] == one.inventory.additions[0]
        assert two.inventory.additions[1].instance_id != one.inventory.additions[0].instance_id
    else:
        pose, building, grading = run.steps
        assert pose.charge == building.charge == grading.charge == -1
        assert grading.selected
        for cluster, label in zip(building.selected, grading.selected, strict=True):
            assert set(cluster.atom_ids) == set(label.atom_ids)
            assert len(set(label.atom_ids)) == 10
            assert {"O", "H1", "H2"} <= set(label.atom_ids)
            assert len(label.inventory.additions) == 3
            assert label.forces_ev_per_a is not None
    monkeypatch.setattr(_BATCH, forbid_run_batch)
    assert scientific.load(cfg).steps == scientific.run(cfg).steps == run.steps
