"""Offline checks for reviewable workflow revisions and occurrence-level dataset provenance."""

from __future__ import annotations

import hashlib
import json
import os
import stat

import pytest
from catalog_samples import manifest
from fake_engine import FakeEngine
from pydantic import ValidationError

from chemrefine import io, team_records, workflows
from chemrefine.errors import ConfigError
from chemrefine.team_records import (
    Dataset,
    Edge,
    Member,
    Result,
    Workflow,
    WorkflowFile,
    bundled_workflow,
    checkout,
    read_workflow,
)

_DETAILS = {"key": "local", "version": "v1", "title": "Private workflow"}


def test_all_library_definitions_are_pinned_and_portable(tmp_path):
    entries = workflows.search()
    assert len(entries) == 162
    for entry in entries:
        workflow = bundled_workflow(entry["id"])
        assert workflow.library_id == workflow.key == entry["id"]
        assert workflow.library_version == workflow.version == entry["version"]
        assert workflow.engines == tuple(entry["engines"])
        assert all(term in workflow.keywords() for term in [entry["title"], *entry["engines"]])
        assert workflow.edges() == ()
        assert Workflow.model_validate_json(workflow.model_dump_json()) == workflow
        assert workflow.revision == bundled_workflow(entry["id"]).revision
        assets = workflows.files(entry["id"], version=entry["version"])
        expected = {name: text.encode() for name, text in assets.items()}
        target = tmp_path / workflow.key
        checkout(workflow, target)
        assert stat.S_IMODE(target.stat().st_mode) == 0o700
        assert {
            str(p.relative_to(target)): p.read_bytes() for p in target.rglob("*") if p.is_file()
        } == expected
        assert {f.path: f.sha256 for f in workflow.files} == {
            name: hashlib.sha256(data).hexdigest() for name, data in expected.items()
        }
        custom = read_workflow(target, **_DETAILS)
        assert custom.library_id is custom.library_version is None
        assert set(custom.files) <= set(workflow.files)
        if workflow.key == "host-guest":
            assert any(file.path == "templates/cl.xyz" for file in custom.files)


def test_version_and_dependencies_are_part_of_identity():
    base = bundled_workflow("pyscf-water")
    changed = bundled_workflow("pyscf-water", key="research", version="revision-3")
    assert changed.files == base.files and changed.revision != base.revision
    assert changed.library_version == base.library_version and changed.version == "revision-3"
    edge = Edge(target=base.revision, ordinal=0, role="derived-from")
    variant = Workflow.model_validate(
        {**changed.model_dump(), "inputs": (edge,), "license": "BSD-3-Clause", "tags": ("water",)}
    )
    assert variant.revision != changed.revision and variant.edges() == (edge,)
    assert "BSD-3-Clause" in variant.keywords()
    with pytest.raises(ConfigError):
        bundled_workflow("pyscf-water", key="../escape")
    with pytest.raises(ConfigError):
        workflows.files("pyscf-water", version="unknown")


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "work"
    workflows.copy_workflow("pyscf-water", root)
    return root


def test_custom_revision_is_exact_inert_and_ignores_unrelated_files(project, tmp_path):
    code = project / "templates/step1.py"
    body = b"raise RuntimeError('must never be evaluated')\r\n"
    code.write_bytes(body)
    workflow = read_workflow(project, **_DETAILS)
    assert "RuntimeError" not in workflow.keywords()
    (project / "credentials").write_text("password=never-share")
    (project / "templates/historical.py").write_text("token='private'")
    (project / "outputs").mkdir()
    (project / "outputs/answer.xyz").write_text("sensitive")
    assert read_workflow(project, **_DETAILS) == workflow
    code.write_bytes(body + b"# revision\n")
    assert read_workflow(project, **_DETAILS).revision != workflow.revision
    target = tmp_path / "copy"
    checkout(workflow, target)
    assert (target / "templates/step1.py").read_bytes() == body
    assert read_workflow(target, **_DETAILS) == workflow
    assert not (target / "credentials").exists()
    assert str(project) not in workflow.model_dump_json()


@pytest.mark.parametrize(
    "damage",
    [
        "digest",
        "alias",
        "order",
        "duplicate",
        "remove",
        "meta",
        "unexpected",
        "case",
        "extra",
        "empty",
        "path",
    ],
)
def test_import_revalidates_content_and_completeness(damage):
    wf = bundled_workflow("first-run")
    body = json.loads(wf.model_dump_json())
    files = body["files"]
    if damage == "digest":
        files[0]["text"] += "changed"
    elif damage == "alias":
        files[0] = WorkflowFile.from_text("input.yaml", "x: &a []\ny: *a\n").model_dump()
    elif damage == "order":
        files.reverse()
    elif damage == "duplicate":
        files.insert(0, files[0])
    elif damage == "remove":
        files.pop()
    elif damage == "meta":
        body["library_version"] = None
    elif damage == "unexpected":
        body["launch"] = "true"
    elif damage == "case":
        files.append({**files[1], "path": files[1]["path"].upper()})
        files.sort(key=lambda x: x["path"])
    elif damage == "extra":
        files.append(WorkflowFile.from_text("unlisted.py", "no").model_dump())
    elif damage == "empty":
        files.clear()
    elif damage == "path":
        files[0]["path"] = "../input.yaml"
    with pytest.raises(ValidationError):
        Workflow.model_validate_json(json.dumps(body))


@pytest.mark.parametrize(
    "damage",
    [
        "symlink",
        "hardlink",
        "parent",
        "fifo",
        "binary",
        "private",
        "limit",
        "root",
        "missing",
        "secret",
        "encoding",
    ],
)
def test_custom_files_cannot_escape_disclose_credentials_or_block(
    project, tmp_path, monkeypatch, damage
):
    seed = project / "step1.xyz"
    if damage in ("symlink", "hardlink"):
        other = tmp_path / "outside.xyz"
        seed.rename(other)
        if damage == "symlink":
            seed.symlink_to(other)
        else:
            seed.hardlink_to(other)
    elif damage == "parent":
        templates = project / "templates"
        other = tmp_path / "elsewhere"
        templates.rename(other)
        templates.symlink_to(other)
    elif damage == "fifo":
        seed.unlink()
        os.mkfifo(seed)
    elif damage == "binary":
        seed.write_bytes(b"1\n\x00")
    elif damage == "private":
        (project / "templates/step1.py").write_text("api_key='DONOTPRINT'")
    elif damage == "limit":
        monkeypatch.setattr(team_records, "_MAX_TOTAL", 32)
    elif damage == "root":
        alias = tmp_path / "link"
        alias.symlink_to(project)
        project = alias
    elif damage == "missing":
        seed.unlink()
    elif damage == "secret":
        (project / "templates/cpu.slurm.header").write_text("-----BEGIN OPENSSH PRIVATE KEY-----")
    elif damage == "encoding":
        seed.write_bytes(b"1\n\xff")
    with pytest.raises(ConfigError) as err:
        read_workflow(project, **_DETAILS)
    assert str(project) not in str(err.value) and "DONOTPRINT" not in str(err.value)


@pytest.mark.parametrize(
    "config",
    [
        "input: step1.xyz\ninput: step1.xyz",
        "input: ../elsewhere.xyz",
        "input: /tmp/private.xyz",
        "input: token.xyz",
        "input: profile.json",
        "template_dir: ../templates",
        "output_dir: /data/private",
        "scratch_dir: /tmp/job",
        "executables: {some: /opt/vendor/some}",
        "input: !!python/object/apply:os.system ['false']",
        "input: &x seed.xyz\noutput_dir: *x",
        "steps: [{step: 1,engine: pyscf,options: {backend_python: /tmp/python}}]",
        "steps: [{step: 1,engine: pyscf,options: {model_path: /data/model}}]",
        "steps: [{step: 1,engine: unknown}]",
    ],
)
def test_untrusted_yaml_cannot_redirect_input_read(project, config):
    cfg = project / "input.yaml"
    raw = ""
    if not config.startswith("input:"):
        raw += "input: step1.xyz\n"
    if not config.startswith("steps:"):
        raw += "steps: [{step: 1,engine: pyscf}]\n"
    cfg.write_text(raw + config + "\n")
    with pytest.raises(ConfigError):
        read_workflow(project, **_DETAILS)


def test_checkout_refuses_existing_directories_and_cleans_only_its_own(
    tmp_path, project, monkeypatch
):
    wf = bundled_workflow("schema-tour")
    before = (project / "input.yaml").read_bytes()
    with pytest.raises(ConfigError):
        checkout(wf, project)
    assert (project / "input.yaml").read_bytes() == before
    alias = tmp_path / "link"
    alias.symlink_to(project)
    with pytest.raises(ConfigError):
        checkout(wf, alias / "new")
    original = io.atomic_write

    def fail(path, data, *, mode):
        if path.name.endswith(".header"):
            raise OSError("disk full")
        original(path, data, mode=mode)

    monkeypatch.setattr(io, "atomic_write", fail)
    with pytest.raises(ConfigError):
        checkout(wf, tmp_path / "new")
    assert not (tmp_path / "new").exists()
    # model_copy bypasses validation, including nested file fields.
    bad = wf.files[0].model_copy(update={"path": "../outside"})
    with pytest.raises(ConfigError):
        checkout(wf.model_copy(update={"files": (bad,)}), tmp_path / "bad")
    assert not (tmp_path / "outside").exists()


def test_result_associations_cannot_mutate_the_scientific_manifest():
    snapshot = manifest()
    result = Result(manifest=snapshot)
    assert result.key == snapshot.producer and result.version == snapshot.run_id
    assert result.title == snapshot.label and "pyscf" in result.keywords()
    assert result.edges() == ()
    flow = bundled_workflow("first-run")
    edges = tuple(
        Edge(target=result.revision, ordinal=i, role=role, coefficient=c)
        for i, (role, c) in enumerate((("reactant", -1.0), ("product", 2.0)))
    )
    bound = Result(manifest=snapshot, workflow=flow.revision, parents=edges)
    assert bound.edges() == (*edges, Edge(target=flow.revision, role="workflow", ordinal=2))
    assert bound.revision != result.revision != snapshot.revision
    assert Result.model_validate_json(bound.model_dump_json()).manifest == snapshot
    with pytest.raises(ValidationError):
        Result(manifest=snapshot, parents=edges[::-1])
    with pytest.raises(ValidationError):
        Result(
            manifest=snapshot, parents=(Edge(target=result.revision, ordinal=0, role="workflow"),)
        )
    with pytest.raises(ValidationError):
        Edge(target=result.revision, ordinal=0, role="sample", coefficient=float("nan"))


def _two_occurrences():
    snapshot = manifest()
    first = snapshot.steps[0].observations[0]
    second = first.model_copy(update={"energy_hartree": -74.0, "imaginary_freqs": ()})
    stage = snapshot.steps[0].model_copy(update={"observations": (first, second), "selected": (0,)})
    return Result(manifest=snapshot.model_copy(update={"steps": (stage,)}))


def test_dataset_repeated_and_distinct_selections_survive_roundtrip():
    result = _two_occurrences()
    accepted = Member(
        result=result.revision,
        step=1,
        ordinal=0,
        selected=True,
        split="train",
        role="label",
        labels=("energy_hartree",),
    )
    rejected = Member(
        result=result.revision,
        step=1,
        ordinal=1,
        selected=False,
        split="test",
        labels=("imaginary_freqs",),
    )
    dataset = Dataset(
        **_DETAILS, members=(rejected, accepted, accepted), source_query="stored ranks"
    )
    dataset.validate_sources({result.revision: result})
    assert Dataset.model_validate_json(dataset.model_dump_json()) == dataset
    assert dataset.members[0].identity == (result.revision, 1, 1)
    assert [e.target for e in dataset.edges()] == [result.revision] * 3
    assert [e.ordinal for e in dataset.edges()] == [0, 1, 2]
    assert [e.role for e in dataset.edges()] == ["member", "label", "label"]
    assert all(
        word in dataset.keywords() for word in ("train", "test", "energy_hartree", "stored ranks")
    )
    assert (
        Dataset(**_DETAILS, members=tuple(reversed(dataset.members))).revision != dataset.revision
    )
    with pytest.raises(ValidationError, match="conflicting"):
        Dataset(
            **_DETAILS,
            members=(accepted, accepted.model_copy(update={"split": "test", "role": "other"})),
        )
    with pytest.raises(ValidationError, match="Repeated label"):
        Member(
            result=result.revision, step=1, ordinal=0, labels=("energy_hartree", "energy_hartree")
        )
    with pytest.raises(ValidationError):
        Dataset(**_DETAILS, members=())


@pytest.mark.parametrize(
    "change", [{"step": 2}, {"ordinal": 2}, {"selected": False}, {"labels": ("forces_ev_per_a",)}]
)
def test_dataset_must_match_exact_result_occurrence(change):
    original = Result(manifest=manifest())
    member = Member(result=original.revision, step=1, ordinal=0).model_copy(update=change)
    ds = Dataset(**_DETAILS, members=(member,))
    with pytest.raises(ConfigError):
        ds.validate_sources({original.revision: original})
    with pytest.raises(ConfigError):
        ds.validate_sources({})
    with pytest.raises(ConfigError):
        ds.validate_sources({original.revision: Result(manifest=manifest("f" * 32))})


def test_declared_input_only_engine_and_missing_external_payload(project, monkeypatch):
    cfg = project / "input.yaml"
    cfg.write_text("input: step1.xyz\nsteps: [{step: 1,engine: fake}]\n")
    assert [f.path for f in read_workflow(project, **_DETAILS).files] == ["input.yaml", "step1.xyz"]
    monkeypatch.setattr(
        FakeEngine, "input_file_options", lambda self, options: (("payload",),), raising=False
    )
    with pytest.raises(ConfigError, match="portable"):
        read_workflow(project, **_DETAILS)
