"""Federation release tests with real file manifests and a synthetic local worker receipt."""

import subprocess
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from chemrefine import cloud_plan, federation_results, portable, provider_sdk, workflows
from chemrefine import remote_wire as wire
from chemrefine._portable_result import read_result
from chemrefine.errors import ConfigError
from chemrefine.federation_results import (
    MAX_RELEASE_BYTES,
    export_result,
    export_table,
    validate_release,
    validate_table,
)
from chemrefine.resources import ComputeResource

_LOG = "outputs/step1/0/step1_0.runlog"
_CSV = "outputs/steps.csv"
_VERDICT = b"converged SCF energy = -76.2720009616933\n"
_TABLE = b"Step,Energy type,Energy (Hartree)\n1,electronic,-76.27200096169327\n"


@pytest.fixture
def study(tmp_path, monkeypatch):
    """The full tree has private files and metadata in every candidate output."""
    for area in ("HOME", "XDG_STATE_HOME", "XDG_DATA_HOME", "XDG_CONFIG_HOME"):
        monkeypatch.setenv(area, str(tmp_path / area))
    forbid = Mock(side_effect=AssertionError("unexpected job operation"))
    monkeypatch.setattr(subprocess, "Popen", forbid)
    monkeypatch.setattr(portable.Job, "recover", forbid)
    monkeypatch.setattr(portable.Job, "result", forbid)
    source = portable.water_reference().parent
    resource = ComputeResource(name="here", cpus=4, gpus=0)
    plan = cloud_plan.transport_plan(resource, source)
    root = wire.directory("worker", "a" * 20, create=True)
    work = root / "work"
    work.mkdir(mode=0o700)
    cloud_plan.transport_stage(resource, source, work, plan["digest"])
    job = portable.Job(
        id=root.name,
        profile="here",
        route="run",
        digest=plan["digest"],
        payload_sha256=wire.pack(work),
        created=1,
    )
    wire.save(wire.directory("portable", job.id, create=True) / "intent.json", job)
    ticket = wire.Ticket(
        run_id=job.id, workflows=1, payload=job.payload_sha256, digest=job.digest, nonce="b" * 64
    )
    wire.save(root / "ticket.json", ticket)
    (root / "active").touch(mode=0o600)
    folder = work / "000000"
    (folder / "success").write_bytes(b"private-user\n")
    (folder / "status").write_bytes(b"0\n")
    (folder / "run.log").write_bytes(b"private-token\n")
    (folder / _LOG).parent.mkdir(parents=True)
    (folder / _LOG).write_bytes(
        b"host=private-host\nscratch=/private-path\njob_id=1234\n" + _VERDICT + b"exit_code=0\n"
    )
    (folder / _CSV).write_bytes(
        b"Step,Conformer,Energy type,Energy (Hartree)\n"
        b"1,private-label,electronic,-76.27200096169327\n"
    )
    (folder / "outputs/extra.bin").write_bytes(b"private-output")

    def seal():
        wire.save(
            root / "finished.json",
            wire.Receipt(ticket=ticket, state="complete", checksum=wire.pack(work)),
        )

    seal()
    yield SimpleNamespace(root=root, folder=folder, job=job, seal=seal)
    forbid.assert_not_called()


def test_release_is_deterministic_minimal_and_never_modifies_the_worker(study, tmp_path):
    before = wire.pack(study.folder.parent)
    digest, body = export_result(study.job)
    assert len(body) <= MAX_RELEASE_BYTES and b"private" not in body
    assert b"job_id" not in body and b"host=" not in body
    assert export_result(study.job) == (digest, body)
    assert wire.pack(study.folder.parent) == before
    validate_release(body, digest)
    tree = tmp_path / "public"
    wire.unpack(BytesIO(body), tree, digest)
    assert wire.pack(tree) == digest and provider_sdk.pack_results(tree) == body
    folder = tree / "000000"
    assert {p.relative_to(folder).as_posix() for p in tree.rglob("*") if p.is_file()} == {
        *workflows.water_inputs(),
        "success",
        "status",
        _CSV,
        _LOG,
    }
    for name in workflows.water_inputs():
        assert (folder / name).read_bytes() == (study.folder / name).read_bytes()
    assert (folder / "success").read_bytes() == b"" and (folder / "status").read_bytes() == b"0\n"
    assert (folder / _CSV).read_bytes() == _TABLE and (folder / _LOG).read_bytes() == _VERDICT
    result = read_result(folder, water=True)
    assert result.converged and result.agrees and result.energy_hartree == -76.27200096169327
    (study.folder / "run.log").write_bytes(b"another private host")
    study.seal()
    assert export_result(study.job) == (digest, body)


def test_operator_must_supply_the_actual_completed_sealed_run(study):
    for changes in ({"profile": "other"}, {"payload_sha256": "0" * 64}):
        with pytest.raises(ConfigError):
            export_result(study.job.model_copy(update=changes))
    (study.folder / "run.log").write_bytes(b"tampered")
    with pytest.raises(ConfigError):
        export_result(study.job)
    (study.root / "finished.json").unlink()
    with pytest.raises(ConfigError):
        export_result(study.job)


@pytest.mark.parametrize(
    "file,contents",
    [
        ("status", b"1\n"),
        ("status", b"0" * 17),
        ("input.yaml", b"charge: 5\n"),
        ("templates/step1.py", b"# changed"),
        ("step1.xyz", b"different"),
        (_LOG, b"no verdict\n"),
        (_LOG, b"SCF not converged.\n"),
        (_LOG, _VERDICT * 2),
        (_CSV, _TABLE.replace(b"electronic", b"gibbs")),
    ],
)
def test_invalid_worker_outputs_with_matching_checksum_still_fail(study, file, contents):
    (study.folder / file).write_bytes(contents)
    study.seal()
    with pytest.raises(ConfigError, match="verified water"):
        export_result(study.job)


def test_release_size_limit_also_applies_to_export(study, monkeypatch):
    _, encoded = export_result(study.job)
    monkeypatch.setattr(federation_results, "MAX_RELEASE_BYTES", len(encoded) - 1)
    with pytest.raises(ConfigError):
        export_result(study.job)


@pytest.mark.parametrize(
    "problem",
    [
        "extra",
        "private",
        "geometry",
        "template",
        "verdict",
        "unconverged",
        "outside-tolerance",
        "status",
        "marker",
    ],
)
def test_rejects_even_a_recomputed_manifest_for_altered_release(study, tmp_path, problem):
    digest, body = export_result(study.job)
    tree = tmp_path / "peer"
    wire.unpack(BytesIO(body), tree, digest)
    folder = tree / "000000"
    if problem == "outside-tolerance":
        (folder / _LOG).write_bytes(b"converged SCF energy = -70.0\n")
        (folder / _CSV).write_bytes(b"Step,Energy type,Energy (Hartree)\n1,electronic,-70.0\n")
    elif problem == "marker":
        (folder / "success").unlink()
    else:
        path, content = {
            "extra": ("account.key", b"private-token"),
            "private": (_LOG, b"host=private-host\n" + _VERDICT),
            "geometry": ("step1.xyz", b"changed"),
            "template": ("templates/cpu.slurm.header", b"changed"),
            "verdict": (_LOG, b"converged SCF energy = 0.0\n"),
            "unconverged": (_LOG, b"no verdict\n"),
            "status": ("status", b"1\n"),
        }[problem]
        (folder / path).write_bytes(content)
    with pytest.raises(ConfigError, match="Invalid") as exc:
        validate_release(provider_sdk.pack_results(tree), wire.pack(tree))
    assert "private" not in str(exc.value)


def test_rejects_malformed_inputs_and_traversal(study, tmp_path, monkeypatch):
    digest, body = export_result(study.job)
    monkeypatch.setattr(federation_results.tempfile, "tempdir", str(tmp_path))
    for invalid in (
        b"",
        b"invalid",
        b'["../escape",1]\nx[]\n',
        body + b"x",
        body[:-1],
        b"x" * (MAX_RELEASE_BYTES + 1),
        bytearray(body),
    ):
        with pytest.raises(ConfigError, match="Invalid"):
            validate_release(invalid, digest)
    with pytest.raises(ConfigError):
        validate_release(body, "f" * 64)
    assert not (tmp_path / "escape").exists()


def _as_catalog(study, tmp_path, *, nested=False, seed_name="seed.xyz"):
    """Change the approved input manifest of a synthetic receipt to a non-reference study."""
    folder = study.folder
    seed = f"templates/geometry/{seed_name}" if nested else seed_name
    source = tmp_path / "approved"
    for name in workflows.water_inputs():
        data = (folder / name).read_bytes()
        if name == "input.yaml":
            data = data.replace(b"input: step1.xyz", b"input: " + seed.encode())
        if name == "step1.xyz":
            name = seed
        for target in (folder, source / "000000"):
            (target / name).parent.mkdir(parents=True, exist_ok=True)
            (target / name).write_bytes(data)
    job = study.job.model_copy(update={"payload_sha256": wire.pack(source)})
    assert not job.water
    ticket = wire.load(study.root / "ticket.json", wire.Ticket).model_copy(
        update={"payload": job.payload_sha256}
    )
    wire.save(wire.directory("portable", job.id) / "intent.json", job)
    wire.save(study.root / "ticket.json", ticket)
    wire.save(
        study.root / "finished.json",
        wire.Receipt(ticket=ticket, state="complete", checksum=wire.pack(folder.parent)),
    )
    return job


@pytest.mark.parametrize("nested", [False, True])
def test_catalog_results_include_only_bound_inputs_and_one_electronic_energy(
    study, tmp_path, nested
):
    (study.folder / _LOG).unlink()
    (study.folder / "unrelated.xyz").write_bytes(b"private-geometry")
    job = _as_catalog(study, tmp_path, nested=nested)
    digest, body = export_table(job)
    assert b"private" not in body and b"runlog" not in body
    validate_table(body, digest, job.payload_sha256)
    tree = tmp_path / "output"
    wire.unpack(BytesIO(body), tree, digest)
    assert (tree / "000000" / _CSV).read_bytes() == _TABLE
    with pytest.raises(ConfigError):
        validate_table(body, digest, "8" * 64)
    (tree / "000000" / _LOG).parent.mkdir(parents=True)
    (tree / "000000" / _LOG).write_bytes(_VERDICT)
    with pytest.raises(ConfigError):
        validate_table(provider_sdk.pack_results(tree), wire.pack(tree), job.payload_sha256)


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("kind", ["multiple", "csv", "truncated"])
def test_catalog_energy_requires_one_complete_xyz_even_with_a_matching_manifest(
    study, tmp_path, nested, kind
):
    """A scalar cannot stand for multiple starting geometries or an unparsed seed."""
    seed = study.folder / "step1.xyz"
    if kind == "multiple":
        seed.write_bytes(seed.read_bytes() * 2)
    elif kind == "csv":
        seed.write_bytes(b"smiles\nO\n")
    else:
        seed.write_bytes(b"3\nwater\nO 0.0 0.0 0.0\n")
    job = _as_catalog(
        study, tmp_path, nested=nested, seed_name="seed.csv" if kind == "csv" else "seed.xyz"
    )
    with pytest.raises(ConfigError, match="verified water or catalog"):
        export_table(job)
    # A peer must apply the same rule even when the supplied digest and payload match.
    tree = tmp_path / "approved"
    folder = tree / "000000"
    (folder / "success").touch()
    (folder / "status").write_bytes(b"0\n")
    (folder / "outputs").mkdir()
    (folder / _CSV).write_bytes(_TABLE)
    with pytest.raises(ConfigError, match="Invalid or inconsistent result release"):
        validate_table(provider_sdk.pack_results(tree), wire.pack(tree), job.payload_sha256)


def test_water_cannot_bypass_convergence_by_using_the_catalog_path(study):
    digest, body = export_result(study.job)
    with pytest.raises(ConfigError):
        export_table(study.job)
    with pytest.raises(ConfigError):
        validate_table(body, digest, study.job.payload_sha256)


@pytest.mark.parametrize(
    "table",
    [
        b"",
        _TABLE.replace(b"1,electronic", b"2,electronic"),
        _TABLE + b"1,electronic,-10\n",
        _TABLE.replace(b"electronic", b"gibbs"),
        _TABLE.replace(b"-76.27200096169327", b"nan"),
        _TABLE.replace(b"-76.27200096169327", b"-7_6.27"),
        b"Step,Energy type,Energy (Hartree),Step\n1,electronic,-76,1\n",
        b"Step,Energy type,Energy (Hartree)\n1,electronic,-70,extra\n",
    ],
)
def test_rejects_invalid_catalog_tables(study, tmp_path, table):
    (study.folder / _CSV).write_bytes(table)
    job = _as_catalog(study, tmp_path)
    with pytest.raises(ConfigError):
        export_table(job)


@pytest.mark.parametrize(
    "change",
    [
        (b"operation: sp", b"operation: opt"),
        (b"input: step1.xyz", b"input: ../other.xyz"),
        (b"max_gpus: 0", b"max_gpus: 1"),
        (b"charge: 0", b"charge: &number 0\nanother: *number"),
    ],
)
def test_approved_payload_cannot_relax_catalog_scope(study, tmp_path, change):
    config = study.folder / "input.yaml"
    config.write_bytes(config.read_bytes().replace(*change))
    with pytest.raises(ConfigError):
        export_table(_as_catalog(study, tmp_path))


def test_catalog_rechecks_engine_gpu_layout(study, tmp_path, monkeypatch):
    job = _as_catalog(study, tmp_path)
    monkeypatch.setattr(cloud_plan, "transport_plan", lambda *_: {"needs_gpu": True})
    with pytest.raises(ConfigError):
        export_table(job)
