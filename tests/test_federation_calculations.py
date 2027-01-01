"""Generated calculations have an explicit grant scope and a narrow result schema."""

from __future__ import annotations

import base64
import json
from io import BytesIO
from unittest.mock import Mock

import pytest
from test_federation import _LIMITS, _MEMBER, _PROFILE, Link, _native, _request
from test_federation import lab as lab

from chemrefine import federation as fed
from chemrefine import federation_results as release
from chemrefine import provider_sdk as sdk
from chemrefine import remote_wire as wire
from chemrefine.calculation_data import load_study_data
from chemrefine.calculation_request import calculation
from chemrefine.errors import ConfigError

_RUN = "8" * 20
_DATA = "outputs/step1/0/calculation.json"
_TABLE = "outputs/steps.csv"


def _source(tmp_path, operation):
    xyz = tmp_path / "h2.xyz"
    xyz.write_text("2\nHydrogen\nH 0 0 0\nH 0 0 0.74\n")
    return calculation(
        operation, xyz, engine="pyscf", method="PBE", basis="def2-SVP", charge=0, multiplicity=1
    ).study(cpus=4)


def _seal(job):
    root = wire.directory("worker", job.id)
    ticket = wire.load(root / "ticket.json", wire.Ticket)
    wire.save(
        root / "finished.json",
        wire.Receipt(ticket=ticket, state="complete", checksum=wire.pack(root / "work")),
    )


def _study(lab, tmp_path, operation):
    """Use a real generated study and a synthetic, originally checksummed result."""
    source = _source(tmp_path, operation)
    native = _native(source, "c" * 20, _PROFILE)
    folder = wire.directory("worker", native.id) / "work/000000"
    data: dict[str, object] = {
        "operation": operation,
        "symbols": ["H", "H"],
        "positions_angstrom": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]],
        "energy_hartree": -1.1,
        "converged": True,
        "gradient_hartree_per_bohr": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        "engine_version": "2.15.1",
    }
    if operation == "optimize":
        data.update(steps=2, positions_angstrom=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.75]])
    if operation == "frequencies":
        data.update(frequencies_cm1=[4000.0], normal_modes=[[[0.0, 0.0, -0.7], [0.0, 0.0, 0.7]]])
    (folder / _DATA).write_text(json.dumps(data, indent=2))
    (folder / _TABLE).write_text(
        "Step,Conformer,Energy type,Energy (Hartree)\n1,private-label,electronic,-1.1\n"
    )
    (folder / _DATA).with_name("secret.chk").write_bytes(b"private-checkpoint")
    _seal(native)
    p = fed.Publication(
        name="study",
        profile=_PROFILE,
        source=source,
        payload_sha256=native.payload_sha256,
        engine=lab.study.engine,
        cpus=4,
        memory_gb=8,
        minutes=15,
        operation=operation,
    )
    lab.site.services[p.name] = p
    for member in (None, _MEMBER):
        lab.site.grant(member, p.name, _LIMITS)
    return p, native, folder


@pytest.mark.parametrize("operation", ["gradient", "optimize", "frequencies"])
def test_review_and_release_only_the_approved_operation(lab, tmp_path, operation):
    p, job, source = _study(lab, tmp_path, operation)
    link = Link(lab.site)
    adapter = fed.Partner("lab", link).provider(p.name)
    assert adapter.listing.operation == operation
    assert adapter.quote(_request(p)).payload_sha256 == p.payload_sha256
    assert not lab.launches and lab.site.usage(_MEMBER, p.name).total_jobs == 0
    assert all("geometry_angstrom" not in json.dumps(msg) for msg in link.requests)
    key = lab.site.key(p.name)
    ledger = lab.site.ledger
    ledger.admit(_MEMBER, key, ledger.access(_MEMBER, key), _RUN, job.id, p.payload_sha256)
    receipt = adapter.status(_RUN)
    body = adapter.results(_RUN)
    assert receipt.state == "complete" and b"private" not in body
    assert "operation" in p.model_dump()
    actual = load_study_data(source, energy_hartree=-1.1)
    tree = tmp_path / "received"
    wire.unpack(BytesIO(body), tree, receipt.result_sha256)
    public = tree / "000000"
    assert {f.relative_to(public).as_posix() for f in public.rglob("*") if f.is_file()} == {
        "input.yaml",
        "step1.xyz",
        "templates/step1.py",
        "templates/cpu.slurm.header",
        "status",
        "success",
        _TABLE,
        _DATA,
    }
    assert load_study_data(public, energy_hartree=-1.1) == actual
    assert (public / _DATA).read_bytes() == actual.model_dump_json(exclude_none=True).encode()
    assert (public / _TABLE).read_text() == "Step,Energy type,Energy (Hartree)\n1,electronic,-1.1\n"
    assert not lab.site.usage(_MEMBER, p.name).concurrent
    # The original energy contract cannot accidentally opt into derivative data.
    with pytest.raises(ConfigError):
        release.export_table(job)
    with pytest.raises(ConfigError):
        release.validate_table(body, receipt.result_sha256, p.payload_sha256)
    lab.site.services[p.name] = p.model_copy(update={"operation": "energy"})
    assert lab.site.key(p.name) != key
    with pytest.raises(ConfigError):
        adapter.results(_RUN)


def test_energy_grants_and_wire_format_unchanged(lab):
    p = lab.study
    assert p.operation == "energy" and "operation" not in p.model_dump()
    assert p.model_dump_json() == p.model_dump_json(exclude={"operation"})
    link = Link(lab.site)
    adapter = fed.Partner("lab", link).provider(p.name)
    assert "operation" not in link.replies[0]["services"][0]
    with pytest.raises(ValueError):
        fed.Publication.model_validate({**p.model_dump(), "operation": "gradient"})
    bad = adapter.listing.model_copy(update={"operation": "gradient"})
    reply = {"digest": "a" * 64, "body": base64.b64encode(b"untrusted").decode()}
    with pytest.raises(ConfigError, match="energy service"):
        fed.FederatedProvider(Mock(call=Mock(return_value=reply)), bad).results(_RUN)


@pytest.mark.parametrize("filename", ["step1.py", "cuda.slurm.header"])
def test_operator_cannot_publish_arbitrary_script_as_generated_calculation(lab, tmp_path, filename):
    source = _source(tmp_path, "gradient")
    (source.parent / "templates" / filename).write_text("raise RuntimeError('unapproved')\n")
    job = _native(source, "c" * 20, _PROFILE)
    p = fed.Publication(
        name="study",
        profile=_PROFILE,
        source=source,
        payload_sha256=job.payload_sha256,
        engine=lab.study.engine,
        cpus=4,
        memory_gb=8,
        minutes=15,
        operation="gradient",
    )
    with pytest.raises(ConfigError):
        fed._plan(p)
    with pytest.raises(ConfigError):
        fed._plan(p.model_copy(update={"operation": "energy"}))
    lab.find.assert_not_called()
    assert not lab.launches


@pytest.mark.parametrize(
    "problem", ["missing", "extra", "noncanonical", "energy", "operation", "convergence", "size"]
)
def test_reject_invalid_derivative_data_even_with_new_digest(lab, tmp_path, problem):
    p, job, folder = _study(lab, tmp_path, "gradient")
    digest, body = release.export_table(job, operation=p.operation)
    tree = tmp_path / "peer"
    wire.unpack(BytesIO(body), tree, digest)
    for source in (tree / "000000", folder):
        path = source / _DATA
        if problem == "missing":
            path.unlink()
        elif problem == "size":
            path.write_bytes(b"x" * (release.MAX_RELEASE_BYTES + 1))
        elif problem == "noncanonical":
            path.write_bytes(path.read_bytes() + b"\n")
        else:
            fields = {
                "extra": {"private": "private-secret"},
                "energy": {"energy_hartree": -2.0},
                "operation": {"operation": "optimize"},
                "convergence": {"converged": False},
            }
            obj = json.loads(path.read_text())
            obj.update(fields[problem])
            path.write_text(json.dumps(obj))
    with pytest.raises(ConfigError):
        release.validate_table(
            sdk.pack_results(tree), wire.pack(tree), p.payload_sha256, operation=p.operation
        )
    _seal(job)
    if problem == "noncanonical":
        assert release.export_table(job, operation=p.operation) == (digest, body)
    else:
        with pytest.raises(ConfigError) as error:
            release.export_table(job, operation=p.operation)
        assert "private" not in str(error.value)


def test_derivative_round_trip_through_member_sdk_with_simulated_native_result(
    lab, tmp_path, monkeypatch
):
    """Carry a typed calculation through quote review, approval and disconnected recovery."""
    import test_federation

    from chemrefine import portable

    p, _, sample = _study(lab, tmp_path, "frequencies")

    def simulated(source, run_id, profile):
        job = _native(source, run_id, profile)
        folder = wire.directory("worker", run_id) / "work/000000"
        for name in (_TABLE, _DATA):
            (folder / name).write_bytes((sample / name).read_bytes())
        _seal(job)
        return job

    monkeypatch.setattr(test_federation, "_native", simulated)
    link = Link(lab.site)
    lab.registry.register("partner", fed.Partner("lab", link).provider(p.name))
    request = calculation(
        "frequencies",
        tmp_path / "h2.xyz",
        engine="pyscf",
        method="PBE",
        basis="def2-SVP",
        charge=0,
        multiplicity=1,
    )
    plan = request.plan(provider="partner")
    assert plan.payload_sha256 == p.payload_sha256
    assert not lab.launches
    link.drop = True
    submitted = plan.submit(accept_unknown_cost=True)
    assert submitted.status()["state"] == "unknown"
    lab.registry.unregister("partner")
    lab.registry.register("partner", fed.Partner("lab", Link(lab.site)).provider(p.name))
    result = portable.job(submitted.id).result(timeout=0)
    assert result.converged and result.frequencies_cm1 == (4000.0,)
    assert result.request == request and b"private" not in sdk.pack_results(result.folder.parent)
    assert len(lab.launches) == 1
