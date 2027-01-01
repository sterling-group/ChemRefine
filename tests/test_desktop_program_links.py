"""Program links are per-profile private paths. No discovery or execution is needed here."""

from __future__ import annotations

import errno
import json
import os
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import pytest

from chemrefine import compute, engine_programs, io, portable_files
from chemrefine.errors import ConfigError
from chemrefine.gui import program_links as pl


@pytest.fixture
def desk(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "settings"))
    monkeypatch.setattr(pl.socket, "gethostname", lambda: "test-desktop")
    monkeypatch.setattr(engine_programs, "inspect_programs", Mock(side_effect=AssertionError))
    yield compute.get_target("here")
    engine_programs.inspect_programs.assert_not_called()


@pytest.fixture
def cluster(desk):
    compute.add({"name": "lab", "kind": "cluster", "host": "scheduler", "max_cores": 8})
    return compute.get_target("lab")


def test_local_links_do_not_inspect_paths_execute_or_touch_software(desk, tmp_path, monkeypatch):
    assert pl.links(desk) == {}
    assert not compute.config_directory().exists()
    file = tmp_path / "local wrapper"
    file.write_text("license data that must never be read")
    file.chmod(0o700)
    original = {"orca": str(file)}
    pl.save(desk, "orca", original)
    path = pl._file(desk)
    assert portable_files.is_private(path)
    assert portable_files.is_private(path.parent, directory=True)
    assert "license data" not in path.read_text()
    assert "test-desktop" not in path.read_text()
    assert pl.links(desk) == {"orca": original}
    changed_affinity = desk.model_copy(update={"max_cores": desk.max_cores + 1})
    assert pl.links(changed_affinity) == {"orca": original}
    pl.links(desk)["orca"].clear()
    assert pl.links(desk) == {"orca": original}
    with monkeypatch.context() as patch:
        patch.setattr(pl.socket, "gethostname", lambda: "another-desktop")
        assert pl.links(desk) == {}
    with pytest.raises(ConfigError, match="program changed"):
        pl.forget(desk, "orca", expected={"orca": str(tmp_path / "new")})
    assert pl.links(desk) == {"orca": original}
    pl.forget(changed_affinity, "orca", expected=original)
    pl.forget(desk, "orca")
    assert pl.links(desk) == {}
    assert file.read_text() == "license data that must never be read"


def test_only_known_fields_for_the_requested_program(cluster):
    for program, values in (
        ("missing", {"missing": "/opt/x"}),
        ("orca", {"qchem": "/opt/qchem"}),
        ("qchem", {"qc": "/opt/qchem"}),
        ("qchem", {"qchem": "/opt/qchem", "orca": "/other"}),
        ("orca", {"orca": "/opt/x", "license": "secret"}),
        ("orca", {"orca": "/opt/x", "password": "secret"}),
        ("orca", {"orca": "x"}),
        ("orca", {"orca": "/apps/../x"}),
        ("orca", {"orca": "/apps/$TOKEN/x"}),
        ("orca", {"orca": "https://secret"}),
        ("orca", {"orca": "/bad\npath"}),
        ("orca", {"orca": "/" + "x" * 4096}),
        ("orca", {"orca": False}),
        ("orca", None),
        ("orca", {}),
    ):
        with pytest.raises(ConfigError, match="registered") as exc:
            pl.save(cluster, program, values)
        assert "secret" not in str(exc.value)
    with pytest.raises(ConfigError):
        pl.forget(cluster, "missing")
    assert pl.links(cluster) == {}
    assert not pl._file(cluster).exists()


def test_exact_profile_isolation_edit_and_forget(cluster, desk):
    orca = {"orca": "/opt/chem/orca"}
    qchem = {"qchem": "/apps/qchem-wrapper", "qc": "/apps/qc", "qcaux": "/data/aux"}
    pl.save(cluster, "orca", orca)
    pl.save(cluster, "qchem", qchem)
    assert pl.links(cluster) == {"orca": orca, "qchem": qchem}
    assert not pl.links(desk)
    assert "scheduler" not in pl._file(cluster).read_text()
    for edit in (
        {"kind": "ssh"},
        {"host": "different"},
        {"name": "alias"},
        {"max_cores": 42},
        {"max_gpus": 3},
    ):
        assert pl.links(cluster.model_copy(update=edit)) == {}
    changed = {"qchem": "/other/qchem"}
    pl.save(cluster, "qchem", changed)
    assert pl.links(cluster) == {"orca": orca, "qchem": changed}
    pl.forget(cluster, "orca")
    assert pl.links(cluster) == {"qchem": changed}
    before = pl._file(cluster).read_bytes()
    compute.remove("lab")
    compute.add({"name": "lab", "kind": "ssh", "host": "new", "max_cores": 8})
    with pytest.raises(ConfigError, match="changed"):
        pl.save(cluster, "orca", orca)
    with pytest.raises(ConfigError, match="changed"):
        pl.forget(cluster, "qchem")
    assert pl._file(cluster).read_bytes() == before
    assert pl.links(compute.get_target("lab")) == {}
    for target in (
        compute.Target(name="desk", kind="local", max_cores=1),
        compute.Target(name="queue", kind="slurm", max_cores=1),
    ):
        with pytest.raises(ConfigError):
            pl.links(target)


def test_corrupt_untrusted_links_do_not_get_replaced_or_disclosed(cluster):
    saved = {"orca": "/opt/orca"}
    pl.save(cluster, "orca", saved)
    file = pl._file(cluster)
    data = json.loads(file.read_text())
    for content in (
        b'{"links":{},"links":{}}',
        b"",
        b"X" * (pl._LIMIT + 1),
        json.dumps(dict(data, target="wrong")).encode(),
        json.dumps(dict(data, schema="v2")).encode(),
        json.dumps(dict(data, links=[])).encode(),
        json.dumps(dict(data, credentials="secret")).encode(),
        json.dumps(dict(data, links={"orca": {"orca": "secret"}})).encode(),
        json.dumps(dict(data, links={"qchem": {"qchem": "/q", "token": "secret"}})).encode(),
    ):
        file.write_bytes(content)
        for call in (
            lambda: pl.links(cluster),
            lambda: pl.save(cluster, "orca", saved),
            lambda: pl.forget(cluster, "orca"),
        ):
            with pytest.raises(ConfigError) as exc:
                call()
            assert "secret" not in str(exc.value)
        assert file.read_bytes() == content


def test_failed_atomic_write_preserves_original(cluster, monkeypatch):
    saved = {"orca": "/opt/orca"}
    pl.save(cluster, "orca", saved)
    with monkeypatch.context() as patch:
        patch.setattr(io, "atomic_write", Mock(side_effect=OSError(errno.ENOSPC, "secret")))
        with pytest.raises(ConfigError, match="Cannot save") as exc:
            pl.forget(cluster, "orca")
        assert "secret" not in str(exc.value)
    assert pl.links(cluster) == {"orca": saved}
    with monkeypatch.context() as patch:
        patch.setattr(pl, "_LIMIT", pl._file(cluster).stat().st_size)
        with pytest.raises(ConfigError, match="size limit"):
            pl.save(cluster, "qchem", {"qchem": "/bin/qchem"})


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes, links and FIFO")
def test_link_and_permission_checks(cluster, tmp_path):
    pl.save(cluster, "orca", {"orca": "/apps/orca"})
    file = pl._file(cluster)
    file.chmod(0o644)
    with pytest.raises(ConfigError):
        pl.links(cluster)
    file.chmod(0o600)
    outside = tmp_path / "private"
    os.link(file, outside)
    with pytest.raises(ConfigError):
        pl.links(cluster)
    file.unlink()
    file.symlink_to(outside)
    with pytest.raises(ConfigError):
        pl.links(cluster)
    file.unlink()
    os.mkfifo(file, mode=0o600)
    with pytest.raises(ConfigError):
        pl.links(cluster)
    file.unlink()
    file.parent.chmod(0o777)
    with pytest.raises(ConfigError):
        pl.links(cluster)
    file.parent.rmdir()
    file.parent.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ConfigError):
        pl.save(cluster, "orca", {"orca": "/apps/orca"})
    assert not (tmp_path / file.name).exists()


def test_concurrent_edits_preserve_both_links(cluster):
    rows = {"orca": {"orca": "/apps/orca"}, "qchem": {"qchem": "/apps/qchem"}}
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(pl.save, cluster, name, record) for name, record in rows.items()]
        for future in futures:
            future.result(timeout=5)
    assert pl.links(cluster) == rows
