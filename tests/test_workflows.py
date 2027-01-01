"""Test library discovery and copying with real inputs and no backend execution."""

from __future__ import annotations

import stat
from pathlib import Path

import pytest

from chemrefine import agent_tools, io, workflows
from chemrefine.config import load_config
from chemrefine.errors import ConfigError
from chemrefine.gui.app import create_app

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
_HEADERS = {"X-ChemRefine-Token": "library-test"}


def test_all_source_bundles_roundtrip_with_only_the_declared_files(tmp_path):
    rows = workflows.search()
    assert len(rows) == len({row["id"] for row in rows}) == 162
    for row in rows:
        destination = tmp_path / row["id"]
        config = workflows.copy_workflow(row["id"], destination, version=row["version"])
        assert config == destination / "input.yaml"
        assert stat.S_IMODE(destination.stat().st_mode) == 0o700
        files = {
            p.relative_to(destination).as_posix() for p in destination.rglob("*") if p.is_file()
        }
        assert files == set(row["files"])
        for name in files:
            assert (destination / name).read_bytes() == (
                _EXAMPLES / row["folder"] / name
            ).read_bytes()
        report = agent_tools.validate_config_path(str(config))
        assert report["ok"], (row["id"], report["issues"])


def test_search_matches_all_terms_and_returns_independent_metadata():
    (row,) = workflows.search("   WATER   pYsCf  ")
    assert row["id"] == "pyscf-water"
    assert row["operations"] == ["sp"]
    assert row["gpu"] is False
    row["files"].clear()
    assert "input.yaml" in workflows.load(row["id"])["files"]
    assert workflows.search("no-match-here") == []
    assert workflows.search("10.1021/acs.jctc.5c01881 host")[0]["gpu"] is True


def test_authenticated_gui_can_preview_and_copy_without_overwriting(tmp_path):
    client = create_app(token="library-test").test_client()
    url = "/api/workflows"
    destination = tmp_path / "new"
    body = {"identifier": "first-run", "version": "1.0.0", "destination": str(destination)}
    assert client.get(url).status_code == 401
    assert client.post(url + "/copy", json=body).status_code == 401
    rows = client.get(url, headers=_HEADERS).get_json()["workflows"]
    previews = {row["id"]: row["xyz"] for row in rows}
    assert len(previews) == 162
    assert previews["redox-amines"] == ""
    frames = (_EXAMPLES / "tutorials/fairchem_finetune/waters.xyz").read_text().splitlines()
    assert previews["fairchem-training"].splitlines() == frames[:5]

    def copy(**changes):
        return client.post(url + "/copy", headers=_HEADERS, json={**body, **changes})

    assert copy(version="0.0.0").status_code == 400
    assert copy(identifier="../first_run").status_code == 400
    assert not destination.exists()
    path = destination / "input.yaml"
    assert copy().get_json() == {"path": str(path)}
    path.write_text("my edits")
    assert copy().status_code == 400
    assert path.read_text() == "my edits"


@pytest.fixture
def wheel(tmp_path, monkeypatch):
    """Mimic the packaged layout, with non-importable text assets in a wheel."""
    data = tmp_path / "package" / "data"
    folder = data / "examples" / "toy"
    folder.mkdir(parents=True)
    (data / "workflows.toml").write_text(
        """[[workflow]]
id = "toy"
version = "1"
folder = "toy"
title = "Toy"
system = "Toy"
category = "Testing"
description = "A fixture"
files = ["input.yaml", "seed.xyz", "templates/test.py"]
"""
    )
    (folder / "input.yaml.txt").write_text("input: ./seed.xyz\nsteps: [{step: 1, engine: orca}]")
    (folder / "seed.xyz.txt").write_text("1\nsample\nH 0 0 0\n")
    (folder / "templates").mkdir()
    (folder / "templates/test.py.txt").write_bytes(b"$CHARGE\r\n")
    monkeypatch.setattr(workflows, "_DATA", data)
    monkeypatch.setattr(workflows, "_BUNDLED", folder.parent)
    return folder


def test_wheel_inputs_recover_names_and_bytes_and_ignore_extra_files(wheel, tmp_path):
    (wheel / "unlisted.xyz.txt").write_text("private")
    row = workflows.load("toy")
    assert workflows.preview_xyz(row) == "1\nsample\nH 0 0 0"
    for key, value in (("input", "unlisted.xyz"), ("folder", "../private")):
        with pytest.raises(ConfigError, match="Refresh"):
            workflows.preview_xyz({**row, key: value})
    directory = tmp_path / "copy"
    workflows.copy_workflow("toy", directory)
    assert (directory / "templates/test.py").read_bytes() == b"$CHARGE\r\n"
    assert not (directory / "unlisted.xyz").exists()


@pytest.mark.parametrize(
    "original, replacement",
    [
        ("toy", "../outside"),
        ("seed.xyz", "/absolute.xyz"),
        ("seed.xyz", "../outside.xyz"),
        ("templates/test.py", "templates/../../escape"),
        ("input.yaml", "omitted.yaml"),
        ("seed.xyz", "input.yaml"),
        ("[[workflow]]", "[corrupt"),
    ],
)
def test_unsafe_or_corrupt_catalog_is_rejected_before_copy(wheel, tmp_path, original, replacement):
    catalog = wheel.parents[1] / "workflows.toml"
    catalog.write_text(catalog.read_text().replace(original, replacement))
    with pytest.raises(ConfigError, match="Invalid workflow catalog"):
        workflows.copy_workflow("toy", tmp_path / "copy")
    assert not (tmp_path / "copy").exists()


def test_duplicate_id_is_ambiguous(wheel):
    catalog = wheel.parents[1] / "workflows.toml"
    catalog.write_text(catalog.read_text() * 2)
    with pytest.raises(ConfigError, match="Invalid workflow catalog"):
        workflows.search()


def test_missing_wheel_data_cannot_fall_back_to_an_unrelated_examples_tree(wheel):
    wheel.parent.rename(wheel.parent.with_name("missing"))
    with pytest.raises(ConfigError, match="Reinstall"):
        workflows.search()


@pytest.mark.parametrize(
    "text", [b"\xff", b"bad: [", b"input: ../seed.xyz\nsteps: [{step: 1, engine: orca}]"]
)
def test_corrupt_or_external_config_inputs_are_refused(wheel, text):
    (wheel / "input.yaml.txt").write_bytes(text)
    with pytest.raises(ConfigError):
        workflows.search()


def test_symlink_outside_the_library_is_never_previewed_or_copied(wheel, tmp_path):
    outside = tmp_path / "external"
    outside.write_text("1\nprivate\nH 0 0 0\n")
    seed = wheel / "seed.xyz.txt"
    seed.unlink()
    seed.symlink_to(outside)
    with pytest.raises(ConfigError, match="symlinks"):
        workflows.preview_xyz(workflows.load("toy"))
    with pytest.raises(ConfigError, match="symlinks"):
        workflows.copy_workflow("toy", tmp_path / "copy")
    assert not (tmp_path / "copy").exists()


def test_truncated_frame_is_refused(wheel):
    (wheel / "seed.xyz.txt").write_text("5\nsample\nH 0 0 0\n")
    with pytest.raises(ConfigError, match="Invalid first frame"):
        workflows.preview_xyz(workflows.load("toy"))


def test_interrupted_copy_removes_only_the_incomplete_new_directory(wheel, tmp_path, monkeypatch):
    def interrupted(path, data):
        raise OSError("storage full")

    monkeypatch.setattr(io, "write_user_file", interrupted)
    with pytest.raises(ConfigError, match="Cannot copy"):
        workflows.copy_workflow("toy", tmp_path / "copy")
    assert not (tmp_path / "copy").exists()
    assert (wheel / "input.yaml.txt").exists()


def test_shared_wheel_asset_is_recovered_with_original_path_and_bytes(wheel, tmp_path):
    (wheel / "seed.xyz.txt").rename(wheel / "shared.xyz.txt")
    index = wheel.parent / "aliases.txt"
    index.write_text('{"toy/seed.xyz":"toy/shared.xyz"}')
    destination = tmp_path / "copy"
    workflows.copy_workflow("toy", destination)
    assert (destination / "seed.xyz").read_bytes() == (wheel / "shared.xyz.txt").read_bytes()
    assert not (destination / "shared.xyz").exists()
    for invalid in ("{}", '{"toy/seed.xyz":"../escape"}', "[]"):
        index.write_text(invalid)
        with pytest.raises(ConfigError, match="asset index"):
            workflows.copy_workflow("toy", tmp_path / "refuse")


def test_water_example_needs_no_system_scratch_directory(tmp_path):
    path = workflows.copy_workflow("pyscf-water", tmp_path / "Study H₂O", version="1.0.1")
    config = load_config(path)
    assert config.scratch_dir is None
    assert config.output_dir == path.parent.resolve() / "outputs"


def test_desktop_copy_uses_home_avoids_collisions_and_preserves_existing_data(
    tmp_path, monkeypatch
):
    from chemrefine import portable_files

    home = tmp_path / "My Home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.chdir(tmp_path)
    client = create_app(token="library-test", desktop=True).test_client()
    first = home / "ChemRefine-first-run"
    first.mkdir()
    marker = first / "marker"
    marker.write_text("keep")
    assert workflows.suggested_folder("first-run") == "~/ChemRefine-first-run-2"
    payload = {"identifier": "first-run", "version": "1.0.0"}

    def copy(destination):
        return client.post(
            "/api/workflows/copy", headers=_HEADERS, json={**payload, "destination": destination}
        )

    assert "already exists" in copy(str(first)).get_json()["error"]
    assert "existing parent" in copy("missing/parent").get_json()["error"]
    assert copy("Study H₂O").get_json()["path"] == str(home / "Study H₂O" / "input.yaml")
    assert marker.read_text() == "keep"

    def refuse(*args, **kwargs):
        raise PermissionError

    monkeypatch.setattr(portable_files, "mkdir_private", refuse)
    assert "No permission" in copy("unwritable").get_json()["error"]


def test_read_only_or_full_home_never_blocks_workflow_browsing(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    for n in range(1, 101):
        suffix = "" if n == 1 else f"-{n}"
        (tmp_path / f"ChemRefine-full{suffix}").touch()
    assert workflows.suggested_folder("full") == ""
    monkeypatch.setenv("HOME", str(tmp_path / "ChemRefine-full"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "ChemRefine-full"))
    assert workflows.suggested_folder("missing") == ""
