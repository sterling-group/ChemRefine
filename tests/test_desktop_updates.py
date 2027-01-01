"""In-memory releases and ephemeral signing identities. No live network or OS launcher."""

from __future__ import annotations

import hashlib
import io
import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from nacl.signing import SigningKey

from chemrefine import desktop_updates as u
from chemrefine import remote_wire as wire
from chemrefine.errors import ConfigError

PAYLOAD = b"synthetic installer"


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setattr(u, "sys", SimpleNamespace(prefix=tmp_path / "python", platform="linux"))
    monkeypatch.setattr(
        u.subprocess, "Popen", Mock(side_effect=AssertionError("no application launch"))
    )
    monkeypatch.setattr(
        u.http.client, "HTTPSConnection", Mock(side_effect=AssertionError("no network"))
    )
    with pytest.raises(ConfigError):
        u.identity()
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "edition": "main",
                "target": "macos-arm64",
                "revision": "1" * 40,
                "desktop_build": "2.0.0.dev4-r2",
            }
        )
    )
    return u.identity()


def offer(app, revision="2", build="2.0.0.dev4-r10", channel=None):
    return u.Offer(
        revision=revision * 40,
        build=build,
        channel=channel or app.channel,
        artifact=u.Artifact(size=len(PAYLOAD), sha256=hashlib.sha256(PAYLOAD).hexdigest()),
    )


def catalog(app, item):
    return {
        "tag_name": item.tag(app),
        "target_commitish": item.revision,
        "draft": False,
        "prerelease": item.channel != "stable",
        "assets": [
            {
                "name": item.filename(app),
                "size": item.artifact.size,
                "digest": "sha256:" + item.artifact.sha256,
                "state": "uploaded",
                "browser_download_url": item.url(app),
            },
            {"name": "SHA256SUMS"},
        ],
    }


def test_channel_edition_and_semantic_version_selection(app, monkeypatch):
    assert u.settings(app).mode == "manual"
    pref = u.Preferences(channel="preview", mode="download")
    u.configure(app, pref)
    assert u.settings(app) == pref
    with pytest.raises(ConfigError):
        u.configure(app, u.Preferences(channel="beta"))
    with pytest.raises(ConfigError):
        u.discover(app, u.Preferences(channel="stable"))
    wrong = app.model_copy(update={"edition": "python"})
    prior = offer(app, "0", "2.0.0.dev4")
    newest = offer(app)
    old = offer(app, "1", app.build)
    rows = [
        catalog(app, prior),
        catalog(app, newest),
        catalog(app, old),
        catalog(wrong, offer(wrong)),
        {**catalog(app, newest), "draft": True},
    ]
    monkeypatch.setattr(u, "_read", lambda *a: json.dumps(rows).encode())
    seen = u.discover(app, pref)
    assert [x.build for x in seen] == [newest.build, app.build, prior.build]
    assert [u.describe(app, x)["action"] for x in seen] == ["upgrade", "current", "rollback"]
    assert u._order("2.0.0rc1") > u._order(newest.build)
    assert u._candidate(app, "preview", {**rows[0], "assets": []}) is None
    assert u._candidate(app, "preview", {**rows[0], "assets": rows[0]["assets"] * 2}) is None
    other = app.model_copy(update={"target": "linux-x86_64", "portable": True})
    assert u._candidate(other, "preview", catalog(other, newest)) == newest
    assert u._candidate(app, "preview", catalog(other, newest)) is None
    rows[0]["assets"][0]["browser_download_url"] = "https://example.invalid/app"
    with pytest.raises(ConfigError, match="destination"):
        u.discover(app, pref)
    rows.clear()
    assert u.discover(app, pref) == []
    monkeypatch.setattr(u, "_read", lambda *a: b"{}")
    with pytest.raises(ConfigError, match="catalog"):
        u.discover(app, pref)


def test_quac_preview_links_the_sterling_source_to_its_installer_only(app):
    """Fork builds may tag a controller revision only with one matching source record."""
    item = offer(app)
    entry = catalog(app, item)
    entry["target_commitish"] = "c" * 40
    assert u._candidate(app, "preview", entry) is None
    name = f"sterling-source-{item.revision}.json"
    marker = {
        "name": name,
        "state": "uploaded",
        "browser_download_url": item.url(app).rsplit("/", 1)[0] + "/" + name,
    }
    assets = entry["assets"]
    entry["assets"] = [*assets, marker]
    assert u._candidate(app, "preview", entry) == item
    for override in [
        {"name": "sterling-source-short.json"},
        {"name": name.replace(item.revision, "d" * 40)},
        {"state": "starter"},
        {"browser_download_url": "https://example.invalid/" + name},
    ]:
        assert (
            u._candidate(app, "preview", {**entry, "assets": [*assets, marker | override]}) is None
        )
    assert u._candidate(app, "preview", {**entry, "assets": [*assets, marker, marker]}) is None
    assert u._candidate(app, "preview", {**entry, "tag_name": "desktop-main-other"}) is None
    assert u._candidate(app.model_copy(update={"edition": "python"}), "preview", entry) is None
    assert u._candidate(app, "beta", entry) is None


def test_verify_signed_assets_and_reject_bad_or_mismatched_proof(app, monkeypatch):
    signer = SigningKey.generate()
    target = app.model_copy(
        update={"channel": "stable", "public_key": signer.verify_key.encode().hex()}
    )
    item = offer(target, build="2.1.0")
    proof = json.dumps(
        {
            "schema": "chemrefine.desktop/1",
            "revision": item.revision,
            "build": item.build,
            "channel": item.channel,
            "edition": target.edition,
            "files": {item.filename(app): item.artifact.model_dump()},
        }
    )
    signed = {"proof": proof, "signature": signer.sign(proof.encode()).signature.hex()}

    def fetch(url, limit):
        return json.dumps(
            signed if url.endswith("/desktop-update.json") else [catalog(target, item)]
        ).encode()

    monkeypatch.setattr(u, "_read", fetch)
    (found,) = u.discover(target, u.settings(target))
    assert found.proof == proof and found.signature == signed["signature"]
    with pytest.raises(ConfigError, match="signature"):
        u._trusted(target, found.model_copy(update={"signature": "a" * 128}))
    with pytest.raises(ConfigError, match="match"):
        u._trusted(
            target,
            found.model_copy(update={"artifact": found.artifact.model_copy(update={"size": 5})}),
        )
    for changes in ({"channel": "preview"}, {"public_key": None}, {"edition": "python"}):
        with pytest.raises(ConfigError):
            u._trusted(target.model_copy(update=changes), found)
    with pytest.raises(ConfigError):
        u._trusted(target, offer(app))
    monkeypatch.setattr(u, "_response", lambda *_: nullcontext(io.BytesIO(PAYLOAD)))
    u.stage(target, found, lambda *_: None)
    open_file = Mock()
    monkeypatch.setattr(u.subprocess, "Popen", open_file)
    u.open_installer(target, found)
    assert open_file.call_args.args[0] == ["/usr/bin/xdg-open", str(u._location(target, found))]
    assert u.cached(app) == []


@pytest.mark.parametrize("payload", [b"abc", PAYLOAD + b"x", b"?" * len(PAYLOAD)])
def test_partial_and_altered_installer_never_published(app, monkeypatch, payload):
    item = offer(app)
    monkeypatch.setattr(u, "_response", lambda *_: nullcontext(io.BytesIO(payload)))
    with pytest.raises(ConfigError):
        u.stage(app, item, print)
    assert not u._location(app, item).exists()
    assert not u.cached(app)


def test_opening_a_preview_only_reveals_its_folder_and_rechecks_bytes(app, monkeypatch):
    item = offer(app)
    request = Mock(return_value=nullcontext(io.BytesIO(PAYLOAD)))
    monkeypatch.setattr(u, "_response", request)
    u.stage(app, item, print)
    u.stage(app, item, print)
    request.assert_called_once()
    assert u.cached(app) == [item]
    assert u.describe(app, item)["downloaded"]
    launch = Mock()
    monkeypatch.setattr(u.subprocess, "Popen", launch)
    u.sys.platform = "darwin"
    u.open_installer(app, item)
    file = u._location(app, item)
    assert launch.call_args.args[0] == ["/usr/bin/open", str(file.parent)]
    u.sys.platform = "win32"
    monkeypatch.setattr(u.os, "startfile", Mock(), raising=False)
    u.open_installer(app, item)
    u.os.startfile.assert_called_once_with(str(file.parent))
    file.write_bytes(b"?" * len(PAYLOAD))
    with pytest.raises(ConfigError, match="checksum"):
        u.open_installer(app, item)
    file.write_bytes(b"short")
    with pytest.raises(ConfigError, match="changed"):
        u.open_installer(app, item)
    wire.save(file.parent / "receipt.json", offer(app, "d"))
    with pytest.raises(ConfigError, match="receipt"):
        u.cached(app)
    with monkeypatch.context() as m:
        m.setattr(u.portable_files, "mkdir_private", lambda *a, **k: None)
        m.setattr(u.portable_files, "is_private", lambda *a, **k: False)
        with pytest.raises(ConfigError, match="private"):
            u.configure(app, u.settings(app))


def test_origin_restrictions_redirect_limit_and_metadata_limit(app, monkeypatch):
    def respond(code, link="", body=b""):
        resp = io.BytesIO(body)
        resp.status = code
        resp.getheader = lambda key: link
        return resp

    endpoint = "https://github.com/quac88/ChemRefine/releases"
    redirected = respond(302, "https://release-assets.githubusercontent.com/item?access=example")
    conn = Mock()
    monkeypatch.setattr(u.http.client, "HTTPSConnection", Mock(return_value=conn))
    for source in ("http://github.com", "https://user@github.com", "https://example.invalid/"):
        with pytest.raises(ConfigError, match="host"):
            u._read(source, 3)
    conn.getresponse.side_effect = [
        redirected,
        respond(200, body=b"ok"),
        respond(404),
        respond(302, "http://example.invalid/"),
        respond(200, body=b"large"),
        *([redirected] * 4),
    ]
    assert u._read(endpoint, 2) == b"ok"
    for reason in ("unavailable", "redirect", "size", "Too many"):
        with pytest.raises(ConfigError, match=reason):
            u._read(endpoint, 2)
    assert conn.close.call_count == 9


def test_cache_ignores_other_products_and_unfinished_downloads(app):
    u.configure(app, u.settings(app))
    root = u._home(app)
    (root / "ignored").mkdir()
    (root / ("3" * 40)).mkdir()
    bad = root / ("4" * 40)
    bad.mkdir()
    wire.save(bad / "receipt.json", offer(app, "4", channel="stable"))
    assert u.cached(app) == []


def test_release_tool_signs_only_a_complete_verified_matrix(app, tmp_path, monkeypatch):
    import runpy
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "packaging/desktop/sign_release.py"
    script = runpy.run_path(str(path))
    root = tmp_path / "installers"
    root.mkdir()
    signer = SigningKey.generate()
    key = signer.verify_key.encode().hex()
    production = app.model_copy(update={"channel": "stable", "public_key": key})
    args = {
        "channel": "stable",
        "edition": "main",
        "build": "2.1.0",
        "revision": "2" * 40,
        "seed": signer.encode().hex(),
        "public": key,
    }
    for change in (
        {"build": "2.0.0.dev4"},
        {"channel": "test"},
        {"seed": "invalid"},
        {"public": "3" * 64},
        {},
    ):
        with pytest.raises(ValueError):
            script["sign"](root, **{**args, **change})
    for suffix in script["TARGETS"]:
        file = root / ("ChemRefine-2.1.0-main-" + suffix)
        file.write_bytes(PAYLOAD)
    file.write_bytes(b"")
    with pytest.raises(ValueError):
        script["sign"](root, **args)
    file.write_bytes(PAYLOAD)
    script["sign"](root, **args)
    monkeypatch.setattr(u, "_read", lambda *a: (root / "desktop-update.json").read_bytes())
    for target in ("macos-arm64", "macos-x86_64", "windows-x86_64", "linux-x86_64"):
        identity = production.model_copy(update={"target": target})
        approved = u._signed(identity, offer(identity, build="2.1.0"))
        u._trusted(identity, approved)
    assert args["seed"] not in (root / "desktop-update.json").read_text()
    assert len((root / "SHA256SUMS").read_text().splitlines()) == 5


def test_a_channel_switch_keeps_the_current_edition_available_to_back_up(app, monkeypatch):
    signed = app.model_copy(update={"channel": "stable"})
    current = offer(signed, "1", signed.build)
    other = offer(signed, channel="beta")
    rows = [catalog(signed, current), catalog(signed, other)]
    monkeypatch.setattr(u, "_read", lambda *a: json.dumps(rows).encode())
    monkeypatch.setattr(u, "_signed", lambda app, candidate: candidate)
    assert u.discover(signed, u.Preferences(channel="beta")) == [other, current]


def test_notices_persist_across_restart_but_not_a_version_change(app):
    record = u.Preferences(
        channel="preview", mode="notify", offers=[offer(app)], checked=1, revision=app.revision
    )
    u.configure(app, record)
    assert u.settings(app) == record
    upgraded = app.model_copy(update={"revision": "c" * 40})
    assert u.settings(upgraded) == u.Preferences(channel="preview", mode="notify")
