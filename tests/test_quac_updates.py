"""Offline signed preview, user action and on-quit handoff checks. No native app is changed."""

from __future__ import annotations

import hashlib
import io
import json
import os
import plistlib
import shutil
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from nacl.signing import SigningKey
from test_cluster_builder import _run

from chemrefine import desktop_macos as mac
from chemrefine import desktop_updates as u
from chemrefine.errors import ConfigError
from chemrefine.gui import maintenance as m

PAYLOAD = b"local disk image fixture"
PUBLIC = SigningKey.generate()


@pytest.fixture
def installed(tmp_path, monkeypatch):
    """Create a matching signed offer without contacting the repository."""
    for area in ("CONFIG", "STATE", "DATA"):
        monkeypatch.setenv("XDG_" + area + "_HOME", str(tmp_path / area))
    monkeypatch.delenv("CHEMREFINE_NO_UPDATE_CHECK", raising=False)
    app = u.Desktop(
        edition="main",
        target="macos-arm64",
        revision="1" * 40,
        build="2.0.0.dev4-r1003",
        check_daily=True,
        public_key=PUBLIC.verify_key.encode().hex(),
    )
    item = u.Offer(
        revision="2" * 40,
        build="2.0.0.dev4-r1004",
        channel="preview",
        artifact=u.Artifact(size=len(PAYLOAD), sha256=hashlib.sha256(PAYLOAD).hexdigest()),
    )
    proof = json.dumps(
        {
            "schema": "chemrefine.desktop/1",
            "channel": "preview",
            "edition": app.edition,
            "revision": item.revision,
            "build": item.build,
            "files": {item.filename(app): item.artifact.model_dump()},
        }
    )
    item = item.model_copy(
        update={"proof": proof, "signature": PUBLIC.sign(proof.encode()).signature.hex()}
    )
    monkeypatch.setattr(u, "identity", lambda: app)
    monkeypatch.setattr(m.jobs, "overview", lambda: {"warnings": [], "rows": []})
    monkeypatch.setattr(m.environments, "inventory", lambda: {"local": True})
    monkeypatch.setattr(m.qualification, "suites", lambda: [])
    monkeypatch.setattr(u, "_response", lambda url: nullcontext(io.BytesIO(PAYLOAD)))
    return app, item


def test_check_default_persisted_manual_and_periodic_clock(installed, monkeypatch):
    app, _ = installed
    assert u.settings(app).mode == "notify"
    s = m.Session()
    start = Mock()
    monkeypatch.setattr(s, "request", start)
    assert s.automatic() and s.automatic()
    start.assert_called_once_with({"action": "check"})
    u.configure(app, u.Preferences(channel="preview", mode="manual"))
    assert not m.Session().automatic()
    assert u.settings(app.model_copy(update={"revision": "b" * 40})).mode == "manual"
    u.configure(app, u.Preferences(channel="preview", mode="notify"))
    monkeypatch.setenv("CHEMREFINE_NO_UPDATE_CHECK", "1")
    assert not m.Session().automatic()


def test_release_needs_signature_and_matches_exact_platform(installed, monkeypatch):
    app, item = installed
    base = item.url(app).rsplit("/", 1)[0]

    def asset(n):
        return {"name": n, "browser_download_url": base + "/" + n, "state": "uploaded"}

    dmg = {
        **asset(item.filename(app)),
        "size": len(PAYLOAD),
        "digest": "sha256:" + item.artifact.sha256,
    }
    marker = asset(f"sterling-source-{item.revision}.json")
    release = {
        "tag_name": item.tag(app),
        "target_commitish": "3" * 40,
        "draft": False,
        "prerelease": True,
        "assets": [dmg, marker],
    }
    data = {"proof": item.proof, "signature": item.signature}

    def read(url, limit):
        assert url in (u._RELEASES, base + "/desktop-update.json")
        return json.dumps([release] if url == u._RELEASES else data).encode()

    monkeypatch.setattr(u, "_read", read)
    assert not u.discover(app, u.settings(app))
    release["assets"].append(asset("desktop-update.json"))
    assert u.discover(app, u.settings(app)) == [item]
    x86 = app.model_copy(update={"target": "macos-x86_64"})
    assert not u.discover(x86, u.settings(x86))
    release["assets"].append(asset("desktop-update.json"))
    assert not u.discover(app, u.settings(app))
    release["assets"].pop()
    release["assets"][-1]["browser_download_url"] = "https://example.invalid/untrusted"
    assert not u.discover(app, u.settings(app))
    release["assets"][-1] = asset("desktop-update.json")
    dmg["digest"] = "sha256:" + "0" * 64
    with pytest.raises(ConfigError, match="does not match"):
        u.discover(app, u.settings(app))
    dmg["digest"] = "sha256:" + item.artifact.sha256
    data["signature"] = "0" * 128
    with pytest.raises(ConfigError, match="signature"):
        u.discover(app, u.settings(app))


def test_auto_checks_cannot_install_replay_or_use_unsigned_cache(installed, monkeypatch):
    app, item = installed
    prepared = Mock()
    prepare = Mock(return_value=prepared)
    monkeypatch.setattr(mac, "prepare", prepare)
    monkeypatch.setattr(u, "discover", lambda *a: [item])
    s = m.Session()
    s.bind_window(native=True, occupied=lambda: False)
    u.configure(app, u.Preferences(channel="preview", mode="download"))
    s._execute({"action": "check"})
    assert u.cached(app) == [item]
    assert u.describe(app, item)["authenticated"]
    prepare.assert_not_called()
    body = {
        "action": "install-update",
        "confirm": True,
        "revision": item.revision,
        "sha256": item.artifact.sha256,
    }
    for change in ({"confirm": False}, {"path": "/tmp/fake.dmg"}, {"sha256": "bad"}):
        with pytest.raises(ConfigError):
            s.request(body | change)
    with pytest.raises(ConfigError):
        s._perform(body | {"revision": "4" * 40})
    assert "Quit" in s._perform(body)
    assert s.request({"action": "status"})["queued_update"] == item.build
    with pytest.raises(ConfigError):
        s.request(body)
    assert not s.request({"action": "cancel-update", "confirm": True})["queued_update"]
    prepared.cancel.assert_called_once()
    s.shutdown(normal=True)
    prepared.exchange.assert_not_called()
    with pytest.raises(ConfigError):
        s.request(body)
    with pytest.raises(ConfigError):
        u.prepare_mac(app, item.model_copy(update={"signature": ""}))
    with pytest.raises(ConfigError):
        u.prepare_mac(app, item.model_copy(update={"build": app.build}))
    dest = u._location(app, item)
    dest.write_bytes(b"?" * len(PAYLOAD))
    with pytest.raises(ConfigError, match="checksum"):
        u.prepare_mac(app, item)
    u.stage(app, item, lambda *_: None)
    assert dest.read_bytes() == PAYLOAD
    u.stage(app, item, lambda *_: None)
    prepare.assert_called_once()


@pytest.mark.parametrize("state", ["idle", "busy", "abnormal", "changed", "jobs", "failed"])
def test_only_normal_idle_quit_consumes_a_prepared_update(installed, monkeypatch, state):
    app, item = installed
    u.stage(app, item, lambda *_: None)
    worker = Mock(return_value=False)
    prepared = Mock()
    monkeypatch.setattr(mac, "prepare", Mock(return_value=prepared))
    s = m.Session()
    body = {
        "action": "install-update",
        "revision": item.revision,
        "sha256": item.artifact.sha256,
        "confirm": True,
    }
    with pytest.raises(ConfigError):
        s._perform(body)
    s.bind_window(native=True, occupied=worker)
    s._perform(body)
    if state == "busy":
        worker.return_value = True
    if state == "changed":
        monkeypatch.setattr(u, "identity", lambda: app.model_copy(update={"build": "4.0"}))
    if state == "jobs":
        monkeypatch.setattr(m.jobs, "overview", lambda: {"warnings": ["missing"]})
    if state == "failed":
        prepared.exchange.side_effect = OSError("private installation detail")
    s.shutdown(normal=state != "abnormal")
    s.shutdown(normal=True)
    if state in ("idle", "failed"):
        prepared.exchange.assert_called_once_with(app, item)
    else:
        prepared.exchange.assert_not_called()
    if state not in ("idle", "abnormal"):
        assert u.last_failure(app) == item.build
    else:
        assert not u.last_failure(app)


@pytest.mark.skipif(
    os.name != "posix", reason="Mac bundles use POSIX ownership and permission checks"
)
def test_local_staging_revalidates_mounted_and_copied_app_before_swap(
    installed, tmp_path, monkeypatch
):
    app, item = installed
    root = tmp_path.resolve() / "ChemRefine.app"

    def build(path, version, revision):
        res = path / "Contents/Resources"
        (res / "python").mkdir(parents=True)
        (res.parent / "Info.plist").write_bytes(
            plistlib.dumps(
                {"CFBundleIdentifier": "org.quac88.chemrefine", "CFBundleExecutable": "ChemRefine"}
            )
        )
        (res / "manifest.json").write_text(
            json.dumps(
                {
                    "edition": "main",
                    "target": app.target,
                    "desktop_build": version,
                    "update_public_key": app.public_key,
                    "revision": revision,
                    "channel": "preview",
                }
            )
        )

    build(root, app.build, app.revision)
    monkeypatch.setattr(
        mac,
        "sys",
        SimpleNamespace(platform="darwin", prefix=str(root / "Contents/Resources/python")),
    )
    calls = []

    def run(*cmd):
        calls.append(cmd)
        from pathlib import Path

        if cmd[1] == "attach":
            assert "-readonly" in cmd
            build(Path(cmd[-2]) / root.name, item.build, item.revision)
        elif cmd[1] == "detach":
            shutil.rmtree(Path(cmd[-1]) / root.name)
        elif cmd[0].endswith("ditto"):
            shutil.copytree(cmd[1], cmd[2])
        return b"CDHash=" + b"0" * 40 + b"\n"

    monkeypatch.setattr(mac, "_run", run)
    quarantine = Mock()
    monkeypatch.setattr(mac, "_quarantine", quarantine)
    stage = mac.prepare(app, item, tmp_path / "disk.dmg")
    assert calls[-3][1] == "detach"
    quarantine.assert_called_once_with(stage.incoming, item.url(app))
    swap = Mock()
    monkeypatch.setattr(mac, "_exchange", swap)
    stage.exchange(app, item)
    swap.assert_called_once_with(root, stage.incoming)
    (stage.incoming / "Contents/Info.plist").write_bytes(
        plistlib.dumps({"CFBundleIdentifier": "unrelated"})
    )
    with pytest.raises(ConfigError):
        stage.exchange(app, item)
    stage.cancel()
    assert root.is_dir() and not stage.incoming.exists()


def test_desktop_update_prompt_binds_the_specific_offer():
    data = _run("""
       b.page="tools";b.desktopMode=true;b.toolTask=x=>calls.push(x);
       b.tools.identity={target:"macos-arm64",edition:"main",channel:"preview"};
       b.tools.native_window=true;b.tools.publisher_key=true;
       const next={action:"upgrade",revision:"revision",sha256:"digest",
                   name:"update.dmg",build:"r1004",authenticated:true};
       b.tools.releases=[next];window.confirm=()=>false;b.updateAction(next);
       window.confirm=()=>true;b.updateAction(next);next.downloaded=true;
       const name=b.installerLabel(next);
       b.updateAction(next);b.updateAction(next,true);
       b.tools.queued_update="r1004";b.updateAction(next);
       console.log(JSON.stringify({name,calls}));
    """)
    assert data["name"] == "Install on quit"
    assert [r["action"] for r in data["calls"]] == ["download", "install-update", "open"]
    assert all(set(row) == {"action", "revision", "sha256", "confirm"} for row in data["calls"])


def test_native_close_event_runs_the_handoff_even_if_the_main_loop_does_not_unwind():
    """AppKit can exit during Cmd-Q. An unexpected document never approves a handoff."""
    from chemrefine import desktop

    view = Mock(settings={})
    window = view.create_window.return_value

    class Event:
        def __iadd__(self, callback):
            self.callback = callback
            return self

    window.events.loaded = Event()
    window.events.closing = Event()
    closes = Mock()
    desktop._window(view, "http://127.0.0.1:5150/#launch=temporary", closes)
    window.events.closing.callback()
    closes.assert_called_once_with(True)
    closes.reset_mock()
    window.get_current_url.return_value = "https://example.invalid/"
    window.events.loaded.callback()
    closes.assert_called_once_with(False)
    window.destroy.assert_called_once()
