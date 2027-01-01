"""Local desktop installer integration using only disposable simulated vendors."""

from __future__ import annotations

import hashlib
import os
import sys
import time
from pathlib import Path
from unittest.mock import Mock

import pytest
from test_desktop_engine_batches import HEADERS, ORIGIN
from test_desktop_engine_batches import desktop as desktop

from chemrefine import compute, engine_programs
from chemrefine.engine_programs import inspect_programs as _PROBE
from chemrefine.engines.api import ENGINES
from chemrefine.gui import program_links, program_picker, vendor_files

HERE = {"name": "here", "kind": "local", "host": ""}
PREPARE = {"action": "prepare", "confirm": True, "program": "orca", "target": HERE}
STATUS = {"action": "status"}
pytestmark = pytest.mark.skipif(
    sys.platform not in ("darwin", "linux") or os.geteuid() == 0,
    reason="Regular POSIX desktop only",
)
ARCHIVE = """#!/bin/sh
# Test only. Simulates a Makeself launcher.
set -eu
test "$1" = "--"
test "$2" = "-p"
mkdir -m 700 "$3"
touch "$3/orca" "$3/orca_2json"
chmod 700 "$3/orca" "$3/orca_2json"
"""
BOOTSTRAP = """#!/bin/bash
set -eu
echo ' Please specify the path of the new Q-Chem installation directory,'
echo " or type 'x' to exit"
printf '\\n > '
read -r directory
printf 'Review terms. Accept? '
read -r reply
test "$reply" = ACCEPT
printf 'Registration: '
read -r code
printf 'Check %s. Continue? ' "$code"
read -r final
test "$final" = y
mkdir -m 700 "$directory"
mkdir -m 700 "$directory/bin" "$directory/qcaux" "$directory/qcaux/license"
touch "$directory/bin/qchem"
chmod 700 "$directory/bin/qchem"
"""


@pytest.fixture
def dialog(desktop, tmp_path, monkeypatch):
    home = tmp_path.resolve()
    monkeypatch.setenv("HOME", str(home))
    source = home / "orca_6_linux_x86-64.run"
    source.write_text(ARCHIVE)
    source.chmod(0o600)
    pick = Mock(return_value=str(source))
    monkeypatch.setattr(program_picker, "pick", pick)
    monkeypatch.setattr(vendor_files, "_compatible", lambda name: True)
    # Limit both vendor sources to inert, local test programs.
    monkeypatch.setattr(
        vendor_files.http.client, "HTTPSConnection", Mock(side_effect=AssertionError())
    )
    monkeypatch.setattr(vendor_files, "_bootstrap", lambda guide: BOOTSTRAP.encode())
    monkeypatch.setitem(
        ENGINES["qchem"].desktop_setup["qchem"],
        "sha256",
        hashlib.sha256(BOOTSTRAP.encode()).hexdigest(),
    )
    # Restore the real file-only probe replaced by the shared non-installing fixture.
    monkeypatch.setattr(engine_programs, "inspect_programs", _PROBE)

    def post(body=STATUS, code=200):
        return desktop.post(body, route="program-install", code=code)

    desktop.pick = pick
    desktop.source = source
    desktop.send = post
    desktop.manager = desktop.client.application.extensions["vendor_setup"]
    try:
        yield desktop
    finally:
        desktop.manager.close()


def wait(d, phase, *, text=""):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        state = d.send()
        if state["phase"] == phase and (not text or text in state.get("prompt", "")):
            return state
        if state["phase"] in ("linked", "failed", "cancelled", "locate"):
            break
        time.sleep(0.025)
    pytest.fail(f"Expected {phase}. Got {state['phase']} {state.get('message')}")


def review(d, name="orca"):
    d.send(dict(PREPARE, program=name))
    state = wait(d, "review")
    return {"action": "install", "confirm": True, "id": state["id"], "digest": state["digest"]}


def test_only_native_reviewed_installer_creates_and_links_an_exact_new_folder(dialog):
    d = dialog
    assert d.send() == {"phase": "idle"}
    for override in (
        {"path": "/etc/example"},
        {"url": "https://example.invalid"},
        {"target": {"kind": "cluster", "name": "ganymede", "host": "g2"}},
        {"confirm": False},
        {"program": "unknown"},
    ):
        d.send(dict(PREPARE, **override), 400)
    d.pick.assert_not_called()
    for headers in ({}, dict(HEADERS, Origin="https://example.invalid")):
        response = d.client.post(
            "/api/compute/program-install", json=PREPARE, headers=headers, base_url=ORIGIN
        )
        assert response.status_code == (400 if headers else 401)
    install = review(d)
    d.pick.assert_called_once_with("installer")
    dest = Path(d.send()["destination"])
    assert not dest.exists()
    d.send(PREPARE, 400)
    for override in ({"confirm": False}, {"digest": "0" * 64}, {"id": "0" * 24}, {"answer": "x"}):
        d.send(dict(install, **override), 400)
    assert d.send()["phase"] == "review" and not dest.exists()
    d.send(install)
    d.send(install, 400)
    wait(d, "linked")
    assert program_links.links(compute.get_target("here")) == {"orca": {"orca": str(dest / "orca")}}
    assert d.source.stat().st_mode & 0o777 == 0o600
    d.send(PREPARE, 400)


def test_changed_artifact_rejected_before_execution(dialog):
    install = review(dialog)
    dest = Path(dialog.send()["destination"])
    (next(dest.parent.glob(".setup-*")) / dialog.source.name).write_bytes(b"changed")
    dialog.send(install)
    wait(dialog, "failed")
    assert not dest.exists()


@pytest.mark.parametrize(("ending", "phase"), [("exit 0", "locate"), ("exit 2", "failed")])
def test_missing_installation_and_nonzero_exit_leave_links_alone(dialog, ending, phase):
    dialog.source.write_text("#!/bin/sh\n# Makeself fixture\n" + ending + "\n")
    dialog.send(review(dialog))
    wait(dialog, phase)
    assert program_links.links(compute.get_target("here")) == {}


def test_cancel_in_review_and_no_native_selection(dialog):
    install = review(dialog)
    dialog.send({"id": install["id"], "action": "stop", "confirm": True})
    wait(dialog, "cancelled")
    dialog.send(install, 400)
    assert not list(dialog.source.parent.glob("ChemRefine-Programs/.setup-*"))


def test_chooser_cancellation_and_missing_native_picker(dialog):
    dialog.pick.return_value = ""
    assert dialog.send(PREPARE)["phase"] == "cancelled"
    dialog.pick.return_value = None
    dialog.send(PREPARE, 400)
    assert not (dialog.source.parent / "ChemRefine-Programs").exists()


def test_questions_are_manual_private_and_one_use_while_the_folder_is_automatic(dialog):
    d = dialog
    cmd = review(d, "qchem")
    d.send(cmd)
    q = wait(d, "running", text="Accept?")
    d.pick.assert_not_called()
    assert q["can_reply"]
    answer = {"action": "answer", "id": q["id"], "revision": q["revision"], "answer": "ACCEPT"}
    d.send(answer)
    d.send(answer, 400)
    q = wait(d, "running", text="Registration:")
    d.send(dict(answer, revision=q["revision"], answer="sample-registration"))
    q = wait(d, "running", text="Continue?")
    assert "sample-registration" not in str(q)
    assert "Continue?" not in str(d.post(STATUS))
    d.send(dict(answer, revision=q["revision"], answer="y"))
    state = wait(d, "linked")
    assert "prompt" not in state
    dest = Path(state["destination"])
    paths = program_links.links(compute.get_target("here"))["qchem"]
    assert paths == {
        "qchem": str(dest / "bin/qchem"),
        "qc": str(dest),
        "qcaux": str(dest / "qcaux"),
    }
    sample = d.source.parent / "qchem.license.dat"
    sample.write_text("synthetic-only")
    sample.chmod(0o600)
    d.pick.return_value = str(sample)
    payload = dict(PREPARE, action="license", program="qchem", paths=paths)
    assert d.send(payload) == {"placed": True}
    assert (dest / "qcaux/license" / sample.name).read_text() == "synthetic-only"
    d.send(payload, 400)
    assert "synthetic-only" not in str(d.send())


def test_app_shutdown_stops_a_waiting_installer(dialog):
    cmd = review(dialog, "qchem")
    dialog.send(cmd)
    wait(dialog, "running", text="Accept?")
    dialog.manager.close()
    assert dialog.send()["phase"] == "cancelled"
    assert not program_links.links(compute.get_target("here"))
