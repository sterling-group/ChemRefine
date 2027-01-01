"""Check the question dialog against disposable, local, fixed child programs."""

from __future__ import annotations

import errno
import os
import signal
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from chemrefine.errors import ConfigError
from chemrefine.gui import vendor_runner as runner

pytestmark = pytest.mark.skipif(
    sys.platform not in ("darwin", "linux"), reason="POSIX installer dialog"
)


def _python(script: str) -> list[str]:
    return [sys.executable, "-I", "-B", "-c", script]


def _screen(session: runner.Interaction, phrase: str) -> dict[str, Any]:
    until = time.monotonic() + 5
    while time.monotonic() < until:
        row = session.snapshot()
        if row["can_reply"] and phrase in row["prompt"]:
            return row
        time.sleep(0.01)
    pytest.fail("The synthetic question never became available.")


def test_bash_questions_are_single_use(tmp_path, caplog):
    dialog = runner.Interaction()
    assert dialog.snapshot() == {"prompt": "", "revision": 0, "can_reply": False}
    with pytest.raises(ConfigError, match="current"):
        dialog.reply("wrong", 0)
    script = r"""
        read -r -p 'Registration number? ' number
        printf '\033[32mYour registration: %s\033[0m\n' "$number"
        read -r -p 'Are you ready? ' choice
        printf 'Choice=%s. Number: %s\n' "$choice" "$number"
        read -r -p 'Press Enter to continue: ' blank
        test -z "$blank" && test "$choice" = y && test "$number" = 456789 || exit 11
        exit 7
    """
    with ThreadPoolExecutor() as pool:
        args = ["/bin/bash", "--noprofile", "--norc", "-c", script]
        result = pool.submit(runner.run, args, tmp_path, dialog)
        try:
            first = _screen(dialog, "Registration")
            assert first["prompt"] == "Registration number? "
            with pytest.raises(ConfigError, match="current"):
                dialog.reply("wrong", True)
            for bad in (
                "\x03",
                "y\ny",
                "head\rnext",
                "\x1b[A",
                "$(whoami)",
                "!sh",
                "|sh",
                "bash",
                "/bin/sh",
                ". /tmp/fake",
                "su root",
                "sudo",
                "a;b",
                "a" * 1025,
                None,
            ):
                with pytest.raises(ConfigError, match="plain answer"):
                    dialog.reply(bad, first["revision"])
            dialog.reply("456789", first["revision"])
            assert not dialog.snapshot()["can_reply"]
            with pytest.raises(ConfigError, match="current"):
                dialog.reply("duplicate", first["revision"])
            second = _screen(dialog, "Are you ready?")
            assert "456789" not in second["prompt"] and "\x1b" not in second["prompt"]
            assert first["revision"] < second["revision"]
            with pytest.raises(ConfigError, match="current"):
                dialog.reply("stale", first["revision"])
            dialog.reply("y", second["revision"])
            third = _screen(dialog, "Press Enter")
            assert "456789" not in third["prompt"] and "Choice=y" not in third["prompt"]
            assert not result.done()
            dialog.reply("", third["revision"])
            assert result.result(timeout=4) == 7
        finally:
            dialog.stop()
    assert not dialog.snapshot()["can_reply"]
    assert "456789" not in caplog.text and "Registration" not in caplog.text
    dialog.clear()
    assert dialog.snapshot()["prompt"] == ""
    with pytest.raises(ConfigError, match="already started"):
        runner.run(args, tmp_path, dialog)
    assert not list(tmp_path.iterdir())


def test_environment_cwd_and_plain_screen(monkeypatch, tmp_path):
    monkeypatch.setenv("SSH_AUTH_SOCK", "synthetic")
    monkeypatch.setenv("PRIVATE_TOKEN", "synthetic")
    monkeypatch.setenv("PYTHONPATH", "synthetic")
    args = _python(r"""
import os, sys, termios
assert os.isatty(0) and not termios.tcgetattr(0)[3] & termios.ECHO
assert os.getpgrp() == os.getpid()
assert os.getcwd() == sys.argv[1] and os.environ["HOME"] == sys.argv[2]
assert os.environ["TERM"] == "dumb" and os.environ["PAGER"] == "cat"
assert os.environ["PATH"] == "/usr/bin:/bin:/usr/sbin:/sbin"
assert not {"PRIVATE_TOKEN", "SSH_AUTH_SOCK", "PYTHONPATH"}.intersection(os.environ)
os.write(1, b"." * 80000)
os.write(2, b"\033]0;discard\007\033[31mDone\033[0m\r\n\x7f\x01")
""")
    args.extend([str(tmp_path.resolve()), str(Path.home())])
    dialog = runner.Interaction()
    assert runner.run(args, tmp_path, dialog) == 0
    row = dialog.snapshot()
    assert row["prompt"].endswith("Done\n") and len(row["prompt"]) == runner._SCREEN
    assert "discard" not in row["prompt"] and "\x1b" not in row["prompt"]
    assert not row["can_reply"]


@pytest.mark.parametrize("question", ["Password:", "Use sudo? ", "Run as root? "])
def test_privilege_request_is_blocked(question, tmp_path):
    dialog = runner.Interaction()
    with pytest.raises(ConfigError, match="administrator"):
        runner.run([*_python("import sys; input(sys.argv[1])"), question], tmp_path, dialog)
    assert not dialog.snapshot()["can_reply"]


def test_cancel_kills_only_the_private_group(tmp_path, monkeypatch):
    calls = []
    original = os.killpg

    def observe(pid, sig):
        calls.append((pid, sig))
        original(pid, sig)

    monkeypatch.setattr(os, "killpg", observe)
    dialog = runner.Interaction()
    with ThreadPoolExecutor() as pool:
        script = "import os; input('Question ' + str(os.getpid()))"
        result = pool.submit(runner.run, _python(script), tmp_path, dialog)
        try:
            row = _screen(dialog, "Question ")
            pid = int(row["prompt"].split()[-1])
        finally:
            dialog.stop()
        with pytest.raises(ConfigError, match="cancelled"):
            result.result(timeout=3)
    assert calls == [(pid, signal.SIGKILL)]
    assert not dialog.snapshot()["can_reply"]


def test_timeout_and_preemptive_cancellation(monkeypatch, tmp_path):
    dialog = runner.Interaction()
    dialog.stop()
    args = _python("input('Waiting: ')")
    with pytest.raises(ConfigError, match="cancelled"):
        runner.run(args, tmp_path, dialog)
    monkeypatch.setattr(runner, "_TIMEOUT", 0)
    with pytest.raises(ConfigError, match="two-hour"):
        runner.run(args, tmp_path, runner.Interaction())


def test_safe_errors(tmp_path, monkeypatch):
    with pytest.raises(ConfigError, match="local installer and folder"):
        runner.run(["relative"], tmp_path, runner.Interaction())
    with pytest.raises(ConfigError, match="open or communicate") as exc:
        runner.run([str(tmp_path / "private-name")], tmp_path, runner.Interaction())
    assert "private-name" not in str(exc.value)
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    with pytest.raises(ConfigError, match="regular user"):
        runner.run(["/bin/true"], tmp_path, runner.Interaction())


def test_incomplete_reply_aborts(tmp_path, monkeypatch):
    dialog = runner.Interaction()
    with ThreadPoolExecutor() as pool:
        result = pool.submit(runner.run, _python("input('Enter: ')"), tmp_path, dialog)
        try:
            row = _screen(dialog, "Enter:")
            monkeypatch.setattr(os, "write", lambda *_: 1)
            dialog.reply("/folder with spaces", row["revision"])
            with pytest.raises(ConfigError, match="complete answer"):
                result.result(timeout=4)
        finally:
            dialog.stop()


def test_unexpected_device_error(tmp_path, monkeypatch):
    real_read = os.read

    def fail_input(fd, size):
        if os.isatty(fd):
            raise OSError(errno.EBADF, "private details")
        return real_read(fd, size)

    monkeypatch.setattr(os, "read", fail_input)
    with pytest.raises(ConfigError, match="open or communicate") as exc:
        runner.run(_python("input('Question? ')"), tmp_path, runner.Interaction())
    assert "private details" not in str(exc.value)


def test_closed_output_before_exit(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "_POLL", 0.01)
    script = """
import os, time
for fd in range(3):
    os.close(fd)
time.sleep(.08)
"""
    assert runner.run(_python(script), tmp_path, runner.Interaction()) == 0


def test_late_screen_and_reply_limit():
    dialog = runner.Interaction()
    dialog._start()
    for _ in range(128):
        dialog._show(b"Next?", finished=False)
        dialog.reply("n", dialog.snapshot()["revision"])
        assert dialog._answer() == b"n\n"
    dialog._show(b"Next?", finished=False)
    dialog.reply("n", dialog.snapshot()["revision"])
    with pytest.raises(ConfigError, match="too many"):
        dialog._answer()
    dialog.clear()
    dialog._show(b"Late", finished=False)
    assert not dialog.snapshot()["can_reply"] and dialog.snapshot()["prompt"] == ""


def test_partial_replay_color_controls_and_menu_answers():
    answers = ["y", "", "REG-789"]
    assert runner._text(b"Ready? y\nOrder: REG-7", answers) == "Ready? •••\nOrder: •••"
    assert runner._text(b"\x1b[32mREG-\x1b[0m789", answers) == "•••"
    with pytest.raises(ConfigError, match="administrator"):
        runner._text(b"Login as\nroot?", ["as"])
