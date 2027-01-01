"""One local installer and its current question. Never persist terminal traffic."""

from __future__ import annotations

import contextlib
import errno
import os
import re
import select
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from chemrefine.errors import ConfigError

_TIMEOUT = 2 * 60 * 60
_SCREEN = 8192
_POLL = 0.08
# Discard terminal control strings (including links and clipboard commands) and CSI.
_ESCAPE = re.compile(
    r"\x1b(?:[\]P^_X].*?(?:\x07|\x1b\\|\Z)|\[[0-?]*[ -/]*[@-~]?|[ -/]*[@-~]?)",
    re.DOTALL,
)
_PRIVILEGED = re.compile(
    r"\b(?:sudo|doas|pkexec|superuser|password|passphrase|administrator privileges|"
    r"root\s+(?:access|password|user|privileges)|(?:as|be|become)\s+root)\b",
    re.IGNORECASE,
)
_DENIED = (
    "Use a personal installation folder. Desktop cannot answer administrator or password prompts."
)


def _text(data: bytes, answers: list[str]) -> str:
    """Render a bounded plain-text screen, filtering repeated replies before display."""
    raw = _ESCAPE.sub("", data.decode("utf-8", "replace")).replace("\r\n", "\n")
    text = "".join(c for c in raw.replace("\r", "\n") if c.isprintable() or c in "\n\t")
    if _PRIVILEGED.search(text):
        raise ConfigError(_DENIED)
    for answer in sorted(set(answers) - {""}, key=len, reverse=True):
        # A menu choice such as 'y' must not make the following question unreadable.
        if len(answer) <= 3:
            text = re.sub(rf"(?<!\w){re.escape(answer)}(?!\w)", "•••", text)
        else:
            text = text.replace(answer, "•••")
            # A vendor may pause midway through printing an order or registration ID.
            for size in range(min(len(answer) - 1, len(text)), 2, -1):
                if text.endswith(answer[:size]):
                    text = text[:-size] + "•••"
                    break
    return text[-_SCREEN:]


class Interaction:
    """Single-use, thread-safe exchange between an installer and its approved dialog."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._started = False
        self._stopped = False
        self._prompt = ""
        self._revision = 0
        self._can_reply = False
        self._pending: str | None = None
        self._answers: list[str] = []
        self._folder: tuple[str, str] | None = None

    def installation_folder(self, pattern: str, destination: Path) -> None:
        """Use the reviewed folder once, only for the pinned installer's path question."""
        with self._lock:
            if self._started or not destination.is_absolute():
                raise ConfigError("Review the installation folder.")
            self._folder = (pattern, str(destination))

    def stop(self) -> None:
        """Cancel even if the installer has not opened yet."""
        with self._lock:
            self._stopped = True
            self._can_reply = False
            self._pending = None
            self._answers.clear()

    def clear(self) -> None:
        """Discard the screen and all remembered replies."""
        self.stop()
        with self._lock:
            self._prompt = ""

    def snapshot(self) -> dict[str, Any]:
        """Return only display data, never the incoming reply."""
        with self._lock:
            return {
                "prompt": self._prompt,
                "revision": self._revision,
                "can_reply": self._can_reply,
            }

    def reply(self, line: str, revision: int) -> None:
        """Accept one line, including explicit Enter, only for the displayed revision."""
        with self._lock:
            if not self._can_reply or type(revision) is not int or revision != self._revision:
                raise ConfigError("Wait for the current installer question and try again.")
            if (
                not isinstance(line, str)
                or len(line) > 1024
                or not re.fullmatch(r"[\w ./@:+,=-]*", line)
                or _PRIVILEGED.search(line)
                or re.match(
                    r"\s*(?:[\w./-]*/)?(?:root|su|sh|bash|zsh|exec|shell|\.)(?:\s|$)",
                    line,
                    re.I,
                )
            ):
                raise ConfigError("Enter one plain answer or folder path without commands.")
            self._pending = line
            self._can_reply = False

    def _start(self) -> None:
        """Claim this interaction once, even on failure."""
        with self._lock:
            if self._started or self._stopped:
                raise ConfigError("Installer cancelled or already started.")
            self._started = True

    def _check(self) -> None:
        """Make cancellation observable during both output and wait periods."""
        with self._lock:
            if self._stopped:
                raise ConfigError("Installer cancelled.")

    def _changing(self) -> None:
        """Invalidate outstanding replies before consuming another burst of output."""
        with self._lock:
            self._can_reply = False
            self._pending = None

    def _show(self, data: bytes, *, finished: bool) -> None:
        """Publish only a settled screen and refuse privilege escalation."""
        with self._lock:
            if self._stopped:
                return
            screen = _text(data, self._answers)
            self._revision += 1
            self._prompt = screen
            self._can_reply = bool(screen.strip()) and not finished
            if self._can_reply and self._folder and re.search(self._folder[0], screen):
                self._pending = self._folder[1]
                self._folder = None
                self._can_reply = False

    def _answer(self) -> bytes | None:
        """Consume one explicitly supplied reply and remember it for redaction."""
        with self._lock:
            line, self._pending = self._pending, None
            if line is None:
                return None
            if len(self._answers) >= 128:
                raise ConfigError("The installer asked too many questions.")
            self._answers.append(line.strip())
            self._prompt = ""
            return (line + "\n").encode()


def _exchange(master: int, child: subprocess.Popen[bytes], session: Interaction) -> int:
    """Keep draining output while respecting cancellation and the overall time limit."""
    deadline = time.monotonic() + _TIMEOUT
    data = b""
    changed = False
    while True:
        session._check()
        if time.monotonic() >= deadline:
            raise ConfigError("The installer exceeded the two-hour setup limit.")
        if select.select([master], [], [], _POLL)[0]:
            try:
                block = os.read(master, 8192)
            except OSError as exc:
                if exc.errno != errno.EIO:  # Linux signals PTY closure with EIO.
                    raise
                block = b""
            if not block:
                session._changing()
                if changed:
                    session._show(data, finished=True)
                    changed = False
                try:
                    return child.wait(timeout=_POLL)
                except subprocess.TimeoutExpired:
                    continue
            session._changing()
            data = (data + block)[-4 * _SCREEN :]
            changed = True
        elif changed:
            session._show(data, finished=False)
            changed = False
        else:
            answer = session._answer()
            if answer is not None:
                if os.write(master, answer) != len(answer):
                    raise ConfigError("The installer could not read a complete answer.")
                data = b""


def _reap(child: subprocess.Popen[bytes]) -> None:
    """End the private process group if cancellation or an error interrupted the wait."""
    if child.returncode is None:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGKILL)
        child.wait()


def run(argv: list[str], cwd: Path, session: Interaction) -> int:
    """Run the server's reviewed argument vector directly in a new process group."""
    session._start()
    try:
        if sys.platform not in ("darwin", "linux") or os.geteuid() == 0:
            raise ConfigError("Use a regular user account on macOS or Linux.")
        if not argv or not Path(argv[0]).is_absolute() or not cwd.is_absolute():
            raise ConfigError("Choose a local installer and folder.")
        import tty

        env = {
            "HOME": str(Path.home()),
            "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
            "TERM": "dumb",
            "PAGER": "cat",
            "LANG": "en_US.UTF-8",
        }
        # A private PTY lets read -p display questions without a newline. Raw mode
        # disables line echo, terminal editing, signal keys and output translation.
        master, slave = os.openpty()
        with contextlib.ExitStack() as stack:
            stack.callback(os.close, master)
            try:
                os.set_blocking(master, False)
                tty.setraw(slave)
                child = subprocess.Popen(  # noqa: S603 - reviewed installer, no shell
                    argv,
                    cwd=cwd,
                    env=env,
                    stdin=slave,
                    stdout=slave,
                    stderr=slave,
                    start_new_session=True,
                    umask=0o077,
                )
                stack.callback(_reap, child)
            finally:
                os.close(slave)
            return _exchange(master, child, session)
    except (OSError, ValueError, subprocess.SubprocessError):
        raise ConfigError("Could not open or communicate with the local installer.") from None
    finally:
        session.stop()
