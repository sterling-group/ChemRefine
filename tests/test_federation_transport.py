"""A synthetic authenticated session. No external programs, sockets or jobs."""

from __future__ import annotations

import io
import json
import os
import subprocess
import tempfile
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from chemrefine import federation_transport as transport
from chemrefine import remote
from chemrefine.errors import ConfigError

_KEY = "a" * 32
_NEXT = "b" * 32


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(subprocess, "Popen", Mock(side_effect=AssertionError("unexpected process")))
    monkeypatch.setattr(transport.secrets, "token_hex", lambda _: _KEY)


def _frame(field="response", key=_KEY, body=None):
    data = {"protocol": "chemrefine.federation/1", "id": key, field: body}
    return json.dumps(data).encode() + b"\n"


def test_persistent_session_distinguishes_denial_and_loss(monkeypatch):
    keys = iter([_KEY, _NEXT])
    monkeypatch.setattr(transport.secrets, "token_hex", lambda _: next(keys))
    incoming = io.BytesIO(_frame() + _frame(key=_NEXT, body={"available": True}))
    outgoing = io.BytesIO()
    channel = transport.JsonChannel(incoming, outgoing)
    with pytest.raises(ConfigError, match="refused"):
        channel.call({"action": "review"})
    assert channel.call({"action": "status"}) == {"available": True}
    calls = [json.loads(line) for line in outgoing.getvalue().splitlines()]
    assert [msg["id"] for msg in calls] == [_KEY, _NEXT]
    assert [msg["request"]["action"] for msg in calls] == ["review", "status"]


@pytest.mark.parametrize(
    "bad",
    [
        b"",
        b"private banner\n",
        _frame(body={})[:-1],
        _frame(body={"x": "x" * transport._LIMIT}),
        _frame(key=_NEXT),
        _frame(key="invalid"),
        _frame(body=["not", "an", "object"]),
        _frame(body={"score": float("nan")}),
        _frame(body={}).replace(b"/1", b"/2"),
        _frame(body={}).replace(b"{}", b'{"x":1,"x":2}'),
        _frame("request", body={}),
        _frame(body={}).replace(b"{}", b'{},"extra":1'),
    ],
)
def test_bad_response_permanently_stops_sending(bad):
    writer = io.BytesIO()
    channel = transport.JsonChannel(io.BytesIO(bad), writer)
    with pytest.raises(ConfigError, match="interrupted") as exc:
        channel.call({"action": "submit"})
    assert "private" not in str(exc.value)
    with pytest.raises(ConfigError, match="closed"):
        channel.call({"action": "submit"})
    assert len(writer.getvalue().splitlines()) == 1


def test_invalid_requests_stay_local_and_no_principal_is_sent():
    writer = io.BytesIO()
    channel = transport.JsonChannel(io.BytesIO(_frame(body={})), writer)
    for request in (
        {"identity": "other"},
        {"principal": "peer"},
        {"name": "x" * transport._LIMIT},
        {"number": float("inf")},
        {"unsupported": object()},
    ):
        with pytest.raises(ConfigError, match="Invalid"):
            channel.call(request)
    assert writer.getvalue() == b""
    assert channel.call({}) == {}


def test_server_refuses_identity_and_hides_failures_then_continues():
    handler = Mock(side_effect=[RuntimeError("private credential"), {"done": True}])
    source = io.BytesIO(
        b"".join(
            _frame("request", body=body)
            for body in ({"principal": "other"}, {"identity": "other"}, {"action": "bad"}, {})
        )
    )
    out = io.BytesIO()
    transport.serve(handler, source, out)
    assert b"private" not in out.getvalue()
    replies = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [row["response"] for row in replies] == [None, None, None, {"done": True}]
    assert handler.call_count == 2
    assert all(row["id"] == _KEY for row in replies)


def test_server_closes_on_invalid_framing_or_partial_write(monkeypatch):
    handler = Mock(return_value={})
    transport.serve(handler, io.BytesIO(b'{"duplicate": 1,"duplicate":2}\n'), io.BytesIO())
    handler.assert_not_called()
    stream = io.BytesIO(_frame("request", body={}) * 2)
    writer = io.BytesIO()
    monkeypatch.setattr(writer, "write", Mock(return_value=0))
    transport.serve(handler, stream, writer)
    handler.assert_called_once_with({})


def _pipe():
    read, write = os.pipe()
    return os.fdopen(read, "rb"), os.fdopen(write, "wb")


@pytest.mark.skipif(os.name != "posix", reason="POSIX pipe deadlines")
def test_large_bidirectional_frames_on_buffered_pipes(monkeypatch):
    monkeypatch.setattr(transport, "_TIMEOUT", 5)
    inbound, sender = _pipe()
    receiver, outbound = _pipe()
    responder = threading.Thread(target=transport.serve, args=(lambda msg: msg, inbound, outbound))
    with inbound, outbound:
        responder.start()
        with sender, receiver:
            channel = transport.JsonChannel(receiver, sender)
            for size in (70000, 1250000, 8):
                body = {"payload": "x" * size}
                assert channel.call(body) == body
        responder.join(timeout=6)
        assert not responder.is_alive()


@pytest.mark.skipif(os.name != "posix", reason="POSIX pipe deadlines")
def test_pipe_batching_and_truncation(monkeypatch):
    inbound, sender = _pipe()
    with inbound, sender:
        os.write(sender.fileno(), b"first\nnext\npartial")
        sender.close()
        lines = transport._Lines(inbound, io.BytesIO())
        deadline = time.monotonic() + 1
        assert lines.read(deadline) == b"first\n"
        assert lines.read(deadline) == b"next\n"
        with pytest.raises(ValueError):
            lines.read(deadline)
    inbound, sender = _pipe()
    with inbound, sender:
        monkeypatch.setattr(transport, "_LIMIT", 4)
        os.write(sender.fileno(), b"xxxxx")
        with pytest.raises(ValueError):
            transport._Lines(inbound, io.BytesIO()).read(time.monotonic() + 1)


@pytest.mark.skipif(os.name != "posix", reason="POSIX pipe deadlines")
def test_pipe_deadlines_and_incomplete_write(monkeypatch):
    inbound, sender = _pipe()
    with inbound, sender:
        lines = transport._Lines(inbound, sender)
        with pytest.raises(TimeoutError):
            lines.read(time.monotonic())
        with pytest.raises(TimeoutError):
            lines.read(time.monotonic() + 0.01)
        monkeypatch.setattr(transport.os, "write", Mock(return_value=0))
        with pytest.raises(OSError):
            lines.write(b"line\n", time.monotonic() + 1)


def test_process_context_closes_streams_without_signalling():
    process = Mock(stdin=None, stdout=io.BytesIO(), stderr=io.BytesIO())
    process.wait.side_effect = subprocess.TimeoutExpired("unused", 5)
    with pytest.raises(ConfigError, match="binary"), transport.channel_for_process(process):
        pytest.fail("missing pipes admitted")
    assert process.stdout.closed and process.stderr.closed
    process.wait.assert_called_once_with(timeout=5)
    process.kill.assert_not_called()
    process.terminate.assert_not_called()


def test_ssh_uses_only_literal_command_saved_alias_and_private_environment(monkeypatch):
    monkeypatch.setattr(remote, "aliases", lambda: ["lab"])
    monkeypatch.setattr(remote.shutil, "which", lambda _: "/usr/bin/ssh")
    monkeypatch.setenv("PRIVATE_SECRET", "hidden")
    process = Mock(stdin=io.BytesIO(), stdout=io.BytesIO(_frame(body={"done": True})), stderr=None)
    create = Mock(return_value=process)
    monkeypatch.setattr(subprocess, "Popen", create)
    with pytest.raises(ConfigError, match="saved"):
        transport.SSHConnection("lab;command")
    with pytest.raises(ConfigError, match="saved"), transport.SSHConnection("other"):
        pytest.fail("unsaved alias admitted")
    create.assert_not_called()
    session = transport.SSHConnection("lab")
    with session as client:
        with pytest.raises(ConfigError), session:
            pytest.fail("duplicate open")
        assert client.call({"action": "status"}) == {"done": True}
    with pytest.raises(ConfigError, match="with block"):
        session.call({})
    argv, options = create.call_args.args[0], create.call_args.kwargs
    assert argv[-3:] == ["--", "lab", "chemrefine-federation-v1"]
    assert "-oBatchMode=yes" in argv and "-oStrictHostKeyChecking=yes" in argv
    assert "PRIVATE_SECRET" not in options["env"] and options["stderr"] == subprocess.DEVNULL
    assert process.stdin.closed and process.stdout.closed
    process.wait.assert_called_once_with(timeout=5)
    create.side_effect = OSError("private failure")
    with pytest.raises(ConfigError, match="open"), transport.SSHConnection("lab"):
        pytest.fail("failed start")


def test_regular_files_and_non_posix_streams_use_bounded_readline(monkeypatch):
    with tempfile.TemporaryFile() as data:
        data.write(_frame(body={"count": 1}))
        data.seek(0)
        assert transport.JsonChannel(data, io.BytesIO()).call({}) == {"count": 1}
    monkeypatch.setattr(transport, "os", SimpleNamespace(name="nt"))
    assert transport._pipe(io.BytesIO()) is None
