"""Explicit trusted plug-in registration and portable provider wire contracts."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from chemrefine import provider_plugins as sdk
from chemrefine.broker import ResourceRequirements
from chemrefine.errors import ConfigError

_RUN = "a" * 20
_DIGEST = "b" * 64
_FILES = ("input.yaml", "step1.xyz", "templates/step1.py", "templates/cpu.slurm.header")


def _request(**opts):
    data = {
        "run_id": _RUN,
        "payload_sha256": _DIGEST,
        "requirements": ResourceRequirements(),
        "files": _FILES,
    }
    return sdk.QuoteRequest.model_validate({**data, **opts})


def _quote(**opts):
    data = {"run_id": _RUN, "payload_sha256": _DIGEST, "quote_id": "q1", "expires_at": 2000000000}
    return sdk.Quote.model_validate({**data, **opts})


def _receipt(**opts):
    data = {"run_id": _RUN, "payload_sha256": _DIGEST, "provider_job_id": "123", "state": "running"}
    return sdk.Receipt.model_validate({**data, **opts})


def _provider(**opts):
    def unused(*args):
        raise AssertionError("registration must not invoke an adapter")

    contract: dict[str, object] = dict.fromkeys(
        ("capabilities", "quote", "submit", "status", "results"), unused
    )
    contract.update(api_version=sdk.API_VERSION, identity="deployment1")
    return SimpleNamespace(**{**contract, **opts})


def test_immutable_single_workflow_objects_do_not_expose_payload():
    request = _request(requirements=ResourceRequirements(partition="cpu"), partition="cpu")
    assert sdk.QuoteRequest.model_validate_json(request.model_dump_json()) == request
    assert _request(partition="any").files == _FILES
    assert _quote().cost_usd is None
    assert _quote(cost_usd=0).cost_usd == 0
    with pytest.raises(ValidationError):
        request.partition = "other"
    obj = sdk.Submission(request, _quote(), b"secret-data")
    assert "secret-data" not in repr(obj)
    with pytest.raises(FrozenInstanceError):
        obj.payload = b"other"  # type: ignore[misc]
    with pytest.raises(ValueError, match="matching"):
        sdk.Submission(request, _quote(run_id="d" * 20), b"payload")
    with pytest.raises(ValueError, match="matching"):
        sdk.Submission(request, _quote(payload_sha256="d" * 64), b"payload")
    with pytest.raises(ValueError, match="matching"):
        sdk.Submission(request, _quote(), bytearray(b"payload"))


@pytest.mark.parametrize(
    "files",
    [
        (),
        ["input.yaml"],
        ("a", "a"),
        ("",),
        ("/root/input.yaml",),
        ("tmp/../x",),
        ("../x",),
        ("./input.yaml",),
        (r"C:\work",),
        ("templates/NUL",),
        ("a//b",),
        ("a/b/",),
        ("a|b",),
        ("a;command",),
        ("x" * 4097,),
        ("a" * 161,),
        (".env",),
    ],
)
def test_manifest_requires_portable_relative_names_only(files):
    with pytest.raises(ValidationError):
        _request(files=files)


def test_manifest_omits_unknown_fields_and_rejects_conflicting_partition():
    with pytest.raises(ValidationError, match="Partition"):
        _request(requirements=ResourceRequirements(partition="other"), partition="cpu")
    with pytest.raises(ValidationError) as error:
        _request(payload=b"secret-input")
    assert "secret-input" not in str(error.value)


@pytest.mark.parametrize(
    "options",
    [
        {"expires_at": -1},
        {"expires_at": 2.5},
        {"expires_at": "1234"},
        {"currency": "EUR"},
        {"cost_usd": "2.0"},
        {"cost_usd": True},
        {"cost_usd": -1.0},
        {"cost_usd": float("nan")},
        {"cost_usd": float("inf")},
        {"quote_id": "invalid/id"},
        {"run_id": "0" * 21},
        {"payload_sha256": "f" * 63},
        {"token": "private"},
    ],
)
def test_quote_rejects_unbounded_or_conflicting_metadata(options):
    with pytest.raises(ValidationError):
        _quote(**options)


@pytest.mark.parametrize(
    "state", ["failed", "queued", "running", "complete", "cancelled", "unknown"]
)
def test_only_completion_can_reference_a_result_manifest(state):
    digest = "c" * 64 if state == "complete" else None
    row = _receipt(state=state, result_sha256=digest)
    assert sdk.Receipt.model_validate_json(row.model_dump_json()) == row
    with pytest.raises(ValidationError, match="checksum"):
        _receipt(state=state, result_sha256=None if digest else "c" * 64)


def test_receipt_refuses_unknown_jobs_states_and_provider_urls():
    for options in (
        {"state": "pending"},
        {"provider_job_id": "https://example.org/job"},
        {"provider_job_id": "a" * 65},
    ):
        with pytest.raises(ValidationError):
            _receipt(**options)


def test_registry_is_explicit_and_rechecks_identity(monkeypatch):
    forbidden = Mock(side_effect=AssertionError)
    monkeypatch.setattr(sdk.metadata, "entry_points", forbidden)
    registry = sdk.ProviderPlugins()
    provider = _provider()
    assert isinstance(provider, sdk.ComputeProvider) and not isinstance(provider, sdk.Cancellable)
    assert sdk.API_VERSION == "chemrefine.provider/1"
    assert registry.register("z", provider) is provider
    optional = _provider(cancel=lambda run_id: None)
    assert isinstance(optional, sdk.Cancellable)
    registry.register("a", optional)
    assert registry.names() == ("a", "z")
    assert registry.get("z") is provider
    with pytest.raises(ConfigError, match="already registered"):
        registry.register("z", optional)
    vars(provider)["identity"] = "changed"
    with pytest.raises(ConfigError, match="identity changed"):
        registry.get("z")
    registry.unregister("z")
    assert registry.names() == ("a",)
    with pytest.raises(ConfigError, match="Unknown"):
        registry.unregister("z")
    with pytest.raises(ConfigError, match="Unknown"):
        registry.get("z")
    forbidden.assert_not_called()


async def _async_results(run_id):
    raise AssertionError


@pytest.mark.parametrize(
    "bad",
    [
        object(),
        int,
        _provider(api_version="chemrefine.provider/2"),
        _provider(identity="a/private"),
        _provider(quote=1),
        _provider(status=lambda: None),
        _provider(submit=lambda a, b: None),
        _provider(cancel=1),
        _provider(results=_async_results),
    ],
)
def test_incompatible_objects_do_not_enter_registry(bad):
    registry = sdk.ProviderPlugins()
    with pytest.raises(ConfigError, match="Invalid compute provider") as err:
        registry.register("attempt", bad)
    assert not registry.names() and "private" not in str(err.value)


def test_entry_point_metadata_and_explicit_factory_loading(monkeypatch):
    adapter = _provider()
    factory = Mock(return_value=adapter)
    one = SimpleNamespace(name="one", load=Mock(return_value=factory))
    two = SimpleNamespace(name="two", load=Mock(side_effect=RuntimeError("private-data")))
    entries = Mock(return_value=[two, one])
    monkeypatch.setattr(sdk.metadata, "entry_points", entries)
    registry = sdk.ProviderPlugins()
    assert registry.available() == ("one", "two")
    entries.assert_called_once_with(group="chemrefine.providers.v1")
    assert registry.names() == ()
    one.load.assert_not_called()
    two.load.assert_not_called()
    assert registry.load("one") is adapter
    with pytest.raises(ConfigError, match="already registered"):
        registry.load("one")
    one.load.assert_called_once_with()
    factory.assert_called_once_with()
    with pytest.raises(ConfigError) as error:
        registry.load("two")
    assert "private-data" not in str(error.value)
    assert registry.names() == ("one",)


def test_duplicate_entry_points_and_untrusted_metadata(monkeypatch):
    registry = sdk.ProviderPlugins()
    entry = SimpleNamespace(name="lab", load=Mock())
    entries = Mock(return_value=[entry, entry])
    monkeypatch.setattr(sdk.metadata, "entry_points", entries)
    with pytest.raises(ConfigError, match="Duplicate"):
        registry.available()
    for name in ("lab", "missing"):
        with pytest.raises(ConfigError, match="exactly one"):
            registry.load(name)
    entry.load.assert_not_called()
    with pytest.raises(ConfigError, match="public provider name"):
        registry.load("private/invalid")
    entries.side_effect = RuntimeError("private details")
    with pytest.raises(ConfigError) as error:
        registry.available()
    assert "private" not in str(error.value)


def test_repeat_requires_strict_boolean_acknowledgement():
    request = _request()
    repeat = _quote(repeat=True)
    with pytest.raises(ValueError, match="explicit"):
        sdk.Submission(request, repeat, b"bytes")
    with pytest.raises(ValueError, match="explicit"):
        sdk.Submission(request, repeat, b"bytes", acknowledge_previous=1)
    assert sdk.Submission(request, repeat, b"bytes", acknowledge_previous=True).acknowledge_previous
    with pytest.raises(ValidationError):
        _quote(repeat=1)
